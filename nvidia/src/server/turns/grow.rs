//! Growing seats in the take-turns runner (`--turn-grow`). A slot's context-sized caches have
//! GPU memory only for the rows its conversation has reached (`gpumodel::map_seat`); this file finds the memory for the
//! next rows before they are written, in the order `seats::next_move` decides: free memory above the reserve, a piece of
//! the main GPU's expert store, the seat of the conversation idle longest, and last the asking conversation itself goes
//! to disk and waits for a seat. A waiting one goes on where it stopped, its client only sees a pause; its request fails
//! only when no memory comes free within `--turn-wait-limit-s`.
//!
//! Everything here runs on the engine thread between tokens and prompt chunks. Without `--turn-grow` nothing here acts.

use super::*;
use super::super::chatpool::{Image, StateFile, Written};
use super::super::turns_policy::reread_prompt;
use crate::seats::{can_take_back, counted_wait, counts, floor_pieces, last_keeps_fixed, may_start, may_take_all, must_yield, next_move, seat_round, wait_line_due, waited_out, GrowCfg, GuardAction, Move, PoolView, RateLog, SeatErrors, VramGuard};
use std::time::Duration;

/// Attempts to map a seat's next rows when the driver refuses although enough looked free (each asks for a piece more).
const MAP_TRIES: usize = 4;
/// How long a store piece that could not be backed again is left alone.
const REFILL_PAUSE: Duration = Duration::from_secs(30);

/// State of growing seats.
pub(super) struct Grow {
    cfg: GrowCfg,
    /// store pieces the experts keep while a conversation could wait instead
    floor: usize,
    /// bytes of the largest growth step: spare room a piece taken back must leave
    margin: usize,
    /// free GPU memory when last asked (asking the driver at every token would cost time)
    last_free: std::cell::Cell<usize>,
    /// memory was freed or a conversation ended since the waiting ones were last tried
    changed: bool,
    tried: Instant,
    refill_after: Instant,
    /// least time between log lines of one kind (DSX_SEAT_LOG_ALL=1: every event)
    every: Duration,
    log_grew: RateLog,
    log_gave: RateLog,
    log_took: RateLog,
    log_wait: RateLog,
    log_error: RateLog,
    log_refused: RateLog,
    /// everything was given back and the log said so
    at_rest: bool,
    /// DSX_SEAT_TEST_PARK, for tests: where conversations are sent to wait as if memory had run out
    test_park: Vec<TestPark>,
    /// the error of the last look for memory for a conversation's start (`seat` then says "no memory")
    start_error: Option<String>,
    /// since the last "seat grew" line: steps, bytes, microseconds in the map calls (sum, longest)
    grew: (u64, usize, u64, u64),
    /// since the start: steps mapped, pieces given, pieces taken back, idle conversations parked for room, waits
    totals: [u64; 5],
    /// dynamic desktop-VRAM buffer maintainer (opt-out `DSX_VRAM_GUARD=0`)
    vram_guard: VramGuard,
}

/// A running conversation without a seat.
pub(super) struct Wait {
    /// the key tokens behind its saved state
    cached: Vec<u32>,
    /// its state on disk; None = it is read again from its tokens
    saved: Option<Saved>,
    then: Then,
    /// positions its seat must hold to go on
    tokens: usize,
    since: Instant,
    /// when the log last said that it still waits
    said: Option<Instant>,
    /// it has an image to encode: it needs the whole reserve besides its seat
    image: bool,
    /// when it was last tried with nobody running and did not fit: the others need not make way for it (`seats::counts`)
    alone: Option<Instant>,
    errors: SeatErrors,
}

/// What a waiting conversation does once it has a seat.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Then {
    /// go on reading the prompt from the saved state
    Prefill { at: usize, next_anchor: usize },
    /// go on writing from the saved state (`pending` was sent to the client, not stepped)
    Decode { pending: Option<u32> },
    /// start from its tokens (prompt and reply so far), like a new request
    Read,
}

/// A conversation's state and rewind points as files, in the format parked conversations use (used rows only: it loads
/// into a seat of any size).
struct Saved {
    file: std::path::PathBuf,
    points: Vec<(usize, std::path::PathBuf, Option<Vec<f32>>)>,
    bytes: u64,
    /// with a chat pool: the files as it knows them (part 0, then the points; the paths above are empty)
    pool: Option<Written>,
}

impl Saved {
    fn delete(&self) {
        debug_assert!(self.pool.is_none(), "files of the chat pool go by `ChatPool::abandon`");
        let _ = std::fs::remove_file(&self.file);
        for (_, f, _) in &self.points {
            let _ = std::fs::remove_file(f);
        }
    }
}

impl Wait {
    /// A new request without a seat: it starts from its prompt once it has one.
    pub(super) fn for_start() -> Wait {
        Wait { cached: vec![], saved: None, then: Then::Read, tokens: 1, since: Instant::now(), said: None, image: false, alone: None, errors: SeatErrors::default() }
    }

    /// Too early to try again: an image's conversation that is given a seat and loses it to the same check would go round
    /// without a pause.
    fn too_soon(&self) -> bool {
        self.image && self.since.elapsed() < Duration::from_secs(2)
    }

    /// Bytes on disk.
    pub(super) fn bytes(&self) -> u64 {
        self.saved.as_ref().map_or(0, |s| s.bytes)
    }

    /// The request ended while it waited (cancelled, at the wait limit, at a planned stop), with a chat pool: what is
    /// written already stays there as a saved conversation, one whose prompt was only partly read too.
    pub(super) fn into_pool(self, pool: &mut ChatPool) {
        let Some(w) = self.saved.and_then(|s| s.pool) else { return };
        let tokens = self.cached.len();
        if self.cached.is_empty() {
            return pool.abandon(&w);
        }
        match pool.publish(w, self.cached) {
            Ok(()) => tracing::info!(event = "turns", action = "parked", tokens, "conversation that waited for a seat ended; it stays in the chat pool"),
            Err(e) => tracing::warn!(event = "turns", action = "park-failed", tokens, error = %e, "conversation could not be saved in the chat pool"),
        }
    }

    /// The same without one: its saved state stays as a waiting (parked) conversation. (The caller puts it among the
    /// parked ones under their limit.)
    pub(super) fn into_parked(self, logits: Option<Vec<f32>>) -> Option<Parked> {
        let s = self.saved?;
        if self.cached.is_empty() {
            s.delete();
            return None;
        }
        let logits = logits.filter(|_| matches!(self.then, Then::Decode { .. }));
        let mut points = vec![];
        for (pos, f, lg) in s.points {
            match lg {
                Some(lg) => points.push((pos, f, lg)),
                None => {
                    let _ = std::fs::remove_file(&f);
                }
            }
        }
        Some(Parked { cached: self.cached, file: s.file, logits, points, bytes: s.bytes, at: Instant::now() })
    }
}

#[derive(Clone, Copy, Debug)]
enum TestPark {
    /// between prompt chunks, after this many tokens of the prompt
    Read(usize),
    /// after this many written tokens
    Wrote(usize),
}

/// DSX_SEAT_TEST_PARK="8192,+150": a conversation is parked once after 8192 prompt tokens and once after writing 150.
fn test_parks() -> Vec<TestPark> {
    let v = std::env::var("DSX_SEAT_TEST_PARK").unwrap_or_default();
    v.split(',').filter_map(|s| { let s = s.trim(); s.strip_prefix('+').map_or_else(|| s.parse().ok().map(TestPark::Read), |w| w.parse().ok().map(TestPark::Wrote)) }).collect()
}

impl Grow {
    /// Settings as resolved for this model and machine, with the startup line. An error when not even one conversation
    /// at the full context would fit.
    pub(super) fn new(cfg: GrowCfg, gm: &GpuModel) -> Result<Grow> {
        let free = gm.free_bytes()?;
        let (_, pieces) = gm.store_chunks();
        let full = gm.seat_bytes_at(gm.max_ctx());
        // (with the fixed part: the conversation may sit down in a slot beside the one that always keeps its own;
        // when decode prefill reclaim is active, reserve room for PrefillBufs too so prompts can always allocate)
        let prefill_need = if gm.reclaim_prefill_active() { gm.prefill_vram_bytes() } else { 0 };
        let one = full + gm.seat_fixed_bytes(SNAPS_PER_SLOT) + prefill_need;
        let floor = floor_pieces(pieces, cfg.floor, free.saturating_sub(cfg.reserve), cfg.piece, one).map_err(|e| anyhow::anyhow!("{e}"))?;
        let margin = gm.seat_bytes_at(1);
        let (biggest, padding, unfilled) = gm.store_padding();
        let mb = |b: usize| (b as f64 / 1e4).round() / 1e2;
        let now = Instant::now();
        let every = if std::env::var("DSX_SEAT_LOG_ALL").is_ok_and(|v| v == "1") { Duration::ZERO } else { Duration::from_secs(5) };
        let vram_guard = VramGuard::from_env();
        let vg_cfg = vram_guard.cfg();
        tracing::info!(
            event = "turns",
            action = "growing-seats",
            store_pieces = pieces,
            piece_mib = cfg.piece >> 20,
            piece_bytes = cfg.piece,
            floor_pieces = floor,
            largest_expert_mb = mb(biggest),
            padding_set_aside_mb = mb(padding),
            pieces_unfilled_mb = mb(unfilled),
            reserve_mib = cfg.reserve >> 20,
            free_mb = mb(free),
            free_bytes = free,
            ledger_bytes = gm.ledger_bytes(),
            step_tokens = cfg.step_tokens,
            wait_limit_s = cfg.wait_limit.as_secs(),
            first_step_mib = margin >> 20,
            seat_fixed_mb = mb(gm.seat_fixed_bytes(SNAPS_PER_SLOT)),
            seat_full_ctx_mb = mb(full),
            vram_guard = vg_cfg.enabled,
            vram_guard_poll_ms = vg_cfg.poll_interval.as_millis() as u64,
            vram_guard_reclaim_s = vg_cfg.reclaim_cooldown.as_secs(),
            vram_guard_deadband_mib = vg_cfg.reclaim_deadband >> 20,
            "conversation seats grow with their conversations; the main GPU's expert store is in pieces and loses the padding to them"
        );
        Ok(Grow {
            cfg,
            floor,
            margin,
            last_free: std::cell::Cell::new(free),
            changed: false,
            tried: now,
            refill_after: now,
            every,
            log_grew: RateLog::default(),
            log_gave: RateLog::default(),
            log_took: RateLog::default(),
            log_wait: RateLog::default(),
            log_error: RateLog::default(),
            log_refused: RateLog::default(),
            at_rest: true,
            test_park: test_parks(),
            start_error: None,
            grew: (0, 0, 0, 0),
            totals: [0; 5],
            vram_guard,
        })
    }
}

impl Turns {
    fn free_now(&self) -> Result<usize> {
        let free = self.gm.free_bytes()?;
        if let Some(g) = &self.grow {
            g.last_free.set(free);
        }
        Ok(free)
    }

    /// Free memory for a log line; a failed query shows the last answer.
    fn free_shown(&self) -> usize {
        self.free_now().unwrap_or_else(|_| self.grow.as_ref().map_or(0, |g| g.last_free.get()))
    }

    /// An error while memory was moved or looked for. It concerns one conversation, which waits, or none: it is logged
    /// and the others go on. (Only `seats_turn` counts errors against a conversation, those at its own tries.) Only an error that broke a GPU context is passed on and ends the step.
    pub(super) fn memory_error(&mut self, what: &str, e: anyhow::Error) -> Result<()> {
        if self.gm.context_ok().is_err() {
            return Err(e.context(format!("{what}; the GPU context is lost")));
        }
        let Some(g) = self.grow.as_mut() else { return Err(e) };
        g.refill_after = Instant::now() + REFILL_PAUSE;
        if let Some(held) = g.log_error.allow(Instant::now(), Duration::from_secs(5)) {
            tracing::warn!(event = "turns", action = "seat-memory-error", error = format!("{e:#}"), held_back = held, "{what}; the other conversations go on");
        }
        Ok(())
    }

    /// `memory_error` for the start of a conversation, new or waiting.
    pub(super) fn start_error(&mut self, e: anyhow::Error) -> Result<()> {
        let why = format!("{e:#}");
        self.memory_error("finding memory for a conversation's start failed, it waits", e)?;
        if let Some(g) = self.grow.as_mut() {
            g.start_error = Some(why);
        }
        Ok(())
    }

    fn waiting(&self) -> bool {
        self.seqs.values().any(|s| matches!(s.phase, Phase::Waiting))
    }

    /// Bytes mapped for slot `j`'s rows.
    fn rows(&self, j: usize) -> usize {
        if j == self.bound { self.gm.rows_bytes() } else { self.store[j].as_ref().map_or(0, |s| s.rows_bytes()) }
    }

    /// Bytes slot `j` would give back: all of it, or only its mapped rows when it is the last slot with memory (the
    /// model needs one slot's window rings to exist).
    fn freeable(&self, j: usize) -> usize {
        let rows = self.rows(j);
        if self.mem.iter().enumerate().any(|(k, &m)| m && k != j) { rows + self.gm.seat_fixed_bytes(SNAPS_PER_SLOT) } else { rows }
    }

    /// Is every slot with memory idle, and neither `me` nor one of `keep`? (Then one of them keeps its fixed part.)
    fn only_idle(&self, me: usize, keep: &[usize]) -> bool {
        (0..self.mem.len()).all(|j| !self.mem[j] || (j != me && !keep.contains(&j) && self.lineages[j].busy.is_none()))
    }

    /// Slots whose conversation is not running, longest idle first, except `me` and `keep`: (slot, bytes).
    fn idle_seats(&self, me: usize, keep: &[usize]) -> Vec<(usize, usize)> {
        let mut v: Vec<(Instant, usize, usize)> = (0..self.mem.len())
            .filter(|&j| self.mem[j] && j != me && !keep.contains(&j) && self.lineages[j].busy.is_none())
            .map(|j| (self.lineages[j].last_used_at, j, self.freeable(j)))
            .filter(|s| s.2 > 0)
            .collect();
        v.sort();
        let mut v: Vec<(usize, usize)> = v.into_iter().map(|(_, j, b)| (j, b)).collect();
        if self.only_idle(me, keep) {
            last_keeps_fixed(&mut v, self.gm.seat_fixed_bytes(SNAPS_PER_SLOT));
        }
        v
    }

    /// How long slot `j`'s conversation has had its seat this time (zero for one about to sit down).
    fn seated_for(&self, j: usize) -> Duration {
        self.lineages.get(j).and_then(|l| l.busy).and_then(|id| self.seqs.get(&id)).map_or(Duration::ZERO, |s| s.seated.elapsed())
    }

    /// Conversations that have a seat and run.
    fn running(&self) -> usize {
        self.seqs.values().filter(|s| s.slot != NO_SLOT).count()
    }

    /// The waiting conversations, longest wait first: (id, how long as far as it counts for the others).
    fn queue(&self) -> Vec<(u64, Duration)> {
        let mut v: Vec<(u64, &Wait)> = self.seqs.iter().filter(|(_, s)| matches!(s.phase, Phase::Waiting)).filter_map(|(&id, s)| s.wait.as_ref().map(|w| (id, w))).collect();
        v.sort_by_key(|w| w.1.since);
        v.into_iter().map(|(id, w)| (id, counted_wait(w.since.elapsed(), w.alone.map(|t| t.elapsed())))).collect()
    }

    /// The longest wait that counts.
    fn longest_wait(&self) -> Option<Duration> {
        self.queue().into_iter().map(|w| w.1).max()
    }

    /// Does a conversation wait that running ones must share with?
    fn others_press(&self) -> bool {
        self.seqs.values().filter(|s| matches!(s.phase, Phase::Waiting)).any(|s| s.wait.as_ref().is_none_or(|w| counts(w.alone.map(|t| t.elapsed()))))
    }

    fn others_running(&self, me: usize) -> bool {
        (0..self.mem.len()).any(|k| k != me && self.mem[k] && self.lineages[k].busy.is_some())
    }

    /// The next move (`seats::next_move`) when slot `me` needs `need` bytes and `free` are free. Changes nothing.
    fn next(&self, free: usize, need: usize, me: usize, keep: &[usize], whole: bool) -> Move {
        let g = self.grow.as_ref().unwrap();
        let idle = self.idle_seats(me, keep);
        let no_seat = self.mem.get(me).is_some_and(|m| !m);
        let reuse = if no_seat && self.only_idle(me, keep) { self.gm.seat_fixed_bytes(SNAPS_PER_SLOT) } else { 0 };
        let must_share = !may_take_all(self.others_running(me), self.others_press(), self.seated_for(me));
        next_move(&PoolView { free, need, reserve: g.cfg.reserve, piece: g.cfg.piece, backed: self.gm.store_chunks().0, floor: g.floor, idle: &idle, must_share, whole, reuse })
    }

    /// Could slot `me` be made to hold `tokens` positions (with `whole`: and the reserve be whole)? Its own rows count: they
    /// are used or given back. Changes nothing.
    fn could_hold(&self, me: usize, tokens: usize, keep: &[usize], whole: bool) -> Result<bool> {
        let (own, fixed) = if self.mem[me] { (self.rows(me), 0) } else { (0, self.gm.seat_fixed_bytes(SNAPS_PER_SLOT)) };
        Ok(self.next(self.free_now()? + own, fixed + self.gm.seat_bytes_at(tokens), me, keep, whole).has_room())
    }

    /// Free `need` bytes above the reserve for slot `me`, in the order of `seats::next_move`; `keep` are slots a copy is
    /// about to read; with `whole` the reserve is never used. False = the conversation must wait (nothing was moved when
    /// there is not enough to move). Slots may be rebound.
    fn make_room(&mut self, need: usize, me: usize, keep: &[usize], whole: bool) -> Result<bool> {
        let Some(g) = &self.grow else { return Ok(true) };
        let cfg = g.cfg;
        // each round gives a piece or empties a seat, so this ends
        loop {
            let free = self.free_now()?;
            match self.next(free, need, me, keep, whole) {
                Move::Fits => return Ok(true),
                Move::UseReserve => {
                    tracing::warn!(event = "turns", action = "reserve-used", slot = me, need, free, reserve = cfg.reserve, "the only running conversation takes memory from the reserve");
                    return Ok(true);
                }
                mv @ (Move::GivePiece | Move::GiveBelowFloor) => {
                    let t = Instant::now();
                    let Some(moved) = self.gm.give_chunk()? else { return Ok(false) };
                    self.note_piece(true, moved, t, mv == Move::GiveBelowFloor);
                }
                Move::ParkIdle(k) => {
                    let tokens = self.lineages[k].cached.len();
                    let t = Instant::now();
                    self.empty_seat(k)?;
                    self.grow.as_mut().unwrap().totals[3] += 1;
                    tracing::info!(event = "turns", action = "idle-parked-for-room", slot = k, tokens, for_slot = me, need, ms = t.elapsed().as_millis() as u64, "another conversation grew: the one idle longest gave up its seat");
                }
                Move::Wait => return Ok(false),
                Move::Exhausted => {
                    let held = self.grow.as_mut().unwrap().log_wait.allow(Instant::now(), Duration::from_secs(30));
                    if held.is_some() {
                        tracing::error!(event = "turns", action = "gpu-memory-exhausted", need, free, "the only conversation finds no GPU memory, even if the expert store and every idle seat gave theirs (another program on this GPU?); it waits");
                    }
                    return Ok(false);
                }
            }
        }
    }

    /// Slot `j`'s conversation goes to disk (if its state is complete) and its memory back to the pool.
    fn empty_seat(&mut self, j: usize) -> Result<()> {
        let tokens = self.lineages[j].cached.len();
        if !self.park(j) {
            tracing::warn!(event = "turns", action = "cache-lost", slot = j, tokens, "the memory of an idle conversation is needed, and it could not be saved: what came since its last save is read again when it goes on");
        }
        self.forget(j);
        self.free_seat(j)
    }

    /// Give back the memory of slot `j`, whose conversation is gone. Between tokens only. The last slot with memory
    /// keeps its fixed part and gives back its rows.
    fn free_seat(&mut self, j: usize) -> Result<()> {
        debug_assert!(self.lineages[j].cached.is_empty() && self.lineages[j].points.is_empty());
        if let Some(k) = (0..self.mem.len()).find(|&k| k != j && self.mem[k]) {
            if self.bound == j {
                self.bind(k);
            }
            // no kernel on any stream may still read the pages, and no expert copy be in flight, when they go
            self.gm.settle()?;
            drop(self.store[j].take());
            for _ in 0..SNAPS_PER_SLOT {
                drop(self.pool.pop());
            }
            self.mem[j] = false;
        } else {
            self.bind(j);
            self.gm.reset();
            self.gm.trim_seat(0)?;
        }
        self.free_shown();
        if let Some(g) = self.grow.as_mut() {
            g.changed = true;
        }
        Ok(())
    }

    /// Before rows are written: slot `j` is bound and has memory for the first `tokens` positions afterwards. False =
    /// there is none and the conversation must wait (`wait_for_seat`). Always true without `--turn-grow`.
    pub(super) fn grow_seat(&mut self, j: usize, tokens: usize, keep: &[usize]) -> Result<bool> {
        if self.grow.is_none() {
            return Ok(true);
        }
        match self.map_rows(j, tokens, keep) {
            Ok(ok) => Ok(ok),
            Err(e) => {
                self.memory_error("finding memory for a growing conversation failed, it waits", e)?;
                self.bind(j);
                Ok(self.gm.seat_covers(tokens))
            }
        }
    }

    fn map_rows(&mut self, j: usize, tokens: usize, keep: &[usize]) -> Result<bool> {
        self.bind(j);
        let mut extra = 0;
        for _ in 0..MAP_TRIES {
            if self.gm.seat_covers(tokens) {
                return Ok(true);
            }
            let need = self.gm.seat_need(tokens) + extra;
            if !self.make_room(need, j, keep, false)? {
                self.bind(j);
                return Ok(false);
            }
            self.bind(j);
            let t = Instant::now();
            let r = self.gm.map_seat(tokens);
            let us = t.elapsed().as_micros() as u64;
            match r {
                Ok(bytes) => self.note_grown(j, tokens, bytes, us),
                Err(e) => {
                    // enough looked free but the driver refused: what was mapped stays, the rest gets a piece more room
                    extra += self.grow.as_ref().unwrap().cfg.piece;
                    self.note_refused("map-refused", j, tokens, e);
                }
            }
        }
        Ok(self.gm.seat_covers(tokens))
    }

    /// Slot `j` has memory (its fixed part too) for the first `tokens` positions and is bound; false = not now.
    fn seat_room(&mut self, j: usize, tokens: usize, keep: &[usize]) -> Result<bool> {
        if !self.mem[j] {
            let t = Instant::now();
            let need = self.gm.seat_fixed_bytes(SNAPS_PER_SLOT) + self.gm.seat_bytes_at(tokens);
            if !self.make_room(need, j, keep, false)? {
                return Ok(false);
            }
            let made = (|| -> Result<(SeqSlot, Vec<Snapshot>)> {
                let slot = self.gm.alloc_slot()?;
                let snaps = (0..SNAPS_PER_SLOT).map(|_| self.gm.alloc_snapshot()).collect::<Result<Vec<_>>>()?;
                Ok((slot, snaps))
            })();
            match made {
                Ok((slot, snaps)) => {
                    self.pool.extend(snaps);
                    self.store[j] = Some(slot);
                    self.mem[j] = true;
                }
                Err(e) => {
                    self.note_refused("seat-refused", j, tokens, e);
                    return Ok(false);
                }
            }
            let (backed, total) = self.gm.store_chunks();
            tracing::info!(event = "turns", action = "seat-opened", slot = j, tokens, store_pieces = backed, store_pieces_total = total, ms = t.elapsed().as_millis() as u64, "conversation seat opened");
        }
        self.grow_seat(j, tokens, keep)
    }

    /// The driver refused memory that looked free (at most a line every 5 s: a waiting conversation tries again often).
    fn note_refused(&mut self, action: &str, j: usize, tokens: usize, e: anyhow::Error) {
        let Some(g) = self.grow.as_mut() else { return };
        // what was freed for it stays free for a while: the store would take it back before the next try
        g.refill_after = Instant::now() + REFILL_PAUSE;
        if let Some(held) = g.log_refused.allow(Instant::now(), Duration::from_secs(5)) {
            tracing::warn!(event = "turns", action, slot = j, tokens, error = format!("{e:#}"), held_back = held, "the driver refused memory for a conversation seat; trying again with more room or later");
        }
    }

    fn note_grown(&mut self, j: usize, tokens: usize, bytes: usize, us: u64) {
        let free = self.free_shown();
        let mapped = self.gm.rows_bytes();
        let (backed, total) = self.gm.store_chunks();
        let g = self.grow.as_mut().unwrap();
        g.at_rest = false;
        g.totals[0] += 1;
        g.grew = (g.grew.0 + 1, g.grew.1 + bytes, g.grew.2 + us, g.grew.3.max(us));
        if let Some(held) = g.log_grew.allow(Instant::now(), g.every) {
            let (steps, added, sum, max) = std::mem::take(&mut g.grew);
            tracing::info!(event = "turns", action = "seat-grew", slot = j, tokens, seat_bytes = mapped, added_bytes = added, steps, map_us = sum, map_us_longest = max, free_bytes = free, store_pieces = backed, store_pieces_total = total, held_back = held, steps_total = g.totals[0], "conversation seat grew");
        }
    }

    fn note_piece(&mut self, gave: bool, experts: usize, t: Instant, below_floor: bool) {
        let free = self.free_shown();
        let (backed, total) = self.gm.store_chunks();
        let g = self.grow.as_mut().unwrap();
        g.totals[if gave { 1 } else { 2 }] += 1;
        let (every, ms) = (g.every, t.elapsed().as_millis() as u64);
        let held = if gave { g.log_gave.allow(Instant::now(), every) } else { g.log_took.allow(Instant::now(), every) };
        let (gave_total, took_total) = (g.totals[1], g.totals[2]);
        if let Some(held) = held {
            if gave {
                tracing::info!(event = "turns", action = "store-gave-piece", experts_to_cpu = experts, below_floor, store_pieces = backed, store_pieces_total = total, free_bytes = free, ms, held_back = held, gave_total, took_total, "expert store gave a piece to the conversation seats");
            } else {
                tracing::info!(event = "turns", action = "store-took-piece", experts_to_gpu = experts, store_pieces = backed, store_pieces_total = total, free_bytes = free, ms, held_back = held, gave_total, took_total, "expert store took a piece back");
            }
        }
    }

    /// The expert store takes back up to `max` pieces the seats no longer need. True when another could follow.
    fn refill_store(&mut self, max: usize) -> Result<bool> {
        let waiting = self.others_press();
        for k in 0..=max {
            let (backed, total) = self.gm.store_chunks();
            let g = self.grow.as_ref().unwrap();
            if backed >= total || waiting || Instant::now() < g.refill_after {
                return Ok(false);
            }
            let (cfg, margin) = (g.cfg, g.margin);
            if !can_take_back(self.free_now()?, cfg.reserve, margin, cfg.piece, backed, total, waiting) {
                return Ok(false);
            }
            if k == max {
                return Ok(true);
            }
            let t = Instant::now();
            match self.gm.take_chunk() {
                Ok(Some(n)) => self.note_piece(false, n, t, false),
                Ok(None) => return Ok(false),
                Err(e) => {
                    // the store stays a piece smaller and tries again later; nothing depends on it
                    tracing::warn!(event = "turns", action = "store-refill-failed", error = %e, "an expert store piece could not be backed again");
                    self.grow.as_mut().unwrap().refill_after = Instant::now() + REFILL_PAUSE;
                    return Ok(false);
                }
            }
        }
        Ok(false)
    }

    /// Idle slots past the limit give everything back (the last one its rows).
    pub(super) fn release_idle_seats(&mut self, quiet: bool) -> Result<()> {
        if let Err(e) = self.empty_idle_seats(quiet) {
            self.memory_error("an idle conversation's memory could not be given back, tried again later", e)?;
            // (an instant ahead counts as zero seconds ago)
            self.idle_checked = Instant::now() + REFILL_PAUSE;
        }
        Ok(())
    }

    fn empty_idle_seats(&mut self, quiet: bool) -> Result<()> {
        let idle: Vec<usize> = (0..self.mem.len())
            .filter(|&j| self.mem[j] && self.lineages[j].busy.is_none() && self.lineages[j].last_used_at.elapsed() >= self.idle_release && self.freeable(j) > 0)
            .collect();
        for j in self.calls.until(quiet, idle) {
            // releasing one may have made this the last one
            if self.freeable(j) == 0 {
                continue;
            }
            let t = Instant::now();
            let tokens = self.lineages[j].cached.len();
            if !self.park_for_release(j) {
                continue;
            }
            self.forget(j);
            self.free_seat(j)?;
            let free = self.free_shown();
            tracing::info!(event = "turns", action = "slot-released", slot = j, tokens, free_bytes = free, ms = t.elapsed().as_millis() as u64, "idle conversation gave its seat's memory back");
        }
        Ok(())
    }

    /// (c) Running conversation `id` finds no memory for its first `tokens` positions: its state goes to disk, its seat
    /// to the others, and it waits for a seat (`seat_waiting`) ahead of new requests. If it cannot be saved it is read
    /// again later from its prompt and the reply so far.
    pub(super) fn wait_for_seat(&mut self, id: u64, tokens: usize) -> Result<()> {
        let t = Instant::now();
        let j = self.seqs[&id].slot;
        // N1: materialize deferred greedy GPU logits before saving/parking or fairness-yielding this slot.
        if self.gpu_logits.is_some_and(|(gj, _)| gj == j) {
            self.materialize_gpu_logits()?;
        }
        self.bind(j);
        let saved = self.save_running(j);
        let cached = std::mem::take(&mut self.lineages[j].cached);
        self.forget(j);
        self.lineages[j].busy = None;
        self.lineages[j].last_used_at = Instant::now();
        let s = self.seqs.get_mut(&id).unwrap();
        let then = match std::mem::replace(&mut s.phase, Phase::Waiting) {
            Phase::Prefill { at, next_anchor } => Then::Prefill { at, next_anchor },
            Phase::Decode { pending } => Then::Decode { pending },
            // it reads the shared start itself when it is seated again
            Phase::Follow { .. } | Phase::Waiting | Phase::Failed => {
                let iv = self.anchor_interval;
                Then::Prefill { at: s.start, next_anchor: if iv > 0 { (s.start / iv + 1) * iv } else { usize::MAX } }
            }
        };
        s.slot = NO_SLOT;
        let (bytes, have) = (saved.as_ref().map_or(0, |s| s.bytes), cached.len());
        let kept = saved.is_some();
        s.wait = Some(Wait { cached, saved, then, tokens, since: Instant::now(), said: None, image: false, alone: None, errors: SeatErrors::default() });
        if !kept {
            self.read_again(id);
        }
        if let Err(e) = self.free_seat(j) {
            // the slot is empty and idle but keeps its memory: whoever needs it next takes it from there
            self.memory_error("a waiting conversation's memory could not be given back yet", e)?;
        }
        let (running, waiting) = (self.seqs.values().filter(|s| !matches!(s.phase, Phase::Waiting)).count(), self.seqs.len());
        let g = self.grow.as_mut().unwrap();
        g.totals[4] += 1;
        // its own memory alone does not seat it again: wait for something else to change
        (g.changed, g.tried) = (false, Instant::now());
        if let Some(held) = g.log_wait.allow(Instant::now(), g.every) {
            tracing::info!(event = "turns", action = "parked-for-memory", seq = id, slot = j, tokens = have, needs_tokens = tokens, bytes, saved = kept, running, waiting = waiting - running, ms = t.elapsed().as_millis() as u64, held_back = held, waits_total = g.totals[4], "no GPU memory for this conversation to grow: it waits for a seat and goes on from there");
        }
        Ok(())
    }

    /// A new request found no memory for its start.
    pub(super) fn note_queued(&mut self, id: u64) {
        let prompt = self.seqs[&id].prompt.len();
        let g = self.grow.as_mut().unwrap();
        g.totals[4] += 1;
        (g.changed, g.tried) = (false, Instant::now());
        tracing::info!(event = "turns", action = "waits-for-seat", seq = id, prompt_len = prompt, waits_total = g.totals[4], "no GPU memory for this conversation's start yet; it waits for a seat");
    }

    /// Slot `j`'s live state (bound) and rewind points as files. None when parking is off, there is nothing to save or
    /// it fails.
    fn save_running(&mut self, j: usize) -> Option<Saved> {
        if self.chats.is_some() {
            return self.save_running_in_pool(j);
        }
        if self.park_max == 0 || self.lineages[j].cached.is_empty() {
            return None;
        }
        self.park_seq += 1;
        let base = self.park_dir.join(format!("{}", self.park_seq));
        let mut s = Saved { file: base.with_extension("dsxs"), points: vec![], bytes: 0, pool: None };
        let r = (|| -> Result<()> {
            let img = self.gm.export_state(&self.lineages[j].cached, &self.state_ctx)?;
            s.bytes = img.len() as u64;
            std::fs::write(&s.file, &img)?;
            drop(img);
            for (k, q) in self.lineages[j].points.iter().enumerate() {
                let f = self.park_dir.join(format!("{}-{k}.dsxr", self.park_seq));
                let b = self.gm.export_rewind(&q.snap)?;
                s.points.push((q.pos, f.clone(), q.logits.clone()));
                s.bytes += b.len() as u64;
                std::fs::write(&f, &b)?;
            }
            Ok(())
        })();
        match r {
            Ok(()) => Some(s),
            Err(e) => {
                s.delete();
                tracing::warn!(event = "turns", action = "park-failed", slot = j, error = %e, "running conversation could not be written to disk; it will be read again");
                None
            }
        }
    }

    /// `save_running` with a chat pool: the files are written there without an index, so no start takes them for a
    /// finished conversation, and nothing removes them while the conversation waits.
    fn save_running_in_pool(&mut self, j: usize) -> Option<Saved> {
        let l = &self.lineages[j];
        // (from a state with invalid numbers it must not go on: it is read again)
        if l.cached.is_empty() || l.bad {
            return None;
        }
        let r = (|| -> Result<Saved> {
            self.chats.as_mut().expect("a chat pool").make_room(persist::state_size(&self.gm, &self.state_ctx, l.points.len()), false)?;
            let state = self.gm.export_state(&l.cached, &self.state_ctx)?;
            let points = l.points.iter().map(|q| Ok((q.pos, self.gm.export_rewind(&q.snap)?, q.logits.as_deref()))).collect::<Result<Vec<_>>>()?;
            let mut images = vec![Image { pos: l.cached.len(), payload: &state, logits: l.logits.as_deref() }];
            images.extend(points.iter().map(|(pos, b, logits)| Image { pos: *pos, payload: b, logits: *logits }));
            let w = self.chats.as_mut().expect("a chat pool").write(&images, &|| false)?.expect("nothing stops it");
            let points = l.points.iter().map(|q| (q.pos, Default::default(), q.logits.clone())).collect();
            Ok(Saved { file: Default::default(), points, bytes: w.bytes, pool: Some(w) })
        })();
        r.map_err(|e| tracing::warn!(event = "turns", action = "park-failed", slot = j, error = %e, "running conversation could not be written to disk; it will be read again")).ok()
    }

    /// A waiting conversation's state (`point` None) or one of its rewind points, from disk.
    fn read_waiting(&self, s: &Saved, point: Option<usize>) -> Result<StateFile> {
        match (&s.pool, &self.chats) {
            (Some(_), Some(p)) if p.stuck() => anyhow::bail!("the chat pool's disk does not answer"),
            (Some(w), Some(p)) => Ok(p.read_part(&w.id, &w.parts[point.map_or(0, |k| k + 1)])?),
            _ => Ok(StateFile::plain(std::fs::read(point.map_or(&s.file, |k| &s.points[k].1))?)),
        }
    }

    /// Does a conversation other than slot `j`'s wait for a seat with its state on disk?
    pub(super) fn waits_on_disk(&self, j: usize) -> bool {
        self.seqs.values().any(|s| s.slot != j && s.wait.as_ref().is_some_and(|w| w.saved.is_some()))
    }

    /// The saved states are not to be trusted any more (chat pool): the conversations that wait for a seat lose theirs
    /// and are read again. Returns how many.
    pub(super) fn distrust_waiting(&mut self) -> usize {
        let Some(p) = self.chats.as_mut() else { return 0 };
        let mut ids = vec![];
        for (&id, s) in &mut self.seqs {
            if let Some(w) = s.wait.as_mut().and_then(|w| w.saved.take()).and_then(|s| s.pool) {
                p.abandon(&w);
                ids.push(id);
            }
        }
        for &id in &ids {
            self.read_again(id);
        }
        ids.len()
    }

    /// Waiting conversation `id` has no saved state (any more): make the reply so far part of its prompt, so reading it
    /// again leads to the next token to sample.
    fn read_again(&mut self, id: u64) {
        let s = self.seqs.get_mut(&id).unwrap();
        let w = s.wait.as_mut().expect("a waiting conversation");
        let pending = if let Then::Decode { pending } = w.then { pending } else { None };
        if !w.cached.is_empty() {
            tracing::warn!(event = "turns", action = "read-again", seq = id, tokens = w.cached.len(), "a waiting conversation's state is not on disk: its prompt and reply so far are read again, which takes time and can change how the reply goes on");
        }
        reread_prompt(&mut s.prompt, &mut s.key, &w.cached, pending);
        w.cached.clear();
        w.then = Then::Read;
        w.tokens = 1;
        // image spans are encoded again for the chunks that read them
        s.images = None;
        s.resume = None;
        s.logits = None;
    }

    /// Rate-limited dynamic desktop-VRAM buffer check (`cuMemGetInfo_v2`). Safe to call between engine steps and
    /// from `seats_idle()` (never wakes `cpu-experts`). Returns `false` so idle loops stay on `IDLE_TICK` sleep.
    ///
    /// Under external VRAM pressure, pieces are given back to CUDA until `free >= reserve` or `floor_pieces` is hit
    /// (with a single warning on entering the clamped state). Reclaim waits for `reserve + piece + max(margin, 256 MiB)`
    /// free continuously for `reclaim_cooldown` (default 5 s) and takes at most 1 piece per cooldown tick.
    fn vram_guard_step(&mut self, waiting: bool) -> Result<bool> {
        let now = Instant::now();
        if !self.grow.as_ref().unwrap().vram_guard.should_poll(now) {
            return Ok(false);
        }
        let mut free = self.free_now()?;
        let (mut backed, total) = self.gm.store_chunks();
        let (cfg, floor, margin, deadband, refill_paused) = {
            let g = self.grow.as_ref().unwrap();
            (g.cfg, g.floor, g.margin, g.vram_guard.cfg().reclaim_deadband, now < g.refill_after)
        };
        let action = self.grow.as_mut().unwrap().vram_guard.evaluate(
            now, free, cfg.reserve, margin, cfg.piece, backed, total, floor, waiting, refill_paused,
        );
        match action {
            GuardAction::None => Ok(false),
            GuardAction::AtFloor { entered_floor } => {
                if entered_floor {
                    tracing::warn!(
                        event = "turns",
                        action = "vram-guard-floor",
                        free_bytes = free,
                        reserve_bytes = cfg.reserve,
                        store_pieces = backed,
                        store_pieces_total = total,
                        floor_pieces = floor,
                        "external VRAM pressure below reserve, but expert store is already at floor_pieces"
                    );
                }
                Ok(false)
            }
            GuardAction::Give => {
                let mut given = 0usize;
                while free < cfg.reserve && backed > floor {
                    let t = Instant::now();
                    let Some(moved) = self.gm.give_chunk()? else { break };
                    given += 1;
                    self.note_piece(true, moved, t, false);
                    free = self.free_now()?;
                    backed = self.gm.store_chunks().0;
                }
                if given > 0 {
                    tracing::info!(
                        event = "turns",
                        action = "vram-guard-shrank",
                        pieces_given = given,
                        free_bytes = free,
                        reserve_bytes = cfg.reserve,
                        store_pieces = backed,
                        store_pieces_total = total,
                        floor_pieces = floor,
                        "vram guard gave store piece(s) to restore reserve"
                    );
                }
                if free < cfg.reserve && backed <= floor && self.grow.as_mut().unwrap().vram_guard.mark_at_floor() {
                    tracing::warn!(
                        event = "turns",
                        action = "vram-guard-floor",
                        free_bytes = free,
                        reserve_bytes = cfg.reserve,
                        store_pieces = backed,
                        store_pieces_total = total,
                        floor_pieces = floor,
                        "external VRAM pressure below reserve after reaching floor_pieces"
                    );
                }
                Ok(false)
            }
            GuardAction::Take => {
                let t = Instant::now();
                match self.gm.take_chunk() {
                    Ok(Some(n)) => {
                        self.note_piece(false, n, t, false);
                        let free_after = self.free_shown();
                        let (backed_after, total_after) = self.gm.store_chunks();
                        tracing::info!(
                            event = "turns",
                            action = "vram-guard-reclaimed",
                            experts_to_gpu = n,
                            free_bytes = free_after,
                            reserve_bytes = cfg.reserve,
                            deadband_bytes = margin.max(deadband),
                            store_pieces = backed_after,
                            store_pieces_total = total_after,
                            "vram guard reclaimed one store piece after sustained headroom"
                        );
                        Ok(false)
                    }
                    Ok(None) => Ok(false),
                    Err(e) => {
                        tracing::warn!(event = "turns", action = "store-refill-failed", error = %e, "an expert store piece could not be backed again");
                        self.grow.as_mut().unwrap().refill_after = Instant::now() + REFILL_PAUSE;
                        Ok(false)
                    }
                }
            }
        }
    }

    /// Seat the conversations that wait, oldest first, while there is memory; then maintain the desktop-VRAM reserve
    /// (when `DSX_VRAM_GUARD` is enabled, rate-limited by `DSX_VRAM_GUARD_MS`; otherwise only refill freed seat memory).
    /// Each call is cheap when nothing changed.
    pub(super) fn seats_turn(&mut self) -> Result<()> {
        let Some(g) = &self.grow else { return Ok(()) };
        let due = g.changed || g.tried.elapsed() >= Duration::from_secs(1);
        if self.waiting() {
            if !due && self.running() > 0 {
                return Ok(());
            }
            let queue = self.queue();
            let waited: Vec<Duration> = queue.iter().map(|w| w.1).collect();
            seat_round(&waited, self.running(), |k| {
                let id = queue[k].0;
                self.grow.as_mut().unwrap().start_error = None;
                let (sat, error) = match self.seat_waiting(id) {
                    Ok(sat) => (sat, self.grow.as_mut().unwrap().start_error.take()),
                    Err(e) => {
                        let why = format!("{e:#}");
                        self.memory_error("seating a waiting conversation failed, it goes on waiting", e)?;
                        (false, Some(why))
                    }
                };
                let alone = self.running() == 0;
                if let Some(w) = self.seqs.get_mut(&id).and_then(|s| s.wait.as_mut()).filter(|w| !sat && !w.too_soon()) {
                    let now = Instant::now();
                    w.errors.tried(now, error);
                    if alone {
                        w.alone = Some(now);
                    }
                }
                anyhow::Ok(sat)
            })?;
            let g = self.grow.as_mut().unwrap();
            (g.changed, g.tried) = (false, Instant::now());
            self.fail_waited_out();
            self.say_who_waits();
            if self.running() == 0 {
                // nobody runs and nobody can sit down (another program holds the GPU): do not spin
                std::thread::sleep(Duration::from_millis(100));
                self.give_up_on_errors();
            } else {
                self.yield_turn()?;
            }
            // beside conversations that do not fit even alone the store is looked after as if nobody waited
            if self.others_press() {
                return Ok(());
            }
        }
        if self.grow.as_ref().unwrap().vram_guard.is_enabled() {
            if due {
                let g = self.grow.as_mut().unwrap();
                (g.changed, g.tried) = (false, Instant::now());
            }
            let waiting = self.others_press();
            if let Err(e) = self.vram_guard_step(waiting) {
                self.memory_error("moving a piece of the expert store failed, tried again later", e)?;
            }
        } else if due {
            // DSX_VRAM_GUARD=0: external-VRAM shrink polling disabled; only refill freed seat memory.
            let g = self.grow.as_mut().unwrap();
            (g.changed, g.tried) = (false, Instant::now());
            if let Err(e) = self.refill_store(1) {
                self.memory_error("moving a piece of the expert store failed, tried again later", e)?;
            }
        }
        Ok(())
    }

    /// The only running conversation holds more than its share and had its turn: it waits behind those that do not fit
    /// beside it.
    fn yield_turn(&mut self) -> Result<()> {
        let Some(longest) = self.longest_wait() else { return Ok(()) };
        let Some((id, j)) = self.seqs.iter().find(|(_, s)| s.slot != NO_SLOT && matches!(s.phase, Phase::Prefill { .. } | Phase::Decode { .. })).map(|(&id, s)| (id, s.slot)) else { return Ok(()) };
        let held = self.seated_for(j);
        if !must_yield(self.running(), self.gm.store_chunks().0, self.grow.as_ref().unwrap().floor, held, longest) {
            return Ok(());
        }
        self.bind(j);
        let tokens = self.gm.pos + 1;
        tracing::info!(event = "turns", action = "turn-over", seq = id, slot = j, tokens, seated_s = held.as_secs(), longest_wait_s = longest.as_secs(), "this conversation needs the GPU nearly alone and others wait: it lets them go first");
        self.wait_for_seat(id, tokens)
    }

    /// Conversations past the wait limit (`--turn-wait-limit-s`) fail; `finish` keeps their state on disk.
    fn fail_waited_out(&mut self) {
        let limit = self.grow.as_ref().unwrap().cfg.wait_limit;
        for (&id, s) in self.seqs.iter_mut().filter(|(_, s)| matches!(s.phase, Phase::Waiting)) {
            let Some(w) = s.wait.as_ref() else { continue };
            let Some(why) = waited_out(w.since.elapsed(), limit, w.saved.is_some()) else { continue };
            tracing::error!(event = "turns", action = "waited-out", seq = id, waited_s = w.since.elapsed().as_secs(), needs_tokens = w.tokens, kept = w.saved.is_some(), "no GPU memory came free for this conversation within --turn-wait-limit-s: its request fails");
            s.phase = Phase::Failed;
            self.failed.push((id, why));
        }
    }

    /// A line about each conversation that has waited for a minute, then once a minute.
    fn say_who_waits(&mut self) {
        let (running, free) = (self.running(), self.grow.as_ref().map_or(0, |g| g.last_free.get()));
        let (backed, total) = self.gm.store_chunks();
        for (&id, s) in self.seqs.iter_mut().filter(|(_, s)| matches!(s.phase, Phase::Waiting)) {
            let Some(w) = s.wait.as_mut() else { continue };
            if wait_line_due(w.since.elapsed(), w.said.map(|t| t.elapsed())) {
                w.said = Some(Instant::now());
                tracing::warn!(event = "turns", action = "still-waiting", seq = id, waited_s = w.since.elapsed().as_secs(), needs_tokens = w.tokens, running, free_bytes = free, store_pieces = backed, store_pieces_total = total, "a conversation still waits for a seat");
            }
        }
    }

    /// May a new request look for a seat now, or does it queue behind the waiting ones?
    pub(super) fn starts_at_once(&self) -> bool {
        self.grow.is_none() || may_start(self.running(), self.longest_wait())
    }

    /// Nobody runs: a conversation that errors kept from a seat for long enough fails with the last of them. (A mere lack
    /// of memory, held by another program, only waits.)
    fn give_up_on_errors(&mut self) {
        let mut v: Vec<(u64, &mut Wait)> = self.seqs.iter_mut().filter(|(_, s)| matches!(s.phase, Phase::Waiting)).filter_map(|(&id, s)| s.wait.as_mut().map(|w| (id, w))).collect();
        v.sort_by_key(|w| w.1.since);
        let ids: Vec<u64> = v.iter().map(|w| w.0).collect();
        let mut errors: Vec<&mut SeatErrors> = v.into_iter().map(|w| &mut w.1.errors).collect();
        let Some((k, why)) = SeatErrors::give_up(Instant::now(), &mut errors) else { return };
        tracing::error!(event = "turns", action = "seat-memory-gave-up", seq = ids[k], error = %why, "this error kept the conversation from a seat for {} s: it fails", SeatErrors::GIVE_UP.as_secs());
        self.seqs.get_mut(&ids[k]).unwrap().phase = Phase::Failed;
        self.failed.push((ids[k], format!("no conversation seat: {why}")));
    }

    /// Is the reserve whole, for the image encoder, after making room like for slot `me` (NO_SLOT: for nobody seated)?
    /// Unlike a growing seat, an image never works in a reserve partly used up: encoding would fail the request.
    fn reserve_whole(&mut self, me: usize) -> Result<bool> {
        let Some(reserve) = self.grow.as_ref().map(|g| g.cfg.reserve) else { return Ok(true) };
        Ok(self.make_room(0, me, &[], true)? && self.free_now()? >= reserve)
    }

    /// The same for running slot `j`, which is bound afterwards; false = its conversation must wait (`wait_for_image`).
    pub(super) fn reserve_ready(&mut self, j: usize) -> Result<bool> {
        let r = self.reserve_whole(j);
        self.bind(j);
        r.or_else(|e| self.memory_error("restoring the memory reserve for an image failed, the conversation waits", e).map(|_| false))
    }

    /// `wait_for_seat` until the reserve is whole too.
    pub(super) fn wait_for_image(&mut self, id: u64, tokens: usize) -> Result<()> {
        self.wait_for_seat(id, tokens)?;
        if let Some(w) = self.seqs.get_mut(&id).and_then(|s| s.wait.as_mut()) {
            w.image = true;
        }
        Ok(())
    }

    /// No conversation runs: run rate-limited VRAM guard maintenance (or `refill_store` when `DSX_VRAM_GUARD=0`).
    /// Never wakes `cpu-experts` (`handoff.rs`). True only when more immediate work could follow.
    pub(super) fn seats_idle(&mut self) -> bool {
        if self.grow.is_none() {
            return false;
        }
        let more = if self.grow.as_ref().unwrap().vram_guard.is_enabled() {
            let waiting = self.others_press();
            self.vram_guard_step(waiting).unwrap_or_else(|e| {
                let g = self.grow.as_mut().unwrap();
                g.refill_after = Instant::now() + REFILL_PAUSE;
                if let Some(held) = g.log_error.allow(Instant::now(), Duration::from_secs(5)) {
                    tracing::warn!(event = "turns", action = "vram-guard-error", error = %e, held_back = held, "vram guard check failed while idle; tried again later");
                }
                false
            })
        } else {
            self.refill_store(1).unwrap_or_else(|e| {
                tracing::warn!(event = "turns", error = %e, "giving memory back to the expert store failed; tried again later");
                self.grow.as_mut().unwrap().refill_after = Instant::now() + REFILL_PAUSE;
                false
            })
        };
        if !more {
            self.say_at_rest();
        }
        more
    }

    /// Every conversation gave its memory back and the store took what it may: one line, to compare with the one at load.
    fn say_at_rest(&mut self) {
        let rows = self.gm.rows_bytes() + self.store.iter().flatten().map(|s| s.rows_bytes()).sum::<usize>();
        let g = self.grow.as_ref().unwrap();
        if g.at_rest || rows > 0 || self.mem.iter().filter(|&&m| m).count() > 1 || Instant::now() < g.refill_after {
            return;
        }
        let free = self.free_shown();
        let (backed, total) = self.gm.store_chunks();
        let g = self.grow.as_mut().unwrap();
        g.at_rest = true;
        tracing::info!(event = "turns", action = "seats-at-rest", free_bytes = free, ledger_bytes = self.gm.ledger_bytes(), store_pieces = backed, store_pieces_total = total, steps_total = g.totals[0], gave_total = g.totals[1], took_total = g.totals[2], idle_parked_total = g.totals[3], waits_total = g.totals[4], "no conversation holds memory; the expert store took back what it may");
    }

    /// Tests only (DSX_SEAT_TEST_PARK): is conversation `id`, at position `pos`, to wait now as if memory had run out?
    pub(super) fn test_park(&mut self, id: u64, pos: usize) -> bool {
        let Some(g) = self.grow.as_mut().filter(|g| !g.test_park.is_empty()) else { return false };
        let prompt = self.seqs[&id].key.len();
        let due = match g.test_park[0] {
            TestPark::Read(n) => pos >= n && pos < prompt,
            TestPark::Wrote(n) => pos >= prompt + n,
        };
        if due {
            g.test_park.remove(0);
        }
        due
    }

    /// Give waiting conversation `id` a seat and let it go on. False = not now.
    fn seat_waiting(&mut self, id: u64) -> Result<bool> {
        let w = self.seqs[&id].wait.as_ref().expect("a waiting conversation");
        let image = w.image;
        if w.too_soon() {
            return Ok(false);
        }
        if w.saved.is_none() {
            if image {
                // its seat and the reserve together, before anything is moved for either: room for the reserve alone would
                // take a piece from the store that comes back a second later, again and again
                let key = &self.seqs[&id].key;
                let Some(pl) = plan(key, self.cone, &self.views()) else { return Ok(false) };
                if !self.could_hold(pl.slot, self.start_tokens(key, &pl), &[], true)? || !self.reserve_whole(NO_SLOT)? {
                    return Ok(false);
                }
            }
            return self.seat_reader(id);
        }
        let (since, tokens) = (w.since, w.tokens.max(w.cached.len() + 1).min(self.gm.max_ctx()));
        let t = Instant::now();
        // an empty slot that has memory, else one without, else the one idle longest (its conversation goes to disk)
        let Some(j) = (0..self.mem.len()).filter(|&j| self.lineages[j].busy.is_none()).min_by_key(|&j| {
            let empty = self.lineages[j].cached.is_empty();
            (if empty && self.mem[j] { 0 } else if !self.mem[j] { 1 } else { 2 }, self.lineages[j].last_used_at)
        }) else {
            return Ok(false);
        };
        if image {
            // the seat and the reserve together, before anything is moved for either
            if !self.could_hold(j, tokens, &[], true)? {
                return Ok(false);
            }
            // (its conversation would leave below anyway; now its rows count for the reserve)
            if !self.lineages[j].cached.is_empty() {
                self.empty_seat(j)?;
            }
        }
        if !self.seat_room(j, tokens, &[])? || (image && !self.reserve_whole(j)?) {
            return Ok(false);
        }
        if !self.lineages[j].cached.is_empty() {
            self.park(j);
            self.forget(j);
        }
        self.bind(j);
        let w = self.seqs.get_mut(&id).unwrap().wait.take().unwrap();
        let saved = w.saved.as_ref().unwrap();
        let r = (|| -> Result<Vec<Point>> {
            let img = self.read_waiting(saved, None)?;
            let toks = self.gm.import_state(img.payload(), &self.state_ctx)?;
            drop(img);
            anyhow::ensure!(toks == w.cached && self.gm.pos == w.cached.len(), "the saved state is of other tokens or at another position ({} for {})", self.gm.pos, w.cached.len());
            let mut points = vec![];
            for (k, (pos, _, logits)) in saved.points.iter().enumerate() {
                let Some(mut snap) = self.pool.pop() else { break };
                let r = self.read_waiting(saved, Some(k)).and_then(|b| self.gm.load_rewind(b.payload(), &mut snap)).and_then(|_| {
                    anyhow::ensure!(snap.pos == *pos, "the rewind point is at {}, not at {pos}", snap.pos);
                    Ok(())
                });
                match r {
                    Ok(()) => points.push(Point { pos: *pos, snap, logits: logits.clone() }),
                    Err(e) => {
                        // it goes on without this rewind point
                        self.pool.push(snap);
                        tracing::warn!(event = "turns", error = %e, "a rewind point did not come back from disk");
                    }
                }
            }
            Ok(points)
        })();
        match (self.chats.as_mut(), &saved.pool) {
            (Some(p), Some(w)) => p.abandon(w),
            _ => saved.delete(),
        }
        let points = match r {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(event = "turns", action = "unpark-failed", seq = id, slot = j, error = %e, "waiting conversation's state could not be loaded; reading it again");
                self.gm.reset();
                self.seqs.get_mut(&id).unwrap().wait = Some(Wait { saved: None, ..w });
                self.read_again(id);
                return self.seat_reader(id);
            }
        };
        let now = self.tick();
        let s = self.seqs.get_mut(&id).unwrap();
        s.slot = j;
        s.seated = Instant::now();
        s.phase = match w.then {
            Then::Prefill { at, next_anchor } => Phase::Prefill { at, next_anchor },
            Then::Decode { pending } => Phase::Decode { pending },
            Then::Read => unreachable!("a conversation to read again has no saved state"),
        };
        let l = &mut self.lineages[j];
        // writing: the state is complete and the logits after it are the ones to sample from (or were)
        l.logits = if matches!(w.then, Then::Decode { .. }) { s.logits.clone() } else { None };
        l.cached = w.cached;
        l.points = points;
        l.busy = Some(id);
        l.last_used = now;
        l.last_used_at = Instant::now();
        self.trim_start(tokens);
        tracing::info!(event = "turns", action = "seated-again", seq = id, slot = j, tokens = self.lineages[j].cached.len(), waited_ms = since.elapsed().as_millis() as u64, ms = t.elapsed().as_millis() as u64, "waiting conversation has a seat again and goes on");
        Ok(true)
    }

    /// Seat a waiting conversation that starts from its tokens, the way a new request starts.
    fn seat_reader(&mut self, id: u64) -> Result<bool> {
        if self.lineages.iter().all(|l| l.busy.is_some()) {
            return Ok(false);
        }
        let key = self.seqs[&id].key.clone();
        let since = self.seqs[&id].wait.as_ref().unwrap().since;
        let sd = match self.seat(&key) {
            Ok(Some(sd)) => sd,
            Ok(None) => return Ok(false),
            Err(e) => {
                // what fails a new request fails this one, not the others
                self.seqs.get_mut(&id).unwrap().phase = Phase::Failed;
                self.failed.push((id, format!("{e:#}")));
                return Ok(true);
            }
        };
        let phase = self.first_phase(id, &sd, &key);
        let now = self.occupy(id, &sd);
        let s = self.seqs.get_mut(&id).unwrap();
        s.wait = None;
        (s.slot, s.start, s.phase, s.logits, s.resume, s.served) = (sd.slot, sd.start, phase, sd.logits, sd.resume, now);
        s.seated = Instant::now();
        tracing::info!(event = "turns", action = "seated", seq = id, slot = sd.slot, source = ?sd.source, prompt_len = key.len(), cached_prompt_tokens = sd.start, waited_ms = since.elapsed().as_millis() as u64, "waiting conversation has a seat");
        Ok(true)
    }

    /// Before a conversation starts as `pl` says: its slot has memory for what will be loaded or copied into it and for
    /// one token more. Returns the plan to follow (another one when the planned copy's source had to make room), None
    /// when the request must wait.
    pub(super) fn room_for_start(&mut self, key: &[u32], mut pl: Plan) -> Result<Option<Plan>> {
        for _ in 0..2 {
            let donor = if let Source::Donor { slot, .. } = pl.source { Some(slot) } else { None };
            let keep: Vec<usize> = donor.into_iter().collect();
            // making room may park a conversation that then covers more of this prompt: look again after it
            for _ in 0..3 {
                let tokens = self.start_tokens(key, &pl);
                if self.mem[pl.slot] && pl.slot == self.bound && self.gm.seat_covers(tokens) {
                    return Ok(Some(pl));
                }
                if !self.seat_room(pl.slot, tokens, &keep)? {
                    break;
                }
            }
            // alone, with an idle conversation kept only to be copied from: it makes room too, and the plan starts over
            let Some(d) = donor.filter(|&d| self.lineages[d].busy.is_none() && !self.others_running(pl.slot)) else { return Ok(None) };
            if !self.could_hold(pl.slot, self.start_tokens(key, &pl), &[], false)? {
                return Ok(None);
            }
            self.empty_seat(d)?;
            let Some(p) = plan(key, self.cone, &self.views()) else { return Ok(None) };
            pl = p;
        }
        Ok(None)
    }

    /// Positions a slot must hold when a conversation starts: the furthest of the plan, a conversation waiting on disk
    /// and a saved prefix (`seat` picks among them), and one more.
    fn start_tokens(&self, key: &[u32], pl: &Plan) -> usize {
        let back = self.best_parked(key).filter(|b| b.2 > pl.start);
        let disk = self.find_prefix(key).map(|(p, _)| p).filter(|&p| p > pl.start && back.is_none_or(|b| p > b.2));
        // (a conversation on disk comes back whole, then rewinds)
        let n = disk.or(back.map(|(i, _, _)| self.saved_tokens()[i].len())).unwrap_or(pl.start);
        (n + 1).min(self.gm.max_ctx())
    }

    /// The conversation now set up in the bound slot has `tokens` prompt tokens: memory the slot's previous one had
    /// beyond them goes back to the pool.
    pub(super) fn trim_start(&mut self, tokens: usize) {
        if self.grow.is_none() {
            return;
        }
        match self.gm.trim_seat(tokens) {
            Ok(0) => {}
            Ok(n) => {
                let j = self.bound;
                let _ = self.free_now();
                self.grow.as_mut().unwrap().changed = true;
                tracing::info!(event = "turns", action = "seat-trimmed", slot = j, tokens, freed_bytes = n, "a shorter conversation took this seat: the rest of its memory goes back");
            }
            Err(e) => tracing::warn!(event = "turns", error = %e, "trimming a conversation seat failed; it keeps its memory"),
        }
    }

    /// Can the runner take another request? While there is a slot for it: without memory it waits here, where it gets its
    /// turn, not behind conversations that may run for long.
    pub(super) fn has_seat_room(&self) -> bool {
        self.seqs.len() < self.mem.len()
    }

    /// A conversation ended: the waiting ones look for a seat at the next step.
    pub(super) fn seat_freed(&mut self) {
        if let Some(g) = self.grow.as_mut() {
            g.changed = true;
        }
    }
}

#[cfg(test)]
#[path = "grow_pool_tests.rs"]
mod pool_tests;
