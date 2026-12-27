//! Conversations that outlive the server in the take-turns runner (`--chat-pool-dir`):
//! the GPU side of `chatpool`, which owns the files and decides what is kept. A conversation that loses its seat is
//! written to the pool and stays there until a newer copy of it is; a planned stop, and a minute without any request,
//! write those that still have one; a start takes back what earlier runs left.
//!
//! Without the option `Turns::chats` is None and nothing here acts.

use super::super::chatpool::{Entry, Image, NotLoaded, ReadFail, StateFile};
use super::*;

/// Bytes the live state takes in the pool with `points` of its rewind points, known before anything is copied (a little
/// too much: extents rounded up).
pub(super) fn state_size(gm: &GpuModel, ctx: &str, points: usize) -> u64 {
    let logits = gm.m.cfg.vocab * 4;
    let small = 8192 + ctx.len() + gm.pos * 12;
    (gm.parked_state_bytes() + small + logits + points * (gm.state_geometry().rewind_bytes() + logits + 4096)) as u64
}

impl Turns {
    /// Tokens of the saved conversations, as `best_parked` numbers them.
    pub(super) fn saved_tokens(&self) -> Vec<&[u32]> {
        match &self.chats {
            Some(p) => p.entries().iter().map(|e| e.tokens.as_slice()).collect(),
            None => self.parked.iter().map(|p| p.cached.as_slice()).collect(),
        }
    }

    /// Does saved conversation `i` have its next-token values (it was not cut off while its prompt was being read)?
    pub(super) fn saved_complete(&self, i: usize) -> bool {
        self.chats.as_ref().map_or_else(|| self.parked[i].logits.is_some(), |p| p.entries()[i].complete())
    }

    /// Positions of saved conversation `i`'s rewind points.
    pub(super) fn saved_points(&self, i: usize) -> Vec<usize> {
        match &self.chats {
            Some(p) => p.entries()[i].points.iter().map(|q| q.pos).collect(),
            None => self.parked[i].points.iter().map(|q| q.0).collect(),
        }
    }

    /// The longest prompt start of `key` on disk.
    pub(super) fn find_prefix(&self, key: &[u32]) -> Option<(usize, std::path::PathBuf)> {
        match &self.chats {
            Some(p) if p.stuck() => None,
            Some(p) => p.find_start(key, self.cone),
            None => self.disk.as_ref().and_then(|d| d.find(key, self.cone)),
        }
    }

    pub(super) fn read_prefix(&self, path: &std::path::Path) -> Result<StateFile> {
        Ok(match &self.chats {
            Some(p) => p.read_start(path)?,
            None => StateFile::plain(std::fs::read(path)?),
        })
    }

    pub(super) fn retire_prefix(&mut self, path: &std::path::Path) {
        match (&mut self.chats, &mut self.disk) {
            (Some(p), _) => p.retire_start(path),
            (None, Some(d)) => d.retire(path),
            _ => {}
        }
    }

    /// `note_prefix` with a pool: the live state is a prompt start worth keeping.
    pub(super) fn note_pool_prefix(&mut self, key: &[u32], shared: bool) {
        let pos = self.gm.pos;
        let Some(p) = self.chats.as_mut() else { return };
        if pos > key.len() || self.lineages[self.bound].bad || !p.wants_start(&key[..pos], shared) {
            return;
        }
        let t = Instant::now();
        // (a full pool must not cost a copy off the GPU at every try)
        let room = state_size(&self.gm, &self.state_ctx, 0);
        let r = p.make_room(room, true).and_then(|_| self.gm.export_state(&key[..pos], &self.state_ctx)).and_then(|img| p.save_start(&key[..pos], &img));
        match r {
            Ok(bytes) => tracing::info!(event = "turns", action = "prefix-saved", tokens = pos, bytes, ms = t.elapsed().as_millis() as u64, "shared prompt prefix written to disk"),
            Err(e) => tracing::warn!(event = "turns", action = "prefix-save-failed", error = %e, "shared prompt prefix not written"),
        }
    }

    /// `park` with a pool: slot `j`'s idle conversation is saved (its seat stays as it is), given up when `stop` says so (nothing is left of it then). `partly_read`: also a conversation whose
    /// prompt was cut off while it was being read, as far as it got.
    pub(super) fn save_in_pool(&mut self, j: usize, partly_read: bool, stop: &dyn Fn() -> bool) -> Kept {
        if self.gpu_logits.is_some_and(|(gj, _)| gj == j) && self.materialize_gpu_logits().is_err() {
            return Kept::Failed;
        }
        let l = &self.lineages[j];
        if l.cached.is_empty() || l.busy.is_some() || l.bad || (l.logits.is_none() && !partly_read) {
            return Kept::Nothing;
        }
        let logits = l.logits.clone();
        if logits.iter().flatten().any(|v| !v.is_finite()) {
            self.bad_numbers(j);
            return Kept::Nothing;
        }
        let cached = l.cached.clone();
        if self.chats.as_mut().is_some_and(|p| p.has(&cached, logits.is_some())) {
            return Kept::Saved;
        }
        let t = Instant::now();
        self.bind(j);
        let r = (|| -> Result<Option<u64>> {
            let points = self.lineages[j].points.iter().filter(|q| q.logits.is_some()).count();
            self.chats.as_mut().expect("a chat pool").make_room(state_size(&self.gm, &self.state_ctx, points), false)?;
            let Some(state) = self.gm.export_state_until(&cached, &self.state_ctx, stop)? else { return Ok(None) };
            // its checkpoints (anchors serve no later prompt once the conversation is on disk)
            let mut points = vec![];
            for q in &self.lineages[j].points {
                if stop() {
                    return Ok(None);
                }
                if let Some(lg) = q.logits.as_ref().filter(|lg| lg.iter().all(|v| v.is_finite())) {
                    points.push((q.pos, self.gm.export_rewind(&q.snap)?, lg.as_slice()));
                }
            }
            let mut images = vec![Image { pos: cached.len(), payload: &state, logits: logits.as_deref() }];
            images.extend(points.iter().map(|(pos, b, lg)| Image { pos: *pos, payload: b, logits: Some(lg) }));
            let pool = self.chats.as_mut().expect("a chat pool");
            let Some(w) = pool.write(&images, stop)? else { return Ok(None) };
            let bytes = w.bytes;
            pool.publish(w, cached.clone())?;
            Ok(Some(bytes))
        })();
        match r {
            Ok(None) => Kept::Stopped,
            Ok(Some(bytes)) => {
                let saved = self.chats.as_ref().map_or(0, |p| p.entries().len());
                tracing::info!(event = "turns", action = "parked", slot = j, tokens = cached.len(), partly_read = logits.is_none(), bytes, waiting = saved, ms = t.elapsed().as_millis() as u64, "conversation saved in the chat pool");
                Kept::Saved
            }
            Err(e) => {
                tracing::warn!(event = "turns", action = "park-failed", slot = j, tokens = cached.len(), ms = t.elapsed().as_millis() as u64, error = %e, "conversation could not be saved in the chat pool");
                Kept::Failed
            }
        }
    }

    /// The server stops: every conversation that has a seat and changed since it was last saved goes to the pool, the
    /// one used last first, until `until`. Nothing runs any more.
    pub(super) fn save_for_stop(&mut self, until: Instant) {
        if self.chats.is_none() {
            return;
        }
        let t = Instant::now();
        let late = || Instant::now() >= until;
        let mut seats: Vec<usize> = (0..self.mem.len()).filter(|&j| self.mem[j] && !self.lineages[j].cached.is_empty()).collect();
        seats.sort_by_key(|&j| std::cmp::Reverse(self.lineages[j].last_used));
        let (mut saved, mut failed, mut no_time) = (0, 0, 0);
        for j in seats {
            match if late() { Kept::Stopped } else { self.save_in_pool(j, true, &late) } {
                Kept::Saved => saved += 1,
                Kept::Failed => failed += 1,
                Kept::Stopped => no_time += 1,
                Kept::Nothing => {}
            }
        }
        // what they replace goes once they are on the disk; if the time is up before, both stay
        let flushed = self.chats.as_ref().is_none_or(|p| p.settle(Some(until)));
        let ms = t.elapsed().as_millis() as u64;
        if failed + no_time > 0 {
            tracing::warn!(event = "turns", action = "stop-saved", saved, failed, no_time, flushed, ms, "the server stops; not every conversation could be saved, the others will be read again");
        } else {
            tracing::info!(event = "turns", action = "stop-saved", saved, flushed, ms, "the server stops; its conversations are saved");
        }
    }

    /// Nothing runs: once the server had no request for `--idle-save-s`, the next conversation that has a seat and
    /// changed since it was last saved goes to the pool (it keeps its seat). A request that arrives breaks it off. True
    /// when another may follow.
    pub(super) fn save_when_quiet(&mut self) -> bool {
        // (one after the other: a request that arrives must not wait for the flush of the one before)
        if self.chats.as_ref().is_none_or(|p| p.flushing()) {
            return false;
        }
        let seats = (0..self.mem.len()).filter(|&j| self.mem[j] && !self.lineages[j].cached.is_empty()).map(|j| (j, self.lineages[j].last_used));
        let Some(seat) = self.idle_saves.next(seats, Instant::now()) else { return false };
        let calls = self.calls.clone();
        if calls.any() {
            return false;
        }
        let t = Instant::now();
        tracing::info!(event = "turns", action = "idle-save", slot = seat.0, tokens = self.lineages[seat.0].cached.len(), "no request for a while: this conversation is saved if it changed");
        let r = self.save_in_pool(seat.0, true, &|| calls.any());
        self.idle_saves.note(seat, r);
        if r == Kept::Stopped {
            tracing::info!(event = "turns", action = "idle-save-broken-off", slot = seat.0, ms = t.elapsed().as_millis() as u64, "a request arrived or the server stops: the conversation is saved at the next quiet time or with the others now");
        }
        r != Kept::Stopped
    }

    /// Idle slot `j` is about to give its memory back: save its conversation. False = the save failed and is tried
    /// again later, the seat stays until then (a limited number of times), or the server stops, which saves it then.
    /// Without a pool the seat goes as before.
    pub(super) fn park_for_release(&mut self, j: usize) -> bool {
        if self.chats.is_none() {
            self.park(j);
            return true;
        }
        if !self.lineages[j].tries.due(Instant::now()) {
            return false;
        }
        let calls = self.calls.clone();
        let r = self.save_in_pool(j, false, &|| calls.stop());
        let free = self.lineages[j].tries.note(r, Instant::now());
        if r == Kept::Failed {
            let tokens = self.lineages[j].cached.len();
            if free {
                tracing::warn!(event = "turns", action = "save-given-up", slot = j, tokens, "idle conversation could not be saved; its seat is freed and it will be read again");
            } else {
                tracing::warn!(event = "turns", action = "save-retry", slot = j, tokens, retry_s = super::super::chatpool::SaveTries::PAUSE.as_secs(), "idle conversation keeps its seat until it is saved");
            }
        }
        free
    }

    /// Saved conversation `e` (off the pool's list) comes back into slot `j` for prompt `key`: its whole state, or
    /// rewound to `point`; the first `n` tokens serve the prompt. Returns the plan to go on with.
    pub(super) fn load_from_pool(&mut self, j: usize, mut e: Entry, key: &[u32], mut point: Option<usize>, mut n: usize, t: Instant) -> Plan {
        let cold = Plan { slot: j, source: Source::Cold, start: 0 };
        self.bind(j);
        self.drop_points(j, 0);
        let pool = self.chats.as_mut().expect("a chat pool");
        let vocab = self.gm.m.cfg.vocab;
        // Check the live state before import. Optional older points load separately into reserved buffers.
        let state = pool.read(&e, None).and_then(|state| match GpuModel::state_tokens(state.payload(), &self.state_ctx) {
            _ if state.logits.as_ref().is_some_and(|v| v.len() != vocab || v.iter().any(|x| !x.is_finite())) => Err(ReadFail::Bad("invalid state logits".into())),
            Ok(toks) if toks == e.tokens => Ok(state),
            Ok(_) => Err(ReadFail::Bad("the state holds other tokens than its index".into())),
            Err(x) => Err(ReadFail::Bad(format!("{x:#}"))),
        });
        let mut state = match state {
            Ok(s) => s,
            Err(x) => {
                tracing::warn!(event = "turns", action = "unpark-failed", slot = j, error = %x, "saved conversation is not usable; reading it again");
                match x {
                    ReadFail::Io(i) if i.kind() != std::io::ErrorKind::NotFound => pool.not_loaded(e, NotLoaded::Unreadable),
                    _ => pool.discard(e),
                }
                self.forget(j);
                return cold;
            }
        };
        // a rewind point that does not come back goes, and the next best of the conversation serves
        let mut rewind = None;
        while let Some(k) = point {
            match pool.read_checkpoint(&e, k, vocab) {
                Ok(f) => {
                    rewind = Some(f);
                    break;
                }
                Err(x) => {
                    tracing::warn!(event = "turns", action = "point-dropped", slot = j, tokens = e.points[k].pos, error = %x, "a rewind point of a saved conversation is not usable; the conversation stays without it");
                    pool.drop_point(&mut e, k);
                    let Some(next) = parked_cover(key, self.cone, &e.tokens, e.complete(), e.points.iter().map(|q| q.pos)) else {
                        pool.not_loaded(e, NotLoaded::NoFault);
                        self.forget(j);
                        return cold;
                    };
                    (point, n) = next;
                }
            }
        }
        // the positions must be the index's: a state that continues somewhere else answers wrongly without any error
        let at = |gm: &GpuModel, want: usize| if gm.pos == want { None } else { Some(format!("the state is at {}, its index says {want}", gm.pos)) };
        let r = (|| -> Result<Option<String>> {
            self.gm.import_state(state.payload(), &self.state_ctx)?;
            if let (None, Some(f)) = (at(&self.gm, e.tokens.len()), &rewind) {
                self.gm.import_rewind(f.payload())?;
                return Ok(at(&self.gm, n));
            }
            Ok(at(&self.gm, e.tokens.len()))
        })();
        let pool = self.chats.as_mut().unwrap();
        match r {
            Ok(None) => {}
            Ok(Some(x)) => {
                tracing::error!(event = "turns", action = "unpark-failed", slot = j, error = %x, "saved conversation contradicts its index; it is removed and read again");
                pool.discard(e);
                self.forget(j);
                return cold;
            }
            Err(x) => {
                let why = if crate::gpu::no_memory(&x) { NotLoaded::NoFault } else { NotLoaded::Refused };
                tracing::warn!(event = "turns", action = "unpark-failed", slot = j, error = format!("{x:#}"), no_memory = why == NotLoaded::NoFault, "saved conversation could not be loaded; reading it again");
                pool.not_loaded(e, why);
                self.forget(j);
                return cold;
            }
        }
        let logits = rewind.as_ref().map_or_else(|| state.logits.take(), |f| f.logits.clone());
        drop(state);
        let points = pool.restore_checkpoints(&mut e, n, rewind, vocab, &mut self.pool, |bytes, snap| {
            self.gm.load_rewind(bytes, snap)?;
            Ok(snap.pos)
        });
        let l = &mut self.lineages[j];
        l.points = points.into_iter().map(|(pos, snap, lg)| Point { pos, snap, logits: Some(lg) }).collect();
        l.cached.clear();
        l.cached.extend_from_slice(&e.tokens[..n]);
        l.logits = logits;
        let unused_s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()).saturating_sub(e.used);
        pool.loaded(e);
        tracing::info!(event = "turns", action = "unparked", slot = j, tokens = n, from_point = point.is_some(), waited_s = unused_s, ms = t.elapsed().as_millis() as u64, "conversation back from the chat pool");
        Plan { slot: j, source: Source::Live, start: n }
    }

    /// The engine produced invalid numbers in slot `j`'s conversation: it is not saved any more, and no saved state of
    /// this build may come back.
    pub(super) fn bad_numbers(&mut self, j: usize) {
        self.lineages[j].bad = true;
        let Some(p) = self.chats.as_mut() else { return };
        let (chats, starts) = p.wipe();
        // what waits for a seat was written before this: it neither goes on from that nor stays in the pool
        let waiting = self.distrust_waiting();
        // the conversations in the other seats lost their copies
        self.idle_saves.forget();
        if chats + starts + waiting > 0 {
            tracing::error!(event = "turns", action = "chat-pool-wiped", slot = j, chats, prompt_starts = starts, read_again = waiting, "the engine produced invalid numbers: its saved conversations are removed, none of them may come back");
        }
    }

    /// After a decoded token of slot `j`: did the model report invalid numbers (`GpuModel::step` looks at every one)?
    pub(super) fn check_numbers(&mut self, j: usize) {
        if self.test_bad && self.waits_on_disk(j) {
            self.test_bad = false;
            tracing::warn!(event = "turns", action = "test-bad", slot = j, "DSX_POOL_TEST_BAD: as if this token had come with invalid numbers");
            return self.bad_numbers(j);
        }
        if self.gm.nonfinite != self.nonfinite {
            self.nonfinite = self.gm.nonfinite;
            self.bad_numbers(j);
        }
    }
}
