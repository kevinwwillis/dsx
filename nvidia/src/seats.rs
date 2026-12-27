//! Growing conversation seats (`--parallel N --turn-grow`): the arithmetic and the decisions,
//! without CUDA, so they are testable without a GPU. `gpu::SeatBuf` maps the memory, `gpumodel` writes the rows and
//! `server::turns` carries the decisions out.
//!
//! A seat's context-sized caches (the compressed K/V cache and the index-key cache of every K/V source layer) are filled
//! strictly from the front and addressed by row number from the buffer's start, and no kernel is told how long a buffer
//! is. So a seat keeps each cache's address range reserved for the whole context and puts GPU memory behind its first
//! rows only, a step of tokens at a time. Free memory of the main GPU is the pool for all seats; the main GPU's expert
//! store is cut into pieces and gives one up when the pool runs low.

use std::time::{Duration, Instant};

/// The options of growing seats (`--turn-*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrowCfg {
    /// a seat's caches grow by this many tokens at a time
    pub step_tokens: usize,
    /// size of one piece of the main GPU's expert store, bytes
    pub piece: usize,
    /// main-GPU memory seats leave free (image encoding and other short-lived buffers use it), bytes
    pub reserve: usize,
    /// share of the store's pieces the experts keep while a conversation could wait instead
    pub floor: f64,
    /// a conversation that waits longer than this for a seat fails
    pub wait_limit: Duration,
}

/// One context-sized cache: a row per `ratio` tokens, `row_bytes` each, `full` bytes for the whole context; it grows by
/// `step` tokens at a time, in multiples of `gran` bytes (the driver's mapping granularity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheGeo {
    pub ratio: usize,
    pub row_bytes: usize,
    pub full: usize,
    pub step: usize,
    pub gran: usize,
}

impl CacheGeo {
    /// Bytes of the rows that `tokens` positions write (a group only partly filled counts as a row).
    pub fn bytes_for(&self, tokens: usize) -> usize {
        (tokens.div_ceil(self.ratio.max(1)) * self.row_bytes).min(self.full)
    }

    /// Bytes to back for `tokens` positions: whole growth steps, rounded up to the mapping granularity.
    pub fn target(&self, tokens: usize) -> usize {
        self.bytes_for(tokens.next_multiple_of(self.step.max(1))).next_multiple_of(self.gran.max(1))
    }

    /// The mappings that take this cache from `mapped` bytes to its target for `tokens`: one (offset, bytes) per growth
    /// step, so a seat can later give back any whole step. A step that adds less than the granularity adds nothing until
    /// the step that needs it.
    pub fn segments(&self, mapped: usize, tokens: usize) -> Vec<(usize, usize)> {
        let step = self.step.max(1);
        let mut at = mapped;
        let mut v = vec![];
        for k in 1..=tokens.div_ceil(step) {
            let to = self.target(k * step);
            if to > at {
                v.push((at, to - at));
                at = to;
            }
        }
        v
    }
}

/// Bytes a seat must still map to hold `tokens` positions (`caches`: geometry and bytes mapped now).
pub fn seat_need(caches: &[(CacheGeo, usize)], tokens: usize) -> usize {
    caches.iter().map(|(g, mapped)| g.target(tokens).saturating_sub(*mapped)).sum()
}

/// Do the mapped rows cover `tokens` positions in every cache?
pub fn covers(caches: &[(CacheGeo, usize)], tokens: usize) -> bool {
    caches.iter().all(|(g, mapped)| g.bytes_for(tokens) <= *mapped)
}

/// The check at every site that writes or reads a conversation's cache rows: rows up to `upto` against `limit` (rows
/// backed by memory for a write, rows written for a read). None = fine.
pub fn row_fault(what: &str, layer: usize, upto: usize, limit: usize) -> Option<String> {
    (upto > limit).then(|| format!("{what}, layer {layer}: rows up to {upto} but only {limit} are there"))
}

/// What a failed row check does. It means the bookkeeping is wrong, never that memory ran out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// debug builds: stop with the message
    Panic,
    /// log it and refuse the pass before the kernel runs (a write past the mapped rows would fault the GPU)
    Refuse,
    /// a read past the rows written in a cache that is whole: zeros or stale rows, as before this check existed
    Log,
}

pub fn fault(write: bool, growing: bool, debug: bool) -> Fault {
    if debug {
        Fault::Panic
    } else if write || growing {
        Fault::Refuse
    } else {
        Fault::Log
    }
}

/// Main-GPU memory as the runner sees it when a seat needs more.
#[derive(Debug, Clone, Copy)]
pub struct PoolView<'a> {
    /// free GPU memory now, bytes
    pub free: usize,
    /// bytes the seat needs
    pub need: usize,
    pub reserve: usize,
    /// expert store: piece size, pieces backed now, pieces the experts keep
    pub piece: usize,
    pub backed: usize,
    pub floor: usize,
    /// seats whose conversation is not running, longest idle first: (slot, bytes it holds)
    pub idle: &'a [(usize, usize)],
    /// the floor and the reserve are not this conversation's to take (`may_take_all`): others run, or it is their turn
    pub must_share: bool,
    /// the reserve must be whole afterwards (an image is encoded in it); else the only conversation may use most of it
    pub whole: bool,
    /// fixed part of the seat that stays when every idle one is emptied, where the asking conversation, which has none
    /// yet, can sit instead at its next try; 0 when it has a seat or others run
    pub reuse: usize,
}

/// What to do next for a seat that needs memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Move {
    /// enough is free above the reserve
    Fits,
    /// (a) the expert store gives up one piece, staying at or above its floor
    GivePiece,
    /// (b) park this idle conversation and take its seat's memory
    ParkIdle(usize),
    /// (c) park the conversation that needs the memory; its request waits for a seat
    Wait,
    /// nobody else runs and nothing idle is left: the store goes below its floor rather than stop the only conversation
    GiveBelowFloor,
    /// ... and then the reserve
    UseReserve,
    /// another program holds the GPU's memory: wait
    Exhausted,
}

impl Move {
    /// Asked before anything was moved: will there be room once the moves are made?
    pub fn has_room(self) -> bool {
        !matches!(self, Move::Wait | Move::Exhausted)
    }
}

/// `idle` (longest idle first: slot, bytes it would free alone) when no other slot holds memory: the last one emptied keeps
/// its `fixed` part, which the model needs.
pub fn last_keeps_fixed(idle: &mut Vec<(usize, usize)>, fixed: usize) {
    if idle.len() > 1 {
        let last = idle.last_mut().unwrap();
        last.1 = last.1.saturating_sub(fixed);
    }
}

/// Memory the reserve still keeps when the only running conversation has to use it.
const LAST_RESERVE: usize = 64 << 20;

/// The order when a seat needs memory: what is free, then a store piece above the floor, then the conversation idle
/// longest, then the asking conversation itself waits. A conversation that need not share (`may_take_all`) never waits for
/// others: the store's floor and then the reserve give way. When all that it may take together would still not be enough, the
/// conversation waits at once and pieces and idle seats are left alone, whether it must share (a seat of hundreds of MB asked
/// for by a returning conversation; one growth step is smaller than a piece or a seat, so growth always goes through (a) and
/// (b) first) or not (another program holds the memory: it is tried every second, and would empty the store each time). So
/// the first answer says whether there is room at all (`Move::has_room`).
pub fn next_move(v: &PoolView) -> Move {
    if v.free >= v.need + v.reserve {
        return Move::Fits;
    }
    let lend = v.backed.saturating_sub(v.floor) * v.piece;
    let idle: usize = v.idle.iter().map(|i| i.1).sum();
    if v.must_share && v.free + lend + idle < v.need + v.reserve {
        return Move::Wait;
    }
    let least = if v.whole { v.reserve } else { LAST_RESERVE.min(v.reserve) };
    if !v.must_share && v.free + v.backed * v.piece + idle + v.reuse < v.need + least {
        return Move::Exhausted;
    }
    if v.backed > v.floor {
        return Move::GivePiece;
    }
    if let Some(&(j, _)) = v.idle.first() {
        return Move::ParkIdle(j);
    }
    if v.must_share {
        return Move::Wait;
    }
    if v.backed > 0 {
        return Move::GiveBelowFloor;
    }
    if v.free >= v.need + least {
        return Move::UseReserve;
    }
    Move::Exhausted
}

/// Least time a conversation that runs alone keeps the right to everything while others wait for a seat. Two that fit only
/// alone then change places at most this often (a change writes and reads up to 0.9 GB).
pub const MIN_TURN: Duration = Duration::from_secs(120);
/// How long smaller or newer conversations may sit down ahead of one that does not fit.
pub const PASS_FOR: Duration = Duration::from_secs(60);

/// May a conversation use what lies under the store's floor and in the reserve? Only while nobody runs beside it, and with
/// others waiting (those that count, see `counts`) only during its first `MIN_TURN`: after that it waits its turn when it needs more. One that just sits
/// down (`seated_for` zero) may, so whatever fits only alone gets its turn and at least one growth step.
pub fn may_take_all(others_running: bool, others_waiting: bool, seated_for: Duration) -> bool {
    !others_running && (!others_waiting || seated_for < MIN_TURN)
}

/// Does the only running conversation give its seat up, though it needs nothing now? When it holds more than its share
/// (the store is under its floor), has had its `MIN_TURN` and another did not fit beside it for `PASS_FOR`. Waiting for
/// it to need more would not do: one piece lasts it for ten growth steps, an hour of writing.
pub fn must_yield(running: usize, backed: usize, floor: usize, seated_for: Duration, longest_wait: Duration) -> bool {
    running == 1 && backed < floor && seated_for >= MIN_TURN && !may_pass(longest_wait)
}

/// A conversation that found no room although nobody ran beside it (another program holds the memory, or its image never
/// gets the whole reserve) is no reason for the others to make way for this long: that would not help it, and each time
/// the running one would write its state out and read it back.
pub const ALONE_RETRY: Duration = Duration::from_secs(600);

/// Is a waiting conversation a reason for the others to make way? `tried_alone`: how long ago it last found no room with
/// nobody running.
pub fn counts(tried_alone: Option<Duration>) -> bool {
    tried_alone.is_none_or(|t| t >= ALONE_RETRY)
}

/// How long a conversation has waited, for `may_pass`, `may_start`, `must_yield` and `seat_round`: nothing while it does
/// not count, so others pass it and nobody yields to it.
pub fn counted_wait(waited: Duration, tried_alone: Option<Duration>) -> Duration {
    if counts(tried_alone) { waited } else { Duration::ZERO }
}

/// May others sit down ahead of a conversation that has waited this long?
pub fn may_pass(waited: Duration) -> bool {
    waited < PASS_FOR
}

/// May a new request look for a seat at once? `longest_wait`: of the conversations waiting already. Else it waits behind
/// them.
pub fn may_start(running: usize, longest_wait: Option<Duration>) -> bool {
    longest_wait.is_none_or(|w| running > 0 && may_pass(w))
}

/// One round over the waiting conversations, longest wait first: `seat(k)` tries the k-th. One that does not fit is passed
/// until it has waited `PASS_FOR`; then nobody sits down before it, so what runs ends or waits behind it and it gets its
/// turn. With nobody running it was offered everything already, and the next is tried.
pub fn seat_round<E>(waited: &[Duration], mut running: usize, mut seat: impl FnMut(usize) -> Result<bool, E>) -> Result<(), E> {
    for (k, w) in waited.iter().enumerate() {
        if seat(k)? {
            running += 1;
        } else if running > 0 && !may_pass(*w) {
            break;
        }
    }
    Ok(())
}

/// Errors (not a lack of memory) at every try to seat a waiting conversation: the first, the last and its text. Only those
/// tries count, so an error elsewhere never fails a conversation that just lacks memory.
#[derive(Debug, Default)]
pub struct SeatErrors(Option<(Instant, Instant, String)>);

impl SeatErrors {
    /// When errors kept a conversation from a seat for this long, it fails with the last one: waiting on would never end.
    pub const GIVE_UP: Duration = Duration::from_secs(300);

    /// The outcome of one try: the error, or None when it found a seat or just no memory.
    pub fn tried(&mut self, now: Instant, error: Option<String>) {
        self.0 = error.map(|e| (self.0.as_ref().map_or(now, |f| f.0), now, e));
    }

    fn over(&self, now: Instant) -> Option<&str> {
        let (first, last, why) = self.0.as_ref()?;
        (now.saturating_duration_since(*first) >= Self::GIVE_UP && now.saturating_duration_since(*last) < Duration::from_secs(5)).then_some(why)
    }

    /// Which of the waiting conversations fails now, longest wait first, and why. The others start their time again: with
    /// the failed one's memory back they may fit, and one error must not fail all of them within a second.
    pub fn give_up(now: Instant, waiting: &mut [&mut SeatErrors]) -> Option<(usize, String)> {
        let r = waiting.iter().enumerate().find_map(|(k, e)| Some((k, e.over(now)?.to_string())))?;
        waiting.iter_mut().for_each(|e| e.0 = None);
        Some(r)
    }
}

/// Does a conversation that has waited this long fail? (`waited`: since it began to wait this time, not since its
/// request came, so one that wrote for hours has the whole limit too.) None, or the error for its client.
pub fn waited_out(waited: Duration, limit: Duration, kept: bool) -> Option<String> {
    let (s, kept) = (limit.as_secs(), if kept { "; the conversation is kept and goes on from where it was" } else { "" });
    let limit_text = if s % 60 == 0 { format!("{} minutes", s / 60) } else { format!("{s} seconds") };
    (waited >= limit).then(|| format!("no GPU memory came free for this conversation within {limit_text}. Try again later{kept}"))
}

/// Is a line due about a conversation that still waits: after a minute, then once a minute.
pub fn wait_line_due(waited: Duration, since_last: Option<Duration>) -> bool {
    let minute = Duration::from_secs(60);
    waited >= minute && since_last.is_none_or(|s| s >= minute)
}

/// May the expert store take a piece back? Only with a growth step (`margin`) to spare beyond the reserve afterwards, so
/// the next step of a running conversation does not take it away again at once, and never while a conversation waits that
/// counts (`waiting`, see `counts`; one that does not fit even alone gets nothing from a smaller store).
pub fn can_take_back(free: usize, reserve: usize, margin: usize, piece: usize, backed: usize, total: usize, waiting: bool) -> bool {
    !waiting && backed < total && free >= reserve + piece + margin
}

/// Pieces the experts keep: `share` of `total`, fewer when one conversation at the full context (`full_seat` bytes) would
/// not fit otherwise (`spare`: free memory above the reserve at load). An error when it would not fit even with every
/// piece given up.
pub fn floor_pieces(total: usize, share: f64, spare: usize, piece: usize, full_seat: usize) -> Result<usize, String> {
    let for_one = full_seat.saturating_sub(spare).div_ceil(piece.max(1));
    if for_one > total {
        return Err(format!(
            "--turn-grow: one conversation at the full context needs {:.2} GB of the main GPU, but only {:.2} GB is free above the reserve and the expert store has {total} pieces of {:.2} GB to give (lower --ctx or --turn-reserve-mib, or give the main GPU more experts with --main-gb)",
            full_seat as f64 / 1e9,
            spare as f64 / 1e9,
            piece as f64 / 1e9
        ));
    }
    Ok(((total as f64 * share.clamp(0.0, 1.0)).ceil() as usize).min(total - for_one))
}

/// The expert budget of a store cut into pieces: no expert straddles two, so each piece may leave up to one largest
/// expert unused. (pieces, bytes of experts that surely fit, bytes set aside for that padding)
pub fn store_budget(bytes: usize, piece: usize, biggest: usize) -> (usize, usize, usize) {
    let n = bytes / piece.max(1);
    let fit = n * piece.saturating_sub(biggest);
    (n, fit, n * piece - fit)
}

/// Refuses option combinations growing seats do not support. Without `--turn-grow` everything passes.
#[derive(Debug, Clone, Copy)]
pub struct GrowOptions {
    pub grow: bool,
    pub parallel: usize,
    pub turn_static: bool,
    pub cache_sessions: usize,
    pub step_tokens: usize,
    pub piece_mib: usize,
    pub reserve_mib: usize,
    pub floor: f64,
    /// --turn-park-gb
    pub park_gb: f64,
    pub wait_limit_s: u64,
}

impl GrowOptions {
    pub fn check(&self) -> Result<Option<GrowCfg>, String> {
        if !self.grow {
            return Ok(None);
        }
        if self.turn_static {
            return Err("--turn-grow and --turn-static exclude each other: --turn-static reserves every seat's full memory at load, --turn-grow maps it as conversations grow".into());
        }
        if self.cache_sessions > 1 {
            return Err(format!("--turn-grow does not work with --cache-sessions {}: the session cache keeps one full-size conversation state on the GPU; use --parallel N --turn-grow without it", self.cache_sessions));
        }
        if self.parallel < 2 {
            return Err(format!("--turn-grow needs --parallel 2 or more (it is {}): only the take-turns server has seats that grow", self.parallel));
        }
        if !(self.park_gb > 0.0) {
            return Err(format!("--turn-grow needs --turn-park-gb above 0 (it is {}): a conversation that finds no memory to grow waits on disk", self.park_gb));
        }
        if !(1024..=65536).contains(&self.step_tokens) {
            return Err(format!("--turn-grow-tokens {}: must be between 1024 and 65536", self.step_tokens));
        }
        if !(32..=8192).contains(&self.piece_mib) {
            return Err(format!("--turn-piece-mib {}: must be between 32 and 8192", self.piece_mib));
        }
        if !(256..=16384).contains(&self.reserve_mib) {
            return Err(format!("--turn-reserve-mib {}: must be between 256 and 16384", self.reserve_mib));
        }
        if !(self.floor.is_finite() && (0.0..=1.0).contains(&self.floor)) {
            return Err(format!("--turn-store-floor {}: must be between 0 and 1", self.floor));
        }
        if !(10..=86400).contains(&self.wait_limit_s) {
            return Err(format!("--turn-wait-limit-s {}: must be between 10 and 86400", self.wait_limit_s));
        }
        Ok(Some(GrowCfg { step_tokens: self.step_tokens, piece: (self.piece_mib << 20).next_multiple_of(2 << 20), reserve: self.reserve_mib << 20, floor: self.floor, wait_limit: Duration::from_secs(self.wait_limit_s) }))
    }
}

/// Lets a log line through at most once per `every`, counting what it held back.
#[derive(Debug, Default)]
pub struct RateLog {
    last: Option<Instant>,
    held: u64,
}

impl RateLog {
    /// Some(events held back since the last line) when this one may be logged.
    pub fn allow(&mut self, now: Instant, every: Duration) -> Option<u64> {
        if self.last.is_some_and(|t| now.saturating_duration_since(t) < every) {
            self.held += 1;
            return None;
        }
        self.last = Some(now);
        Some(std::mem::take(&mut self.held))
    }
}

/// Default poll interval for the dynamic desktop-VRAM buffer maintainer (`DSX_VRAM_GUARD_MS`).
pub const VRAM_GUARD_DEFAULT_POLL: Duration = Duration::from_millis(500);
/// Default sustained headroom cooldown before reclaiming a piece (`DSX_VRAM_GUARD_RECLAIM_S`).
pub const VRAM_GUARD_DEFAULT_RECLAIM: Duration = Duration::from_secs(5);
/// Minimum extra headroom above `reserve + piece` required before reclaiming a piece (256 MiB).
/// For a 256 MiB piece this requires `reserve + 512 MiB` free continuously for the cooldown.
pub const VRAM_GUARD_DEADBAND_BYTES: usize = 256 << 20;

/// Opt-out boolean env var parser: default enabled; `"0"`, `"false"`, `"off"` (trimmed, ASCII case-insensitive) disable.
pub fn parse_opt_out_env(raw: Option<&str>) -> bool {
    let Some(v) = raw else { return true };
    let v = v.trim();
    if v.is_empty() {
        return true;
    }
    !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "off")
}

/// Settings for the dynamic desktop-VRAM buffer maintainer (active under `--turn-grow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramGuardCfg {
    pub enabled: bool,
    pub poll_interval: Duration,
    pub reclaim_cooldown: Duration,
    pub reclaim_deadband: usize,
}

impl Default for VramGuardCfg {
    fn default() -> Self {
        Self {
            enabled: true,
            poll_interval: VRAM_GUARD_DEFAULT_POLL,
            reclaim_cooldown: VRAM_GUARD_DEFAULT_RECLAIM,
            reclaim_deadband: VRAM_GUARD_DEADBAND_BYTES,
        }
    }
}

impl VramGuardCfg {
    /// Parse `DSX_VRAM_GUARD`, `DSX_VRAM_GUARD_MS`, and `DSX_VRAM_GUARD_RECLAIM_S`.
    pub fn from_raw(enabled: Option<&str>, poll_ms: Option<&str>, reclaim_s: Option<&str>) -> Self {
        let enabled = parse_opt_out_env(enabled);
        let poll_interval = poll_ms
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(Duration::from_millis)
            .unwrap_or(VRAM_GUARD_DEFAULT_POLL);
        let reclaim_cooldown = reclaim_s
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(Duration::from_secs)
            .unwrap_or(VRAM_GUARD_DEFAULT_RECLAIM);
        Self { enabled, poll_interval, reclaim_cooldown, reclaim_deadband: VRAM_GUARD_DEADBAND_BYTES }
    }

    pub fn from_env() -> Self {
        Self::from_raw(
            std::env::var("DSX_VRAM_GUARD").ok().as_deref(),
            std::env::var("DSX_VRAM_GUARD_MS").ok().as_deref(),
            std::env::var("DSX_VRAM_GUARD_RECLAIM_S").ok().as_deref(),
        )
    }
}

/// Action returned by `VramGuard::evaluate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardAction {
    None,
    /// `free < reserve` and `backed > floor`: give piece(s) back to CUDA until `free >= reserve` or `backed <= floor`.
    Give,
    /// `free < reserve` and `backed <= floor`: clamped at `floor_pieces`.
    /// `entered_floor` is true only on the transition into the clamped state (prevents log spam).
    AtFloor { entered_floor: bool },
    /// Sustained headroom `>= reserve + piece + max(margin, deadband)` persisted for `reclaim_cooldown`: reclaim one piece.
    Take,
}

/// State machine maintaining `--turn-reserve-mib` when external desktop processes (browsers, compositors, capture apps)
/// allocate or free VRAM while `dsx` is running or idle.
///
/// `floor_pieces` policy: under external VRAM pressure, the guard never gives expert-store pieces below `floor_pieces`
/// and emits at most one warning on entering the clamped state until VRAM recovers above `reserve`. (A single running
/// conversation that needs seat memory still uses `next_move`'s separate `Move::GiveBelowFloor` path.)
#[derive(Debug)]
pub struct VramGuard {
    cfg: VramGuardCfg,
    last_check: Option<Instant>,
    headroom_since: Option<Instant>,
    at_floor: bool,
}

impl VramGuard {
    pub fn new(cfg: VramGuardCfg) -> Self {
        Self { cfg, last_check: None, headroom_since: None, at_floor: false }
    }

    pub fn from_env() -> Self {
        Self::new(VramGuardCfg::from_env())
    }

    pub fn cfg(&self) -> VramGuardCfg {
        self.cfg
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    /// True when enabled and at least `poll_interval` has elapsed since the last check.
    pub fn should_poll(&self, now: Instant) -> bool {
        self.cfg.enabled && self.last_check.is_none_or(|t| now.saturating_duration_since(t) >= self.cfg.poll_interval)
    }

    /// Record that a shrink loop hit `floor_pieces` while `free` remained below `reserve`.
    /// Returns `true` only on the first transition into the clamped state.
    pub fn mark_at_floor(&mut self) -> bool {
        let entered = !self.at_floor;
        self.at_floor = true;
        entered
    }

    /// Evaluate current VRAM headroom and decide whether to shrink, clamp at floor, reclaim one piece, or wait.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        now: Instant,
        free: usize,
        reserve: usize,
        margin: usize,
        piece: usize,
        backed: usize,
        total: usize,
        floor: usize,
        waiting: bool,
        refill_paused: bool,
    ) -> GuardAction {
        if !self.cfg.enabled {
            return GuardAction::None;
        }
        self.last_check = Some(now);
        if free < reserve {
            self.headroom_since = None;
            if backed > floor {
                self.at_floor = false;
                return GuardAction::Give;
            }
            return GuardAction::AtFloor { entered_floor: self.mark_at_floor() };
        }
        self.at_floor = false;
        if backed >= total || waiting || refill_paused {
            self.headroom_since = None;
            return GuardAction::None;
        }
        let deadband = margin.max(self.cfg.reclaim_deadband);
        if !can_take_back(free, reserve, deadband, piece, backed, total, waiting) {
            self.headroom_since = None;
            return GuardAction::None;
        }
        let since = *self.headroom_since.get_or_insert(now);
        if now.saturating_duration_since(since) >= self.cfg.reclaim_cooldown {
            // Require a full cooldown again before taking the next piece (smooth reclaim, at most 1 per tick).
            self.headroom_since = Some(now);
            return GuardAction::Take;
        }
        GuardAction::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;
    const GRAN: usize = 2 * MIB;
    const STEP: usize = 8192;
    const CTX: usize = 262_144;

    /// The live model's caches: one ratio-1 source layer and three ratio-2 ones, 1,024-byte compressed rows and 256-byte
    /// index keys (844,128,256 bytes a seat less 5,267,456 of rings and carry).
    fn caches() -> Vec<CacheGeo> {
        [1, 2, 2, 2].iter().flat_map(|&r| [1024, 256].map(|b| CacheGeo { ratio: r, row_bytes: b, full: CTX / r * b, step: STEP, gran: GRAN })).collect()
    }

    fn mapped(caches: &[CacheGeo], tokens: usize) -> Vec<(CacheGeo, usize)> {
        caches.iter().map(|g| (*g, g.target(tokens))).collect()
    }

    fn seat(tokens: usize) -> usize {
        mapped(&caches(), tokens).iter().map(|m| m.1).sum()
    }

    #[test]
    fn a_full_seat_is_the_fixed_one() {
        assert_eq!(caches().iter().map(|g| g.full).sum::<usize>(), 671_088_640 + 167_772_160);
        assert_eq!(seat(CTX), 838_860_800);
        assert_eq!(seat(0), 0);
    }

    #[test]
    fn a_step_is_about_25_mib_and_no_conversation_maps_more_than_once_per_step() {
        // ratio-2 index keys fill 1 MiB a step: every other step maps 2 MiB for them
        assert_eq!(seat(1), 28 * MIB);
        assert_eq!(seat(STEP), 28 * MIB);
        assert_eq!(seat(STEP + 1), 50 * MIB);
        assert_eq!(seat(2 * STEP), 50 * MIB);
        let c = caches();
        let mut have = mapped(&c, 0);
        let mut grown = 0;
        for pos in 0..CTX {
            // before the token at `pos`
            if !covers(&have, pos + 1) {
                assert_eq!(pos % STEP, 0, "mapped inside a step at {pos}");
                have = mapped(&c, pos + 1);
                grown += 1;
            }
            assert!(covers(&have, pos + 1));
        }
        assert_eq!(grown, CTX / STEP);
    }

    #[test]
    fn every_written_row_is_mapped_at_page_and_step_edges() {
        for g in caches() {
            for t in [1, 2, 2047, 2048, 2049, 4096, 4097, 8191, 8192, 8193, 16_384, 16_385, CTX - 1, CTX] {
                let m = g.target(t);
                // the last row that positions 0..t write: floor(t / ratio) rows, and a half group's row later
                assert!((t / g.ratio) * g.row_bytes <= m && g.bytes_for(t) <= m, "{g:?} at {t}");
                assert_eq!(m % GRAN, 0);
                assert!(m <= g.full.next_multiple_of(GRAN));
            }
        }
    }

    #[test]
    fn a_prompt_chunk_needs_its_last_row_before_it_starts() {
        let c = caches();
        let have = mapped(&c, STEP);
        // a 4,096-token chunk from 6,000 ends past the step
        assert!(covers(&have, 6000));
        assert!(!covers(&have, 6000 + 4096));
        assert_eq!(seat_need(&have, 6000 + 4096), 22 * MIB);
        // one that ends on the edge does not
        assert!(covers(&have, STEP));
        assert_eq!(seat_need(&have, STEP), 0);
        assert_eq!(seat_need(&mapped(&c, 0), 100_000), seat(100_000));
    }

    #[test]
    fn segments_are_whole_steps_and_add_up() {
        for g in caches() {
            for (a, b) in [(0, 1), (0, STEP), (0, 100_000), (STEP, 3 * STEP), (40_000, CTX), (CTX, CTX)] {
                let from = g.target(a);
                let v = g.segments(from, b);
                let mut at = from;
                for (off, n) in v {
                    assert_eq!(off, at);
                    assert!(n > 0 && n % GRAN == 0);
                    at += n;
                }
                assert_eq!(at, g.target(b.max(a)), "{g:?} {a}->{b}");
            }
        }
        // shrinking to any step ends on a segment edge
        let g = caches()[0];
        let edges: Vec<usize> = g.segments(0, CTX).iter().map(|s| s.0).collect();
        for k in 0..CTX / STEP {
            assert!(edges.contains(&g.target(k * STEP)));
        }
    }

    #[test]
    fn a_context_that_is_no_multiple_of_the_step_or_page_still_fits_its_range() {
        for ctx in [10_000, 32_768, 100_001] {
            for r in [1, 2] {
                let g = CacheGeo { ratio: r, row_bytes: 1024, full: ctx / r * 1024, step: STEP, gran: GRAN };
                let m = g.target(ctx);
                assert!(m >= g.full && m <= g.full.next_multiple_of(GRAN));
                assert_eq!(g.segments(0, ctx).iter().map(|s| s.1).sum::<usize>(), m);
            }
        }
    }

    #[test]
    fn rows_past_the_limit_are_named() {
        assert_eq!(row_fault("compressed rows written", 3, 8192, 8192), None);
        let e = row_fault("compressed rows written", 3, 8193, 8192).unwrap();
        assert!(e.contains("layer 3") && e.contains("8193") && e.contains("8192"), "{e}");
    }

    #[test]
    fn a_failed_row_check_never_reaches_the_gpu_on_a_growing_seat() {
        for write in [false, true] {
            assert_eq!(fault(write, true, false), Fault::Refuse);
            assert_eq!(fault(write, true, true), Fault::Panic);
        }
        // without --turn-grow a release build only says so
        assert_eq!(fault(false, false, false), Fault::Log);
        assert_eq!(fault(true, false, false), Fault::Refuse);
    }

    const PIECE: usize = 256 * MIB;
    const RES: usize = 1024 * MIB;

    fn view<'a>(free: usize, need: usize, backed: usize, floor: usize, idle: &'a [(usize, usize)], others: bool) -> PoolView<'a> {
        PoolView { free, need, reserve: RES, piece: PIECE, backed, floor, idle, must_share: others, whole: false, reuse: 0 }
    }

    #[test]
    fn the_order_is_piece_then_idle_seat_then_wait() {
        let need = 28 * MIB;
        assert_eq!(next_move(&view(RES + need, need, 10, 5, &[], true)), Move::Fits);
        let idle = [(3, 200 * MIB), (1, 100 * MIB)];
        assert_eq!(next_move(&view(RES, need, 10, 5, &idle, true)), Move::GivePiece);
        assert_eq!(next_move(&view(RES, need, 6, 5, &idle, true)), Move::GivePiece);
        // at the floor: the one idle longest
        assert_eq!(next_move(&view(RES, need, 5, 5, &idle, true)), Move::ParkIdle(3));
        assert_eq!(next_move(&view(RES, need, 5, 5, &idle[1..], true)), Move::ParkIdle(1));
        // every other seat busy
        assert_eq!(next_move(&view(RES, need, 5, 5, &[], true)), Move::Wait);
    }

    #[test]
    fn the_only_conversation_never_waits_for_others() {
        let need = 28 * MIB;
        assert_eq!(next_move(&view(RES, need, 5, 5, &[], false)), Move::GiveBelowFloor);
        assert_eq!(next_move(&view(RES, need, 1, 5, &[], false)), Move::GiveBelowFloor);
        assert_eq!(next_move(&view(RES, need, 0, 5, &[], false)), Move::UseReserve);
        assert_eq!(next_move(&view(need, need, 0, 5, &[], false)), Move::Exhausted);
    }

    #[test]
    fn a_large_seat_that_cannot_fit_leaves_pieces_and_idle_seats_alone() {
        let idle = [(2, 100 * MIB)];
        // 800 MiB asked, 1 piece above the floor + 100 MiB idle = 356 MiB
        assert_eq!(next_move(&view(RES, 800 * MIB, 6, 5, &idle, true)), Move::Wait);
        // the same for the only conversation goes on
        assert_eq!(next_move(&view(RES, 800 * MIB, 6, 5, &idle, false)), Move::GivePiece);
        assert_eq!(next_move(&view(RES, 300 * MIB, 6, 5, &idle, true)), Move::GivePiece);
    }

    #[test]
    fn what_does_not_fit_even_alone_leaves_pieces_and_idle_seats_alone() {
        let idle = [(2, 100 * MIB)];
        let all = RES + 10 * PIECE + 100 * MIB;
        let alone = |need| PoolView { whole: false, ..view(RES, need, 10, 5, &idle, false) };
        assert_eq!(next_move(&alone(all - LAST_RESERVE)), Move::GivePiece);
        assert_eq!(next_move(&alone(all - LAST_RESERVE + 1)), Move::Exhausted);
        // with an image the whole reserve must be left
        let image = |need| PoolView { whole: true, ..alone(need) };
        assert_eq!(next_move(&image(all - RES)), Move::GivePiece);
        assert_eq!(next_move(&image(all - RES + 1)), Move::Exhausted);
        assert_eq!(next_move(&PoolView { free: RES, backed: 0, idle: &[], ..image(MIB) }), Move::Exhausted);
        assert_eq!(next_move(&PoolView { free: RES, backed: 0, idle: &[], ..alone(MIB) }), Move::UseReserve);
        // it has no seat yet: emptying the idle ones leaves one it can sit in at its next try
        assert_eq!(next_move(&PoolView { reuse: FIXED, ..alone(all - LAST_RESERVE + FIXED) }), Move::GivePiece);
        for (need, room) in [(all - LAST_RESERVE, true), (all, false)] {
            assert_eq!(next_move(&alone(need)).has_room(), room);
        }
    }

    #[test]
    fn the_last_idle_seat_keeps_its_fixed_part() {
        let after = |v: &[(usize, usize)]| {
            let mut v = v.to_vec();
            last_keeps_fixed(&mut v, FIXED);
            v
        };
        assert_eq!(after(&[(3, FIXED + MIB), (1, FIXED + 2 * MIB)]), [(3, FIXED + MIB), (1, 2 * MIB)]);
        // a single one was counted without it already
        assert_eq!(after(&[(3, MIB)]), [(3, MIB)]);
        assert_eq!(after(&[]), []);
    }

    /// The main GPU's memory under `next_move` / `can_take_back`, as the runner applies them.
    struct Sim {
        free: usize,
        backed: usize,
        total: usize,
        floor: usize,
        /// (tokens, running, idle since)
        seats: Vec<Option<(usize, bool, u64)>>,
        waiting: Vec<(usize, usize)>,
        clock: u64,
        parked_idle: usize,
        /// the one asking for memory: do others wait for a seat, and how long has it run
        asks: (bool, Duration),
        /// ... and does it have an image
        whole: bool,
        /// pieces given up so far
        given: usize,
    }

    const FIXED: usize = 68 * MIB;

    impl Sim {
        fn new(total: usize, spare: usize, slots: usize) -> Sim {
            let floor = floor_pieces(total, 0.6, spare, PIECE, seat(CTX)).unwrap();
            Sim { free: RES + spare, backed: total, total, floor, seats: vec![None; slots], waiting: vec![], clock: 0, parked_idle: 0, asks: (false, Duration::ZERO), whole: false, given: 0 }
        }

        fn all(&self) -> usize {
            self.free + self.backed * PIECE + self.seats.iter().flatten().map(|s| FIXED + seat(s.0)).sum::<usize>()
        }

        fn room(&mut self, me: usize, need: usize) -> bool {
            loop {
                let mut idle: Vec<(u64, usize, usize)> =
                    self.seats.iter().enumerate().filter(|(j, _)| *j != me).filter_map(|(j, s)| s.filter(|s| !s.1).map(|s| (s.2, j, FIXED + seat(s.0)))).collect();
                idle.sort();
                let idle: Vec<(usize, usize)> = idle.into_iter().map(|(_, j, b)| (j, b)).collect();
                let others = self.seats.iter().enumerate().any(|(j, s)| j != me && s.is_some_and(|s| s.1));
                let before = self.all();
                match next_move(&PoolView { free: self.free, need, reserve: RES, piece: PIECE, backed: self.backed, floor: self.floor, idle: &idle, must_share: !may_take_all(others, self.asks.0, self.asks.1), whole: self.whole, reuse: 0 }) {
                    Move::Fits | Move::UseReserve => return true,
                    Move::GivePiece => {
                        assert!(self.backed > self.floor);
                        self.backed -= 1;
                        self.given += 1;
                        self.free += PIECE;
                    }
                    Move::GiveBelowFloor => {
                        assert!(!others && idle.is_empty());
                        self.backed -= 1;
                        self.given += 1;
                        self.free += PIECE;
                    }
                    Move::ParkIdle(j) => {
                        assert_eq!(self.backed, self.floor, "a seat was parked while the store could give");
                        self.free += FIXED + seat(self.seats[j].take().unwrap().0);
                        self.parked_idle += 1;
                    }
                    Move::Wait | Move::Exhausted => return false,
                }
                assert_eq!(self.all(), before, "memory appeared or vanished");
            }
        }

        fn grow(&mut self, j: usize, tokens: usize) -> bool {
            let had = self.seats[j].unwrap().0;
            if tokens <= had.next_multiple_of(STEP) && had > 0 {
                self.seats[j].as_mut().unwrap().0 = tokens;
                return true;
            }
            let need = seat(tokens) - seat(had);
            if self.room(j, need) {
                self.free -= need;
                self.seats[j].as_mut().unwrap().0 = tokens;
                return true;
            }
            // it waits: its seat's memory goes to the others
            self.free += FIXED + seat(had);
            self.seats[j] = None;
            self.waiting.push((j, tokens));
            false
        }

        fn sit(&mut self, j: usize, tokens: usize) -> bool {
            let need = FIXED + seat(tokens);
            if !self.room(j, need) {
                return false;
            }
            self.free -= need;
            self.clock += 1;
            self.seats[j] = Some((tokens, true, self.clock));
            true
        }

        /// One piece back to the store.
        fn refill(&mut self, waiting: bool) -> bool {
            let ok = can_take_back(self.free, RES, 28 * MIB, PIECE, self.backed, self.total, waiting);
            if ok {
                self.free -= PIECE;
                self.backed += 1;
            }
            ok
        }
    }

    #[test]
    fn one_conversation_reaches_the_full_context_alone_on_any_store() {
        for total in [4, 10, 34] {
            let mut s = Sim::new(total, 100 * MIB, 8);
            assert!(s.sit(0, 1));
            for k in 1..=CTX / STEP {
                assert!(s.grow(0, k * STEP), "stopped at step {k} with {total} pieces");
            }
            assert!(s.free >= RES, "the reserve was used");
        }
    }

    #[test]
    fn eight_conversations_grow_until_some_wait_and_all_finish() {
        let mut s = Sim::new(34, 100 * MIB, 8);
        assert_eq!(s.floor, 21);
        for j in 0..8 {
            assert!(s.sit(j, 1));
        }
        // everyone grows together towards 250K tokens: more than the 13 lendable pieces hold
        let mut left = vec![250_000usize; 8];
        let mut guard = 0;
        while left.iter().any(|&n| n > 0) {
            guard += 1;
            assert!(guard < 10_000, "no progress: {left:?}");
            for j in 0..8 {
                let Some((t, true, _)) = s.seats[j] else { continue };
                if t >= 250_000 {
                    left[j] = 0;
                    s.clock += 1;
                    s.seats[j] = Some((t, false, s.clock));
                    continue;
                }
                s.grow(j, (t / STEP + 1) * STEP);
                assert!(s.free >= RES, "the reserve was used while others ran");
                assert!(s.seats.iter().any(|s| s.is_some_and(|s| s.1)), "everybody waits");
            }
            // waiting conversations first, oldest first
            while let Some(&(j, t)) = s.waiting.first() {
                if !s.sit(j, t) {
                    break;
                }
                s.waiting.remove(0);
            }
        }
        assert!(s.parked_idle > 0, "finished conversations made room");
        assert!(s.backed >= s.floor || s.seats.iter().flatten().filter(|s| s.1).count() <= 1);
        // all idle conversations parked: the store is whole again
        for j in 0..8 {
            if let Some(x) = s.seats[j].take() {
                s.free += FIXED + seat(x.0);
            }
        }
        while s.refill(!s.waiting.is_empty()) {}
        assert_eq!(s.backed, s.total);
    }

    #[test]
    fn who_may_take_what_is_everyones() {
        let (long, short) = (MIN_TURN, MIN_TURN - Duration::from_secs(1));
        // beside others never, alone always, alone with others waiting for a minimum turn
        assert!(!may_take_all(true, false, Duration::ZERO));
        assert!(may_take_all(false, false, long * 100));
        assert!(may_take_all(false, true, short));
        assert!(!may_take_all(false, true, long));
        // the single one under the floor gives up its seat after that turn, to one that waited long enough
        assert!(must_yield(1, 4, 5, long, PASS_FOR));
        assert!(!must_yield(1, 4, 5, short, PASS_FOR));
        assert!(!must_yield(1, 4, 5, long, PASS_FOR / 2));
        assert!(!must_yield(1, 5, 5, long, PASS_FOR));
        assert!(!must_yield(2, 4, 5, long, PASS_FOR));
    }

    #[test]
    fn a_new_request_passes_the_waiting_ones_only_for_a_while() {
        assert!(may_start(3, None));
        assert!(may_start(0, None));
        assert!(may_start(3, Some(PASS_FOR / 2)));
        assert!(!may_start(3, Some(PASS_FOR)));
        // nobody runs: the waiting ones sit down first
        assert!(!may_start(0, Some(Duration::ZERO)));
    }

    #[test]
    fn a_smaller_one_is_tried_after_one_that_does_not_fit() {
        let s = Duration::from_secs;
        let tried = |waited: &[Duration], running, fits: &[bool]| {
            let mut v = vec![];
            seat_round(waited, running, |k| { v.push(k); Ok::<bool, ()>(fits[k]) }).unwrap();
            v
        };
        assert_eq!(tried(&[s(30), s(20), s(10)], 1, &[false, true, true]), [0, 1, 2]);
        // the first has waited long enough: nobody passes it
        assert_eq!(tried(&[s(60), s(20), s(10)], 1, &[false, true, true]), [0]);
        // ... unless nobody runs and it does not fit even alone (another program holds the memory)
        assert_eq!(tried(&[s(600), s(500)], 0, &[false, true]), [0, 1]);
        assert_eq!(tried(&[s(600), s(500), s(400)], 0, &[true, false, true]), [0, 1]);
        // an error ends the round
        assert_eq!(seat_round(&[s(1), s(1)], 1, |_| Err::<bool, _>("x")), Err("x"));
    }

    #[test]
    fn only_errors_at_its_own_tries_fail_a_waiting_conversation() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let (mut lacks, mut errs) = (SeatErrors::default(), SeatErrors::default());
        for s in 0..300 {
            lacks.tried(at(s), None);
            errs.tried(at(s), Some(format!("error {s}")));
            assert_eq!(SeatErrors::give_up(at(s), &mut [&mut lacks, &mut errs]), None, "after {s} s");
        }
        errs.tried(at(300), Some("the last".into()));
        // the one that waits longest only lacks memory: it goes on waiting
        assert_eq!(SeatErrors::give_up(at(300), &mut [&mut lacks, &mut errs]), Some((1, "the last".into())));
        // one try without an error starts the time again
        for s in 301..1000 {
            errs.tried(at(s), (s % 200 != 0).then(|| "e".into()));
            assert_eq!(SeatErrors::give_up(at(s), &mut [&mut errs]), None, "after {s} s");
        }
    }

    #[test]
    fn after_one_failure_the_next_conversation_has_its_five_minutes_again() {
        let t0 = Instant::now();
        let mut v: Vec<SeatErrors> = (0..3).map(|_| SeatErrors::default()).collect();
        let mut failed = vec![];
        for s in 0..1000 {
            let now = t0 + Duration::from_secs(s);
            v.iter_mut().for_each(|e| e.tried(now, Some("e".into())));
            if let Some((k, _)) = SeatErrors::give_up(now, &mut v.iter_mut().collect::<Vec<_>>()) {
                v.remove(k);
                failed.push(s);
            }
        }
        assert_eq!(failed, [300, 601, 902]);
    }

    #[test]
    fn a_long_wait_is_reported_once_a_minute() {
        let s = Duration::from_secs;
        assert!(!wait_line_due(s(59), None));
        assert!(wait_line_due(s(60), None));
        assert!(!wait_line_due(s(100), Some(s(40))));
        assert!(wait_line_due(s(120), Some(s(60))));
    }

    /// Conversations taking turns second by second, with the runner's rules.
    struct Talk {
        tokens: usize,
        /// positions its seat must hold to go on
        needs: usize,
        goal: usize,
        seated: Option<u64>,
        since: u64,
        arrives: u64,
        longest_wait: u64,
        turns: u32,
        done: Option<u64>,
        /// last second it found no room with nobody running
        alone: Option<u64>,
    }

    const LIMIT: Duration = Duration::from_secs(1800);
    /// Tokens of one that never gets a seat (its image never gets the whole reserve): it fails after `LIMIT`.
    const NEVER: usize = usize::MAX / 2;

    /// Runs (arrival second, tokens on arrival, tokens at the end) to their ends, `rate` tokens a second shared by those
    /// running.
    fn take_turns(s: &mut Sim, goals: &[(u64, usize, usize)], rate: usize) -> Vec<Talk> {
        take_turns_with(s, goals, rate, None, |_, _, _| {})
    }

    /// The same; conversation `image` needs the whole reserve besides its seat, and `each` is called every second.
    fn take_turns_with(s: &mut Sim, goals: &[(u64, usize, usize)], rate: usize, image: Option<usize>, mut each: impl FnMut(u64, &mut Sim, &[Talk])) -> Vec<Talk> {
        let d = Duration::from_secs;
        let mut v: Vec<Talk> = goals.iter().map(|&(arrives, tokens, goal)| Talk { tokens, needs: tokens + 1, goal, seated: None, since: arrives, arrives, longest_wait: 0, turns: 0, done: None, alone: None }).collect();
        for now in 0..2_000_000u64 {
            if v.iter().all(|t| t.done.is_some()) {
                return v;
            }
            each(now, s, &v);
            // seats_turn: longest wait first (a new request waits like the others here)
            let mut q: Vec<usize> = (0..v.len()).filter(|&j| v[j].seated.is_none() && v[j].done.is_none() && v[j].arrives <= now).collect();
            q.sort_by_key(|&j| v[j].since);
            let counted = |t: &Talk| counted_wait(d(now - t.since), t.alone.map(|a| d(now - a)));
            let presses = |t: &Talk| t.seated.is_none() && t.done.is_none() && t.arrives <= now && counts(t.alone.map(|a| d(now - a)));
            let waited: Vec<Duration> = q.iter().map(|&j| counted(&v[j])).collect();
            let run = |v: &[Talk]| v.iter().filter(|t| t.seated.is_some()).count();
            let n = run(&v);
            seat_round(&waited, n, |k| {
                s.asks = (q.len() > 1, Duration::ZERO);
                let nobody = run(&v) == 0;
                let t = &mut v[q[k]];
                s.whole = image == Some(q[k]);
                let sat = t.tokens != NEVER && s.sit(q[k], t.needs);
                s.whole = false;
                if !sat {
                    if nobody {
                        t.alone = Some(now);
                    }
                    return Ok::<bool, ()>(false);
                }
                (t.longest_wait, t.seated, t.turns) = (t.longest_wait.max(now - t.since), Some(now), t.turns + 1);
                Ok(true)
            })
            .unwrap();
            for t in v.iter_mut().filter(|t| t.seated.is_none() && t.done.is_none() && t.arrives <= now) {
                if waited_out(d(now - t.since), LIMIT, true).is_some() {
                    (t.done, t.longest_wait) = (Some(now), now - t.since);
                }
            }
            let longest = v.iter().filter(|t| t.seated.is_none() && t.done.is_none() && t.arrives <= now).map(counted).max();
            if let (Some(j), Some(w)) = (v.iter().position(|t| t.seated.is_some()), longest) {
                if must_yield(run(&v), s.backed, s.floor, d(now - v[j].seated.unwrap()), w) {
                    let x = s.seats[j].take().unwrap();
                    s.free += FIXED + seat(x.0);
                    (v[j].seated, v[j].since, v[j].needs, v[j].alone) = (None, now, v[j].tokens + 1, None);
                    continue;
                }
            }
            if !v.iter().any(presses) {
                s.refill(false);
            }
            assert!(run(&v) > 0 || v.iter().enumerate().all(|(j, t)| t.done.is_some() || t.arrives > now || t.tokens == NEVER || image == Some(j)), "everybody waits at {now}");
            let share = rate / run(&v).max(1);
            for j in 0..v.len() {
                let Some(at) = v[j].seated else { continue };
                let to = (v[j].tokens + share).min(v[j].goal);
                s.asks = (v.iter().any(presses), d(now - at));
                if !s.grow(j, to) {
                    s.waiting.clear();
                    (v[j].seated, v[j].since, v[j].needs, v[j].alone) = (None, now, to, None);
                    continue;
                }
                v[j].tokens = to;
                if to == v[j].goal {
                    (v[j].seated, v[j].done) = (None, Some(now));
                    let x = s.seats[j].take().unwrap();
                    s.free += FIXED + seat(x.0);
                }
            }
        }
        panic!("no end: {:?}", v.iter().map(|t| (t.tokens, t.goal, t.turns)).collect::<Vec<_>>());
    }

    /// Another program took `taken` bytes after the load. (At load one full conversation always fits above the floor; only
    /// then does a lone one have to go under it.)
    fn squeezed(taken: usize, slots: usize) -> Sim {
        let mut s = Sim::new(10, 100 * MIB, slots);
        s.free -= taken;
        s
    }

    #[test]
    fn two_conversations_that_fit_only_alone_take_long_turns_and_both_finish() {
        let mut s = squeezed(1000 * MIB, 2);
        let v = take_turns(&mut s, &[(0, 180_000, 250_000), (5, 180_000, 250_000)], 200);
        for t in &v {
            // 70,000 tokens are 9 growth steps of 41 s: changing at every step would be 9 turns
            assert!(t.turns <= 4, "{} turns", t.turns);
            // and neither waits until the other is done (350 s)
            assert!(t.longest_wait <= MIN_TURN.as_secs() + 45, "waited {} s", t.longest_wait);
        }
    }

    #[test]
    fn a_large_conversation_is_not_starved_by_small_ones() {
        // small ones keep coming, two at once for 1,000 s; the large one fits beside none
        let mut goals = vec![(100, 180_000, 250_000)];
        goals.extend((0..30).map(|k| (k * 33, 0, 15_000)));
        let mut s = squeezed(850 * MIB, goals.len());
        let v = take_turns(&mut s, &goals, 450);
        assert!(v[0].longest_wait <= 200, "the large one waited {} s at a time", v[0].longest_wait);
        assert!(v[0].turns <= 3 && v[0].done.unwrap() <= 700, "the large one ended at {} s after {} turns", v[0].done.unwrap(), v[0].turns);
        let small = v[1..].iter().map(|t| t.longest_wait).max().unwrap();
        assert!(small <= 200, "a small one waited {small} s");
    }

    #[test]
    fn a_small_request_beside_a_large_one_gets_its_turn() {
        // the large one is alone and under the floor when the small one comes
        let mut s = squeezed(1000 * MIB, 2);
        let v = take_turns(&mut s, &[(0, 180_000, 250_000), (30, 0, 2_000)], 200);
        assert!(v[1].longest_wait <= PASS_FOR.as_secs() + MIN_TURN.as_secs(), "the small one waited {} s", v[1].longest_wait);
        assert!(v[0].turns <= 2, "{} turns", v[0].turns);
    }

    #[test]
    fn one_that_does_not_even_fit_alone_does_not_make_the_running_one_give_way_again_and_again() {
        // the large one writes for an hour, under the floor, beside one that can never sit down
        let mut s = squeezed(1000 * MIB, 2);
        let v = take_turns(&mut s, &[(0, 180_000, 250_000), (30, NEVER, NEVER)], 20);
        let end = v[0].done.unwrap();
        assert!(end >= 3000 && v[1].alone.is_some(), "ended at {end} s, tried alone: {:?}", v[1].alone);
        // it makes way once per `ALONE_RETRY` at most, not every `MIN_TURN` (29 times)
        assert!(v[0].turns as u64 <= 2 + end / ALONE_RETRY.as_secs(), "{} turns in {end} s", v[0].turns);
    }

    #[test]
    fn one_that_does_not_even_fit_alone_does_not_hold_up_the_others() {
        // two small ones beside it run at the same time, though it has waited far longer than `PASS_FOR`
        let mut s = squeezed(0, 4);
        let v = take_turns(&mut s, &[(0, NEVER, NEVER), (200, 0, 20_000), (210, 0, 20_000)], 100);
        assert!(v[2].longest_wait <= 1, "waited {} s", v[2].longest_wait);
        // and one that fits alone still gets its turn beside a large one
        let mut s = squeezed(1000 * MIB, 3);
        let v = take_turns(&mut s, &[(0, 180_000, 250_000), (30, NEVER, NEVER), (300, 180_000, 200_000)], 50);
        assert!(v[2].longest_wait <= PASS_FOR.as_secs() + MIN_TURN.as_secs(), "waited {} s", v[2].longest_wait);
    }

    #[test]
    fn one_that_does_not_even_fit_alone_leaves_the_store_to_the_others_and_sits_when_memory_comes() {
        // another program took 650 MiB; a conversation with an image then needs more than there is, the small ones do not
        let mut s = Sim::new(2, 800 * MIB, 3);
        s.free -= 650 * MIB;
        // the first one needs a piece of the store and ends; for a while nobody runs; then a small one runs
        let goals = [(0, 55_000, 60_000), (10, 240_000, 250_000), (700, 0, 8_000)];
        let mut given = 0;
        let v = take_turns_with(&mut s, &goals, 10, Some(1), |now, s, v| match now {
            650 => given = s.given,
            720..1000 => {
                assert!(v[1].seated.is_none() && v[2].seated.is_some());
                assert_eq!(s.backed, s.total, "the store has its pieces back beside the waiting one, {now} s");
            }
            // the other program ends
            1000 => {
                assert!(given > 0 && s.given == given, "{given} pieces given by 650 s, {} by 1000 s", s.given);
                s.free += 1000 * MIB;
            }
            _ => {}
        });
        assert!(given <= 3, "{given} pieces given for one that cannot sit");
        assert_eq!((v[1].longest_wait, v[1].tokens), (990, 250_000), "it sits as soon as there is memory");
    }

    #[test]
    fn a_wait_ends_at_its_limit_and_only_there() {
        // the one that never fits fails after the limit, the other one finishes
        let mut s = squeezed(1000 * MIB, 2);
        let v = take_turns(&mut s, &[(0, 180_000, 250_000), (2500, NEVER, NEVER)], 20);
        assert_eq!((v[1].done, v[1].longest_wait), (Some(2500 + LIMIT.as_secs()), LIMIT.as_secs()));
        assert_eq!(v[0].tokens, 250_000, "ended at {:?}", v[0].done);
        // two that take turns for two hours wait long after the limit since they came, but never that long at a time
        let mut s = squeezed(1000 * MIB, 2);
        for t in take_turns(&mut s, &[(0, 180_000, 250_000), (5, 180_000, 250_000)], 20) {
            assert!(t.tokens == 250_000 && t.turns > 10, "{} tokens, {} turns, ended at {:?}", t.tokens, t.turns, t.done);
        }
    }

    #[test]
    fn the_error_after_the_wait_limit_says_what_to_do() {
        let s = Duration::from_secs;
        assert_eq!(waited_out(s(1799), s(1800), true), None);
        let e = waited_out(s(1800), s(1800), true).unwrap();
        for part in ["no GPU memory came free", "30 minutes", "Try again", "is kept"] {
            assert!(e.contains(part), "{e}");
        }
        // a request that had not started yet has nothing to keep
        let e = waited_out(s(100), s(90), false).unwrap();
        assert!(e.contains("90 seconds") && e.contains("Try again") && !e.contains("kept"), "{e}");
    }

    #[test]
    fn a_conversation_tried_alone_counts_again_after_a_while() {
        let s = Duration::from_secs;
        assert_eq!(counted_wait(s(900), None), s(900));
        assert_eq!(counted_wait(s(900), Some(s(1))), Duration::ZERO);
        assert_eq!(counted_wait(s(900), Some(ALONE_RETRY)), s(900));
    }

    #[test]
    fn a_conversation_that_gave_up_its_seat_does_not_get_it_straight_back() {
        let mut s = Sim::new(10, 0, 4);
        for j in 0..4 {
            assert!(s.sit(j, STEP));
        }
        let mut k = 1;
        let gone = 'out: loop {
            k += 1;
            for j in 0..4 {
                if !s.grow(j, k * STEP) {
                    break 'out j;
                }
            }
        };
        let (j, t) = s.waiting[0];
        assert_eq!(j, gone);
        assert!(!s.sit(j, t), "it would sit down again with nothing changed");
    }

    #[test]
    fn a_piece_comes_back_only_with_a_step_to_spare() {
        let m = 28 * MIB;
        assert!(can_take_back(RES + PIECE + m, RES, m, PIECE, 9, 10, false));
        assert!(!can_take_back(RES + PIECE + m - 1, RES, m, PIECE, 9, 10, false));
        assert!(!can_take_back(RES + 4 * PIECE, RES, m, PIECE, 10, 10, false));
        assert!(!can_take_back(RES + 4 * PIECE, RES, m, PIECE, 9, 10, true));
        // just after a piece was given for one step, it does not go straight back
        let free = RES + PIECE - m;
        assert!(!can_take_back(free, RES, m, PIECE, 9, 10, false));
    }

    #[test]
    fn the_floor_leaves_room_for_one_full_conversation() {
        assert_eq!(floor_pieces(34, 0.6, 100 * MIB, PIECE, seat(CTX)), Ok(21));
        assert_eq!(floor_pieces(34, 0.0, 0, PIECE, seat(CTX)), Ok(0));
        // 800 MiB for one conversation = 4 pieces: a floor of 4 of 4 would leave none
        assert_eq!(floor_pieces(4, 1.0, 0, PIECE, seat(CTX)), Ok(0));
        assert_eq!(floor_pieces(6, 1.0, 0, PIECE, seat(CTX)), Ok(2));
        assert_eq!(floor_pieces(0, 0.6, seat(CTX), PIECE, seat(CTX)), Ok(0));
        assert!(floor_pieces(3, 0.6, 0, PIECE, seat(CTX)).unwrap_err().contains("full context"));
    }

    #[test]
    fn smaller_pieces_cost_one_expert_each() {
        let big = 9_630_000;
        let (n, fit, pad) = store_budget(9_000_000_000, PIECE, big);
        assert_eq!((n, pad), (33, 33 * big));
        assert_eq!(fit + pad, 33 * PIECE);
        let (n2, _, pad2) = store_budget(9_000_000_000, PIECE / 2, big);
        assert_eq!((n2, pad2), (67, 67 * big));
        assert_eq!(store_budget(PIECE - 1, PIECE, big), (0, 0, 0));
        assert_eq!(store_budget(PIECE, PIECE, PIECE + 1), (1, 0, PIECE));
    }

    fn opts() -> GrowOptions {
        GrowOptions { grow: true, parallel: 4, turn_static: false, cache_sessions: 1, step_tokens: 8192, piece_mib: 256, reserve_mib: 1024, floor: 0.6, park_gb: 64.0, wait_limit_s: 1800 }
    }

    #[test]
    fn bad_option_combinations_are_refused_with_the_option_named() {
        let c = opts().check().unwrap().unwrap();
        assert_eq!((c.piece, c.reserve, c.step_tokens), (256 << 20, 1 << 30, 8192));
        let bad = |o: GrowOptions, name: &str| {
            let e = o.check().unwrap_err();
            assert!(e.contains(name), "{e}");
        };
        bad(GrowOptions { turn_static: true, ..opts() }, "--turn-static");
        bad(GrowOptions { cache_sessions: 4, ..opts() }, "--cache-sessions 4");
        bad(GrowOptions { cache_sessions: 4, parallel: 1, ..opts() }, "--cache-sessions 4");
        bad(GrowOptions { parallel: 1, ..opts() }, "--parallel");
        bad(GrowOptions { step_tokens: 100, ..opts() }, "--turn-grow-tokens");
        bad(GrowOptions { piece_mib: 8, ..opts() }, "--turn-piece-mib");
        bad(GrowOptions { reserve_mib: 0, ..opts() }, "--turn-reserve-mib");
        bad(GrowOptions { floor: f64::NAN, ..opts() }, "--turn-store-floor");
        bad(GrowOptions { floor: 1.5, ..opts() }, "--turn-store-floor");
        bad(GrowOptions { park_gb: 0.0, ..opts() }, "--turn-park-gb");
        bad(GrowOptions { park_gb: f64::NAN, ..opts() }, "--turn-park-gb");
        bad(GrowOptions { wait_limit_s: 0, ..opts() }, "--turn-wait-limit-s");
    }

    #[test]
    fn without_turn_grow_every_combination_passes() {
        let o = GrowOptions { grow: false, parallel: 1, turn_static: true, cache_sessions: 9, step_tokens: 0, piece_mib: 0, reserve_mib: 0, floor: -1.0, park_gb: 0.0, wait_limit_s: 0 };
        assert_eq!(o.check(), Ok(None));
    }

    #[test]
    fn rate_log_counts_what_it_held_back() {
        let mut r = RateLog::default();
        let t = Instant::now();
        let s = Duration::from_secs(5);
        assert_eq!(r.allow(t, s), Some(0));
        assert_eq!(r.allow(t + Duration::from_secs(1), s), None);
        assert_eq!(r.allow(t + Duration::from_secs(4), s), None);
        assert_eq!(r.allow(t + Duration::from_secs(5), s), Some(2));
        assert_eq!(r.allow(t + Duration::from_secs(6), Duration::ZERO), Some(0));
    }

    #[test]
    fn vram_guard_env_parsing_and_disable() {
        assert_eq!(VramGuardCfg::from_raw(None, None, None), VramGuardCfg::default());
        for off in ["0", "false", "FALSE", " off ", "Off"] {
            assert!(!parse_opt_out_env(Some(off)), "{off}");
            let mut g = VramGuard::new(VramGuardCfg::from_raw(Some(off), None, None));
            let t = Instant::now();
            assert!(!g.is_enabled());
            assert!(!g.should_poll(t));
            assert_eq!(g.evaluate(t, 0, RES, 28 * MIB, PIECE, 20, 30, 5, false, false), GuardAction::None);
        }
        for on in ["", "1", "true", "on", "yes"] {
            assert!(parse_opt_out_env(Some(on)), "{on}");
        }
        let custom = VramGuardCfg::from_raw(Some("1"), Some("250"), Some("8"));
        assert!(custom.enabled);
        assert_eq!(custom.poll_interval, Duration::from_millis(250));
        assert_eq!(custom.reclaim_cooldown, Duration::from_secs(8));
        assert_eq!(custom.reclaim_deadband, 256 * MIB);
        // Invalid / zero poll falls back to default 500 ms; invalid reclaim falls back to 5 s; 0 s reclaim allowed.
        let fallback = VramGuardCfg::from_raw(None, Some("0"), Some("abc"));
        assert_eq!(fallback.poll_interval, Duration::from_millis(500));
        assert_eq!(fallback.reclaim_cooldown, Duration::from_secs(5));
        assert_eq!(VramGuardCfg::from_raw(None, Some("bad"), Some("0")).reclaim_cooldown, Duration::ZERO);
    }

    #[test]
    fn vram_guard_external_app_consumes_1gib_gives_4_pieces() {
        let mut g = VramGuard::new(VramGuardCfg::default());
        let t0 = Instant::now();
        let (mut free, mut backed, total, floor, margin) = (RES - 1024 * MIB, 30usize, 30usize, 10usize, 28 * MIB);
        assert!(g.should_poll(t0));
        assert_eq!(g.evaluate(t0, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::Give);
        // Simulate grow.rs giving pieces in one tick until free >= reserve or floor reached.
        let mut given = 0;
        while free < RES && backed > floor {
            backed -= 1;
            free += PIECE;
            given += 1;
        }
        assert_eq!(given, 4);
        assert_eq!(backed, 26);
        assert_eq!(free, RES);
        // Rate limited until poll_interval elapses.
        assert!(!g.should_poll(t0 + Duration::from_millis(499)));
        assert!(g.should_poll(t0 + Duration::from_millis(500)));
        assert_eq!(g.evaluate(t0 + Duration::from_millis(500), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
    }

    #[test]
    fn vram_guard_external_app_frees_1gib_waits_for_deadband_and_cooldown_then_reclaims_smoothly() {
        let mut g = VramGuard::new(VramGuardCfg::default());
        let t0 = Instant::now();
        let (total, floor, margin) = (30usize, 10usize, 28 * MIB);
        let mut backed = 26usize;
        // reserve (1024) + piece (256) + deadband (256) = 1536 MiB required.
        // External app frees 1024 MiB -> free = 2048 MiB.
        let mut free = RES + 1024 * MIB;
        let threshold = RES + PIECE + VRAM_GUARD_DEADBAND_BYTES;
        assert_eq!(threshold, 1536 * MIB);

        // Start of sustained headroom: starts cooldown, does NOT take immediately.
        assert_eq!(g.evaluate(t0, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        // Before 5 s cooldown: still None on 500 ms polls.
        for step in 1..10 {
            let t = t0 + Duration::from_millis(step * 500);
            assert_eq!(g.evaluate(t, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        }
        // At exactly 5 s: takes 1 piece and resets cooldown for the next piece.
        let t1 = t0 + Duration::from_secs(5);
        assert_eq!(g.evaluate(t1, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::Take);
        backed += 1;
        free -= PIECE; // 1792 MiB (>= 1536)

        // Immediately after taking: must wait another full 5 s cooldown.
        assert_eq!(g.evaluate(t1 + Duration::from_millis(500), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        assert_eq!(g.evaluate(t1 + Duration::from_millis(4500), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        let t2 = t1 + Duration::from_secs(5);
        assert_eq!(g.evaluate(t2, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::Take);
        backed += 1;
        free -= PIECE; // 1536 MiB (exact threshold)

        let t3 = t2 + Duration::from_secs(5);
        assert_eq!(g.evaluate(t3, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::Take);
        backed += 1;
        free -= PIECE; // 1280 MiB (< 1536, > 1024)
        assert_eq!((backed, free), (29, RES + 256 * MIB));

        // Now inside deadband (1280 MiB): must NOT take the 4th piece even after 30 s.
        assert_eq!(g.evaluate(t3 + Duration::from_secs(5), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        assert_eq!(g.evaluate(t3 + Duration::from_secs(30), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        assert_eq!(backed, 29);

        // Waiting conversations or refill pause block reclaim and reset cooldown timer.
        assert_eq!(g.evaluate(t3 + Duration::from_secs(31), RES + 1024 * MIB, RES, margin, PIECE, backed, total, floor, true, false), GuardAction::None);
        assert_eq!(g.evaluate(t3 + Duration::from_secs(32), RES + 1024 * MIB, RES, margin, PIECE, backed, total, floor, false, true), GuardAction::None);
        assert_eq!(g.evaluate(t3 + Duration::from_secs(33), RES + 1024 * MIB, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
    }

    #[test]
    fn vram_guard_oscillating_desktop_vram_has_zero_thrashing() {
        let mut g = VramGuard::new(VramGuardCfg::default());
        let t0 = Instant::now();
        let (backed, total, floor, margin) = (26usize, 30usize, 10usize, 28 * MIB);
        // Oscillates between reserve and just below reserve + 512 MiB.
        for i in 0..40 {
            let t = t0 + Duration::from_millis(i * 500);
            let free = if i % 2 == 0 { RES } else { RES + 512 * MIB - 1 };
            assert_eq!(g.evaluate(t, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None, "tick {i}");
        }
        // Brief spikes above threshold separated by dips below threshold never finish the 5 s cooldown.
        for cycle in 0..6u64 {
            let base = t0 + Duration::from_secs(20 + cycle * 4);
            assert_eq!(g.evaluate(base, RES + 600 * MIB, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
            assert_eq!(g.evaluate(base + Duration::from_secs(2), RES + 600 * MIB, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
            assert_eq!(g.evaluate(base + Duration::from_secs(3), RES + 400 * MIB, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        }
    }

    #[test]
    fn vram_guard_clamps_at_floor_without_panic_or_log_spam() {
        let mut g = VramGuard::new(VramGuardCfg::default());
        let t0 = Instant::now();
        let (total, floor, margin) = (30usize, 10usize, 28 * MIB);
        // Already at floor while below reserve: logs once, never again while clamped.
        assert_eq!(
            g.evaluate(t0, RES - 512 * MIB, RES, margin, PIECE, floor, total, floor, false, false),
            GuardAction::AtFloor { entered_floor: true }
        );
        for step in 1..10 {
            assert_eq!(
                g.evaluate(t0 + Duration::from_millis(step * 500), RES - 512 * MIB, RES, margin, PIECE, floor, total, floor, false, false),
                GuardAction::AtFloor { entered_floor: false }
            );
        }
        // Also when backed < floor (e.g., solo conversation went below floor earlier).
        assert_eq!(
            g.evaluate(t0 + Duration::from_secs(10), RES - 512 * MIB, RES, margin, PIECE, floor - 2, total, floor, false, false),
            GuardAction::AtFloor { entered_floor: false }
        );
        // Recovers above reserve -> resets clamped flag, so a future drop logs once again.
        assert_eq!(g.evaluate(t0 + Duration::from_secs(11), RES, RES, margin, PIECE, floor, total, floor, false, false), GuardAction::None);
        assert_eq!(
            g.evaluate(t0 + Duration::from_secs(12), RES - 1, RES, margin, PIECE, floor, total, floor, false, false),
            GuardAction::AtFloor { entered_floor: true }
        );
    }
}
