//! Saved conversations that outlive the server (`--chat-pool-dir`): the files, what a
//! start takes back from earlier runs, and what is removed when. No GPU here: `turns/persist.rs` moves the states.
//!
//! One folder holds everything (`<build>` is the hash of the model-and-build fingerprint, `<nonce>` is random per run):
//!
//! * `dsx-conv-<build>-<nonce>-<id>-<part>.bin`: part 0 is a conversation's whole state, the others its rewind points.
//!   Each carries the next-token values that belong to it and a checksum. A conversation cut off while its prompt was
//!   being read has no such values for part 0: it serves only a prompt that goes on from it.
//! * `dsx-conv-<build>-<nonce>-<id>.idx`: the index of one conversation (its tokens, fingerprint, parts and their
//!   sizes, last use, times continued, checksum). Written last and by rename: without it the parts do not count.
//! * `dsx-start-<build>-<tokens>-<hash>.bin`: a prompt start several conversations share. No index.
//! * `.<name>.<nonce>.tmp`: a file being written. `dsx-pool.lock`: held by the one server that uses the folder.
//!
//! Nothing else in the folder is ever touched. Log lines carry counts and sizes only.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow, bail, ensure};

pub mod purge;
use super::turns_policy::replaces;
use purge::{Item, Space, What, Why, purge_plan};
pub use purge::Limits;

pub const GIB: u64 = 1 << 30;
const LOCK_FILE: &str = "dsx-pool.lock";
use crate::fp4_cache::layout;
/// magic, three ids, payload bytes, number of next-token values, checksum
const HEADER: usize = 56;
/// How often an idle server looks for old files.
const IDLE_PURGE: Duration = Duration::from_secs(600);
/// A write looks this often whether it should stop.
const BLOCK: usize = 4 << 20;
/// Prompt starts seen once that are remembered; past it the list starts afresh (one is then written a sighting later).
const SEEN_MAX: usize = 4096;

// ---------------------------------------------------------------------------------------------------------------------
// checksum

/// XXH64 (about 10 GB/s: a 577 MB conversation takes some 60 ms). Finds damage, not tampering.
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    let round = |acc: u64, w: u64| acc.wrapping_add(w.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    let mut stripes = data.chunks_exact(32);
    let mut h = if data.len() >= 32 {
        let mut v = [seed.wrapping_add(P1).wrapping_add(P2), seed.wrapping_add(P2), seed, seed.wrapping_sub(P1)];
        for s in &mut stripes {
            for (k, v) in v.iter_mut().enumerate() {
                *v = round(*v, word(&s[k * 8..k * 8 + 8]));
            }
        }
        let mut h = v[0].rotate_left(1).wrapping_add(v[1].rotate_left(7)).wrapping_add(v[2].rotate_left(12)).wrapping_add(v[3].rotate_left(18));
        for v in v {
            h = (h ^ round(0, v)).wrapping_mul(P1).wrapping_add(P4);
        }
        h
    } else {
        seed.wrapping_add(P5)
    };
    h = h.wrapping_add(data.len() as u64);
    let mut words = stripes.remainder().chunks_exact(8);
    for w in &mut words {
        h = (h ^ round(0, word(w))).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
    }
    let mut rest = words.remainder();
    if rest.len() >= 4 {
        h = (h ^ (u32::from_le_bytes(rest[..4].try_into().unwrap()) as u64).wrapping_mul(P1)).rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        rest = &rest[4..];
    }
    for &b in rest {
        h = (h ^ (b as u64).wrapping_mul(P5)).rotate_left(11).wrapping_mul(P1);
    }
    h = (h ^ (h >> 33)).wrapping_mul(P2);
    h = (h ^ (h >> 29)).wrapping_mul(P3);
    h ^ (h >> 32)
}

fn token_hash(t: &[u32]) -> u64 {
    xxh64(&t.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(), 0)
}

// ---------------------------------------------------------------------------------------------------------------------
// names

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct ConvId {
    pub build: u64,
    pub nonce: u64,
    pub id: u64,
}

impl ConvId {
    fn stem(&self) -> String {
        format!("dsx-conv-{:016x}-{:016x}-{}", self.build, self.nonce, self.id)
    }
    fn index(&self) -> String {
        format!("{}.idx", self.stem())
    }
    fn part(&self, part: u64) -> String {
        format!("{}-{part}.bin", self.stem())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Name {
    Index(ConvId),
    Part(ConvId, u64),
    Start { build: u64, tokens: u64, hash: u64 },
    /// one of the above, not finished
    Temp,
}

fn start_name(build: u64, tokens: u64, hash: u64) -> String {
    format!("dsx-start-{build:016x}-{tokens}-{hash:016x}.bin")
}

/// What a file of the pool is; None = not one of ours, never touched.
fn parse_name(name: &str) -> Option<Name> {
    if let Some(t) = name.strip_prefix('.') {
        let (inner, nonce) = t.strip_suffix(".tmp")?.rsplit_once('.')?;
        u64::from_str_radix(nonce, 16).ok().filter(|n| format!("{n:016x}") == nonce)?;
        return parse_name(inner).filter(|n| *n != Name::Temp).map(|_| Name::Temp);
    }
    let hex = |s: &str| u64::from_str_radix(s, 16).ok();
    let (found, again) = if let Some(s) = name.strip_prefix("dsx-conv-") {
        let (body, index) = match s.strip_suffix(".idx") {
            Some(b) => (b, true),
            None => (s.strip_suffix(".bin")?, false),
        };
        let f: Vec<&str> = body.split('-').collect();
        if f.len() != if index { 3 } else { 4 } {
            return None;
        }
        let c = ConvId { build: hex(f[0])?, nonce: hex(f[1])?, id: f[2].parse().ok()? };
        if index {
            (Name::Index(c), c.index())
        } else {
            let part = f[3].parse().ok()?;
            (Name::Part(c, part), c.part(part))
        }
    } else {
        let f: Vec<&str> = name.strip_prefix("dsx-start-")?.strip_suffix(".bin")?.split('-').collect();
        let &[b, t, h] = f.as_slice() else { return None };
        let (build, tokens, hash) = (hex(b)?, t.parse().ok()?, hex(h)?);
        (Name::Start { build, tokens, hash }, start_name(build, tokens, hash))
    };
    // exactly as this program writes it (no "+1", no missing zeros)
    (again == name).then_some(found)
}

// ---------------------------------------------------------------------------------------------------------------------
// the state files

/// A saved state read back: `payload()` is what the engine exported.
#[derive(Debug)]
pub struct StateFile {
    buf: Vec<u8>,
    at: std::ops::Range<usize>,
    /// the next-token values that belong to it (None: a point between prompt chunks)
    pub logits: Option<Vec<f32>>,
}

impl StateFile {
    /// A file without this module's header (the folders used without `--chat-pool-dir`).
    pub fn plain(buf: Vec<u8>) -> Self {
        let at = 0..buf.len();
        Self { buf, at, logits: None }
    }
    pub fn payload(&self) -> &[u8] {
        &self.buf[self.at.clone()]
    }
}

/// Why a file did not load.
#[derive(Debug)]
pub enum ReadFail {
    /// the file is damaged, or is not what its name says: it can be removed
    Bad(String),
    /// the disk did not give it: says nothing about its contents
    Io(io::Error),
}

impl std::fmt::Display for ReadFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bad(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for ReadFail {}

fn logit_bytes(l: Option<&[f32]>) -> Vec<u8> {
    l.unwrap_or_default().iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn file_sum(head: &[u8], payload: &[u8], logits: &[u8]) -> u64 {
    xxh64(logits, payload.chunks(BLOCK).fold(xxh64(head, 0), |h, b| xxh64(b, h)))
}

fn new_file(path: &Path) -> io::Result<File> {
    let mut o = File::options();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}

/// Write a new file (never over an existing one); nothing half-written stays behind. Returns its size and checksum, None
/// when `stop` said so before the end (asked every 4 MiB).
fn write_state(path: &Path, ids: [u64; 3], payload: &[u8], logits: Option<&[f32]>, stop: &dyn Fn() -> bool) -> io::Result<Option<(u64, u64)>> {
    let lb = logit_bytes(logits);
    let mut head = Vec::with_capacity(HEADER);
    head.extend_from_slice(layout().file_magic());
    for v in [ids[0], ids[1], ids[2], payload.len() as u64, (lb.len() / 4) as u64] {
        head.extend_from_slice(&v.to_le_bytes());
    }
    let mut f = new_file(path)?;
    let r = (|| {
        // the header comes last: until then the file is none
        f.write_all(&[0; HEADER])?;
        let mut sum = xxh64(&head, 0);
        for b in payload.chunks(BLOCK) {
            if stop() {
                return Ok(None);
            }
            sum = xxh64(b, sum);
            f.write_all(b)?;
        }
        sum = xxh64(&lb, sum);
        f.write_all(&lb)?;
        f.seek(SeekFrom::Start(0))?;
        head.extend_from_slice(&sum.to_le_bytes());
        f.write_all(&head)?;
        Ok(Some(((HEADER + payload.len() + lb.len()) as u64, sum)))
    })();
    if !matches!(r, Ok(Some(_))) {
        let _ = std::fs::remove_file(path);
    }
    r
}

fn read_state(path: &Path, ids: [u64; 3]) -> std::result::Result<StateFile, ReadFail> {
    let mut buf = vec![];
    File::open(path).and_then(|mut f| f.read_to_end(&mut buf)).map_err(ReadFail::Io)?;
    let bad = |m: &str| Err(ReadFail::Bad(m.into()));
    if buf.len() < HEADER || &buf[..8] != layout().file_magic() {
        return bad("not a saved state of this version");
    }
    let u = |i: usize| u64::from_le_bytes(buf[8 + i * 8..16 + i * 8].try_into().unwrap());
    if [u(0), u(1), u(2)] != ids {
        return bad("the file belongs to another saved state");
    }
    let (n, k) = (u(3), u(4));
    if n.checked_add(k.saturating_mul(4)).and_then(|x| x.checked_add(HEADER as u64)) != Some(buf.len() as u64) {
        return bad("the file is cut short");
    }
    let end = HEADER + n as usize;
    if file_sum(&buf[..HEADER - 8], &buf[HEADER..end], &buf[end..]) != u(5) {
        return bad("checksum mismatch");
    }
    let logits = (k > 0).then(|| buf[end..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
    Ok(StateFile { buf, at: HEADER..end, logits })
}

// ---------------------------------------------------------------------------------------------------------------------
// the index

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Part {
    pub part: u64,
    /// tokens its state covers
    pub pos: usize,
    bytes: u64,
    sum: u64,
    logits: bool,
}

/// One saved conversation.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Entry {
    pub id: ConvId,
    pub tokens: Vec<u32>,
    /// its prompt checkpoints, for a next prompt that shares only part of `tokens`
    pub points: Vec<Part>,
    state: Part,
    /// last use, seconds since 1970
    pub used: u64,
    /// how often it was continued after it was saved
    pub continued: u64,
    /// loads that failed since it was last on the GPU: its state file could not be read, the engine did not take it
    unreadable: u32,
    refused: u32,
}

impl Entry {
    /// The state has its next-token values: it serves any prompt that carries its tokens. Without them (the prompt was
    /// still being read) it serves like a point between prompt chunks.
    pub fn complete(&self) -> bool {
        self.state.logits
    }

    /// Bytes on disk (the index aside, which is small).
    pub fn bytes(&self) -> u64 {
        self.state.bytes + self.points.iter().map(|p| p.bytes).sum::<u64>()
    }

    fn encode(&self, ctx: &str) -> Vec<u8> {
        let mut o = Vec::with_capacity(self.tokens.len() * 4 + ctx.len() + 512);
        o.extend_from_slice(layout().index_magic());
        let put = |o: &mut Vec<u8>, v: u64| o.extend_from_slice(&v.to_le_bytes());
        put(&mut o, ctx.len() as u64);
        o.extend_from_slice(ctx.as_bytes());
        for v in [self.id.build, self.id.nonce, self.id.id, self.used, self.continued, 1 + self.points.len() as u64] {
            put(&mut o, v);
        }
        for p in std::iter::once(&self.state).chain(&self.points) {
            for v in [p.part, p.pos as u64, p.bytes, p.sum, p.logits as u64] {
                put(&mut o, v);
            }
        }
        put(&mut o, self.tokens.len() as u64);
        for t in &self.tokens {
            o.extend_from_slice(&t.to_le_bytes());
        }
        let sum = xxh64(&o, 0);
        put(&mut o, sum);
        o
    }

    /// The conversation an index describes; an error for a damaged one or one of another model or build.
    fn decode(b: &[u8], ctx: &str) -> Result<Entry> {
        ensure!(b.len() >= 16 && &b[..8] == layout().index_magic(), "not an index of this version");
        let (body, sum) = b.split_at(b.len() - 8);
        ensure!(xxh64(body, 0) == u64::from_le_bytes(sum.try_into().unwrap()), "index checksum mismatch");
        let mut rest = &body[8..];
        let mut cut = |n: usize| -> Result<&[u8]> {
            ensure!(n <= rest.len(), "index cut short");
            let (a, b) = rest.split_at(n);
            rest = b;
            Ok(a)
        };
        let u = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
        let n = u(cut(8)?) as usize;
        ensure!(cut(n)? == ctx.as_bytes(), "index of another model or build");
        let id = ConvId { build: u(cut(8)?), nonce: u(cut(8)?), id: u(cut(8)?) };
        let (used, continued, parts) = (u(cut(8)?), u(cut(8)?), u(cut(8)?));
        ensure!((1..=64).contains(&parts), "index with {parts} parts");
        let mut all = vec![];
        for _ in 0..parts {
            all.push(Part { part: u(cut(8)?), pos: u(cut(8)?) as usize, bytes: u(cut(8)?), sum: u(cut(8)?), logits: u(cut(8)?) != 0 });
        }
        let n = u(cut(8)?) as usize;
        let tokens: Vec<u32> = cut(n.checked_mul(4).ok_or_else(|| anyhow!("index cut short"))?)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        ensure!(rest.is_empty(), "index with trailing bytes");
        let points = all.split_off(1);
        let state = all[0];
        ensure!(!tokens.is_empty() && state.part == 0 && state.pos == tokens.len() && points.iter().all(|p| p.part > 0 && p.pos <= tokens.len()), "index that contradicts itself");
        ensure!(points.iter().all(|p| p.logits && p.pos > 0), "invalid checkpoint");
        // Part numbers can have gaps (anchors and damaged points are omitted).
        ensure!(points.windows(2).all(|w| w[0].part < w[1].part && w[0].pos < w[1].pos), "unordered checkpoints");
        Ok(Entry { id, tokens, points, state, used, continued, unreadable: 0, refused: 0 })
    }
}

/// Why a saved conversation did not load, and how often that may happen in a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotLoaded {
    /// its state file could not be read: twice
    Unreadable,
    /// the files are sound, yet the engine did not take the state: five times
    Refused,
    /// nothing is wrong with it (no GPU memory, or no start in it for this prompt): any number of times
    NoFault,
}

// ---------------------------------------------------------------------------------------------------------------------
// a seat whose conversation could not be saved

/// What became of a conversation that should be saved.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kept {
    Saved,
    /// saving is off, or there is nothing worth saving
    Nothing,
    Failed,
    /// stopped before it was done: something more urgent came
    Stopped,
}

/// An idle conversation whose save failed keeps its seat and is tried again, a limited number of times.
#[derive(Clone, Copy, Debug, Default)]
pub struct SaveTries {
    failed: u32,
    next: Option<Instant>,
}

impl SaveTries {
    pub const MAX: u32 = 3;
    pub const PAUSE: Duration = Duration::from_secs(60);

    /// May the save be tried now?
    pub fn due(&self, now: Instant) -> bool {
        self.next.is_none_or(|t| now >= t)
    }
    /// Note a try. True = the seat can be freed (saved, nothing to save, or given up).
    pub fn note(&mut self, r: Kept, now: Instant) -> bool {
        if r == Kept::Stopped {
            return false;
        }
        if r == Kept::Failed && self.failed + 1 < Self::MAX {
            (self.failed, self.next) = (self.failed + 1, Some(now + Self::PAUSE));
            return false;
        }
        *self = Self::default();
        true
    }
}

/// When conversations that keep their seats are saved: once the whole server had no request for a while, each one once
/// until it is used again.
#[derive(Debug)]
pub struct IdleSaves {
    /// None: never
    after: Option<Duration>,
    /// the last time a request began or ended
    quiet: Instant,
    /// by seat: the use (`last_used`) its conversation was saved at
    done: HashMap<usize, u64>,
}

impl IdleSaves {
    pub fn new(after: Option<Duration>, now: Instant) -> Self {
        Self { after, quiet: now, done: HashMap::new() }
    }
    pub fn request(&mut self, now: Instant) {
        self.quiet = now;
    }
    /// The seat whose turn it is, out of those with a conversation (seat, last used): the one used last first.
    pub fn next(&self, seats: impl Iterator<Item = (usize, u64)>, now: Instant) -> Option<(usize, u64)> {
        if self.after.is_none_or(|a| now.saturating_duration_since(self.quiet) < a) {
            return None;
        }
        seats.filter(|(j, used)| self.done.get(j) != Some(used)).max_by_key(|s| s.1)
    }
    /// The saved copies are gone: every seat's turn comes again.
    pub fn forget(&mut self) {
        self.done.clear();
    }
    /// The save of a seat ended. One that was broken off is still to be done; one that failed is not tried again before
    /// its conversation goes on (or loses its seat, or the server stops).
    pub fn note(&mut self, (j, used): (usize, u64), r: Kept) {
        if r != Kept::Stopped {
            self.done.insert(j, used);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the pool

#[derive(Clone, Debug)]
pub struct PoolCfg {
    pub dir: PathBuf,
    pub limits: Limits,
    /// longest prompt start kept, tokens
    pub start_tokens: usize,
    /// conversations that keep their slots are saved once the server had no request for this long (None: never)
    pub idle_save: Option<Duration>,
}

/// State files written, no index yet: they count for nothing until `publish`, and the purge leaves them alone.
#[derive(Clone, Debug)]
pub struct Written {
    pub id: ConvId,
    pub parts: Vec<Part>,
    pub bytes: u64,
}

/// One state to write: tokens it covers, the engine's bytes, the next-token values.
pub struct Image<'a> {
    pub pos: usize,
    pub payload: &'a [u8],
    pub logits: Option<&'a [f32]>,
}

/// Work for the disk thread: what has to reach the disk before something older may go, off the engine's thread, where
/// other conversations would wait for it.
enum Job {
    /// a newer index in the place of the one at `path`
    Index { path: PathBuf, tmp: PathBuf, bytes: Vec<u8> },
    /// `new` (state files) with its index replaces the conversations `old`
    Replace { new: Vec<PathBuf>, index: PathBuf, old: Vec<ConvId> },
}

/// Flush a file or a folder. One that is gone needs none: what removed it judged the conversation itself.
fn flush(path: &Path) -> io::Result<()> {
    match File::open(path).and_then(|f| f.sync_all()) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Jobs given to the disk thread and not over yet.
#[derive(Default)]
struct Open(Mutex<usize>, Condvar);

impl Open {
    fn count(&self) -> std::sync::MutexGuard<'_, usize> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// One open job. However it ends (done, a panic, the thread gone with the queue), it no longer counts then.
struct Ticket(Arc<Open>);

impl Ticket {
    fn new(open: &Arc<Open>) -> Self {
        *open.count() += 1;
        Self(open.clone())
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        *self.0.count() -= 1;
        self.0.1.notify_all();
    }
}

/// The disk thread: jobs one after the other, in the order they were given.
///
/// The engine's thread never waits for it longer than `limit`, and not a second time before it has caught up (`stuck`):
/// a disk that hangs costs the saved conversations, not the server.
struct Disk {
    tx: Option<mpsc::Sender<(Job, Ticket)>>,
    open: Arc<Open>,
    thread: Option<std::thread::JoinHandle<()>>,
    limit: Duration,
    /// it did not answer within the limit and has not caught up since
    late: Cell<bool>,
    /// it is no more
    gone: Cell<bool>,
}

impl Disk {
    /// (every request waits that long when a disk hangs, once)
    const LIMIT: Duration = Duration::from_secs(10);

    fn new(dir: PathBuf, flush: Flush) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel::<(Job, Ticket)>();
        let thread = std::thread::Builder::new().name("chat-pool".into()).spawn(move || {
            for (job, _ticket) in rx {
                // what it was to remove stays: the purge finds it
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Self::run(&dir, job, &flush))).is_err() {
                    tracing::error!(event = "turns", action = "chat-pool", "a job of the chat pool's disk thread panicked; the older copy of a conversation may stay next to the newer one");
                }
            }
        })?;
        Ok(Self { tx: Some(tx), open: Default::default(), thread: Some(thread), limit: Self::LIMIT, late: Cell::new(false), gone: Cell::new(false) })
    }

    fn run(dir: &Path, job: Job, flush: &Flush) {
        match job {
            Job::Index { path, tmp, bytes } => {
                let _ = std::fs::remove_file(&tmp);
                let r = new_file(&tmp).and_then(|mut f| f.write_all(&bytes)).and_then(|_| flush(&tmp)).and_then(|_| {
                    // (the conversation may have gone in the meantime)
                    if path.exists() { std::fs::rename(&tmp, &path) } else { std::fs::remove_file(&tmp) }
                });
                if r.is_err() {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
            Job::Replace { new, index, old } => {
                let t = Instant::now();
                // (the folder for the names; Windows has no such call)
                let folder = cfg!(unix).then_some(dir);
                match new.iter().chain([&index]).map(|p| p.as_path()).chain(folder).try_for_each(flush) {
                    // the newer one was removed meanwhile (damaged, or its place was needed): the older one is the one left
                    Ok(()) if !index.exists() => tracing::info!(event = "turns", action = "chat-pool", kept = old.len(), "a newer copy of a conversation went before it was on the disk; the older one stays"),
                    Ok(()) => {
                        old.iter().for_each(|id| remove_files(dir, id));
                        tracing::info!(event = "turns", action = "chat-pool-flushed", replaced = old.len(), ms = t.elapsed().as_millis() as u64, "a newer copy of a conversation is on the disk; the older one is gone");
                    }
                    // both stay; the purge finds the older one
                    Err(e) => tracing::warn!(event = "turns", action = "chat-pool", error = %e, "a saved conversation could not be flushed to the disk; the older copy stays"),
                }
            }
        }
    }

    fn give(&self, job: Job) {
        let sent = self.tx.as_ref().is_some_and(|tx| tx.send((job, Ticket::new(&self.open))).is_ok());
        if !sent && !self.gone.replace(true) {
            tracing::error!(event = "turns", action = "chat-pool-off", "the chat pool's disk thread is gone; no conversation is saved or loaded any more in this run");
        }
    }

    fn busy(&self) -> bool {
        *self.open.count() > 0
    }

    /// Nothing may be asked of this disk now: the thread is gone, or it did not answer in time and has not caught up.
    fn stuck(&self) -> bool {
        if self.late.get() && !self.busy() {
            self.late.set(false);
            tracing::info!(event = "turns", action = "chat-pool-answers", "the chat pool's disk answers again; conversations are saved again");
        }
        self.late.get() || self.gone.get()
    }

    /// Wait until every job is over, until `until` or (None) for `limit`. False = some are not; at once for a disk that
    /// is late already.
    fn settle(&self, until: Option<Instant>) -> bool {
        if self.stuck() {
            return !self.busy();
        }
        let t = Instant::now();
        let end = until.unwrap_or(t + self.limit);
        let mut open = self.open.count();
        while *open > 0 {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                if until.is_none() {
                    self.late.set(true);
                    tracing::error!(event = "turns", action = "chat-pool-stuck", jobs = *open, ms = t.elapsed().as_millis() as u64, "the chat pool's disk does not answer; no conversation is saved or loaded until it does");
                }
                return false;
            }
            open = self.open.1.wait_timeout(open, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        true
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        drop(self.tx.take());
        // (a thread that hangs is left behind)
        if self.settle(None) {
            let _ = self.thread.take().map(|t| t.join());
        }
    }
}

/// How a file is flushed (a test looks on).
type Flush = Box<dyn Fn(&Path) -> io::Result<()> + Send>;

struct Found {
    file: String,
    name: Name,
    bytes: u64,
    modified: u64,
}

pub struct ChatPool {
    dir: PathBuf,
    ctx: String,
    build: u64,
    nonce: u64,
    next: u64,
    limits: Limits,
    start_tokens: usize,
    entries: Vec<Entry>,
    /// this build's prompt starts: (tokens, hash)
    starts: Vec<(u64, u64)>,
    /// prompt starts seen once in this run
    seen: HashSet<(u64, u64)>,
    /// files in use (the common start of their names)
    held: HashSet<String>,
    /// abandoned while the disk did not answer: their files stay, held, and go at the first purge after it does
    left: Vec<Written>,
    looked: Instant,
    /// the disk's free space (a test puts its own here)
    free: Box<dyn Fn(&Path) -> Option<u64> + Send>,
    disk: Disk,
    // (after `disk`: its thread ends before another server may have the folder)
    _lock: File,
}

fn now_s() -> u64 {
    secs(SystemTime::now())
}
fn secs(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}
fn gb(b: u64) -> f64 {
    (b as f64 / 1e7).round() / 1e2
}

fn random() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut b = [0u8; 8];
    if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_ok() {
        return u64::from_le_bytes(b);
    }
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
    h.finish()
}

impl ChatPool {
    /// Use folder `cfg.dir`, which must exist (it is never created: an encrypted container that is not mounted must not
    /// turn into a plain folder), and take what earlier runs of this model and build left there. An error = saving is
    /// off for this run.
    pub fn open(cfg: &PoolCfg, ctx: &str) -> Result<Self> {
        Self::open_with(cfg, ctx, random(), Box::new(crate::tier::free_bytes), Duration::from_secs(5))
    }

    fn open_with(cfg: &PoolCfg, ctx: &str, nonce: u64, free: Box<dyn Fn(&Path) -> Option<u64> + Send>, lock_wait: Duration) -> Result<Self> {
        let dir = &cfg.dir;
        ensure!(dir.is_absolute(), "the chat pool {} is not an absolute path", dir.display());
        ensure!(dir.is_dir(), "the chat pool folder {} does not exist (not mounted?)", dir.display());
        let mut o = File::options();
        o.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let lock = o.open(dir.join(LOCK_FILE)).map_err(|e| anyhow!("the chat pool {} cannot be written: {e}", dir.display()))?;
        // one server per folder: the purge of a second one could not know which conversations wait in the first
        let began = Instant::now();
        while let Err(e) = lock.try_lock() {
            if began.elapsed() >= lock_wait {
                bail!("the chat pool {} is in use by another server ({e})", dir.display());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        // the lock file may be old: a new file shows whether the folder takes writes
        let probe = dir.join(format!(".{}.{nonce:016x}.tmp", ConvId { build: 0, nonce, id: 0 }.index()));
        new_file(&probe).map_err(|e| anyhow!("the chat pool {} cannot be written: {e}", dir.display()))?;
        let _ = std::fs::remove_file(&probe);
        let mut p = Self {
            dir: dir.clone(),
            ctx: ctx.to_string(),
            build: xxh64(ctx.as_bytes(), 0),
            nonce,
            next: 1,
            limits: cfg.limits,
            start_tokens: cfg.start_tokens,
            entries: vec![],
            starts: vec![],
            seen: Default::default(),
            held: Default::default(),
            left: vec![],
            looked: Instant::now(),
            free,
            disk: Disk::new(dir.clone(), Box::new(flush))?,
            _lock: lock,
        };
        let (unusable, damaged) = p.scan()?;
        p.purge(0, false, "start")?;
        p.log_start(unusable, damaged);
        Ok(p)
    }

    /// The pool's files by name; everything that is not one of them, or not a plain file, is left out.
    fn list(&self) -> io::Result<Vec<Found>> {
        let mut v = vec![];
        for e in std::fs::read_dir(&self.dir)? {
            let e = e?;
            let Some(file) = e.file_name().to_str().map(str::to_string) else { continue };
            let Some(name) = parse_name(&file) else { continue };
            // (not followed if it is a link; a file that has just gone is no error)
            let Ok(m) = e.metadata() else { continue };
            if m.is_file() {
                v.push(Found { file, name, bytes: m.len(), modified: m.modified().map_or(0, secs) });
            }
        }
        v.sort_by(|a, b| a.file.cmp(&b.file));
        Ok(v)
    }

    /// Take in what this build can read. Returns how many conversations are not usable, and how many of those were damaged
    /// (and are gone).
    fn scan(&mut self) -> Result<(usize, usize)> {
        let found = self.list()?;
        let sizes: HashMap<&str, u64> = found.iter().map(|f| (f.file.as_str(), f.bytes)).collect();
        let (mut unusable, mut damaged) = (0, 0);
        for f in &found {
            match f.name {
                Name::Start { build, tokens, hash } if build == self.build => self.starts.push((tokens, hash)),
                Name::Index(id) if id.build != self.build => unusable += 1,
                Name::Index(id) => {
                    let b = match std::fs::read(self.dir.join(&f.file)) {
                        Ok(b) => b,
                        Err(e) => {
                            tracing::warn!(event = "turns", action = "chat-pool", error = %e, "the index of a saved conversation cannot be read; left where it is");
                            unusable += 1;
                            continue;
                        }
                    };
                    let e = Entry::decode(&b, &self.ctx).and_then(|mut e| {
                        ensure!(e.id == id, "index of another conversation");
                        let there = |p: &Part| sizes.get(id.part(p.part).as_str()) == Some(&p.bytes);
                        ensure!(there(&e.state), "its state file is missing or has the wrong size");
                        // (a rewind point less costs little)
                        e.points.retain(|p| {
                            if there(p) {
                                return true;
                            }
                            // A truncated part would otherwise outlive its removal from the next index.
                            let file = id.part(p.part);
                            if sizes.contains_key(file.as_str()) {
                                let _ = std::fs::remove_file(self.dir.join(file));
                            }
                            false
                        });
                        e.used = e.used.max(f.modified);
                        Ok(e)
                    });
                    match e {
                        Ok(e) => self.entries.push(e),
                        Err(_) => {
                            damaged += 1;
                            self.remove_conv(&id);
                        }
                    }
                }
                _ => {}
            }
        }
        self.entries.sort_by_key(|e| e.used);
        Ok((unusable + damaged, damaged))
    }

    fn log_start(&self, unusable: usize, damaged: usize) {
        let bytes: u64 = self.entries.iter().map(|e| e.bytes()).sum();
        tracing::info!(
            event = "turns",
            action = "chat-pool",
            dir = %self.dir.display(),
            kept = self.entries.len(),
            bytes,
            not_usable = unusable,
            damaged,
            prompt_starts = self.starts.len(),
            budget_gib = self.limits.budget as f64 / GIB as f64,
            "{} conversations kept from earlier runs ({:.2} GB), {} not usable",
            self.entries.len(),
            gb(bytes),
            unusable
        );
    }

    fn remove_conv(&self, id: &ConvId) {
        remove_files(&self.dir, id);
    }

    /// Is the disk thread at work? A write into a full pool would wait for it.
    pub fn flushing(&self) -> bool {
        self.disk.busy()
    }

    /// The disk did not answer for `Disk::LIMIT` and has not caught up since: nothing is written or loaded meanwhile.
    pub fn stuck(&self) -> bool {
        self.disk.stuck()
    }

    /// Wait for the disk thread, until `until` at most (None: `Disk::LIMIT`). False = it is not done; nothing is lost
    /// then, an older copy may stay next to a newer one.
    pub fn settle(&self, until: Option<Instant>) -> bool {
        self.disk.settle(until)
    }

    /// Remove what the rules say (`purge_plan`), making room for `incoming` bytes. False = they do not fit.
    fn purge(&mut self, incoming: u64, start: bool, when: &'static str) -> io::Result<bool> {
        self.looked = Instant::now();
        self.clear_left();
        let mut found = self.list()?;
        let free = (self.free)(&self.dir).unwrap_or(u64::MAX / 2);
        let tight = found.iter().map(|f| f.bytes).sum::<u64>() + incoming > self.limits.budget || (incoming > 0 && free < incoming + self.limits.min_free);
        if tight && self.disk.busy() {
            // older copies about to go must not cost other conversations their place
            if !self.settle(None) && incoming > 0 {
                return Ok(false); // (`make_room` refuses the write: nothing goes for it)
            }
            found = self.list()?;
        }
        // an index someone else removed: forget the conversation
        let there: HashSet<&str> = found.iter().map(|f| f.file.as_str()).collect();
        self.entries.retain(|e| there.contains(e.id.index().as_str()));
        self.starts.retain(|&(t, h)| there.contains(start_name(self.build, t, h).as_str()));
        // a conversation's files are one item, the index first
        let known: HashMap<ConvId, (u64, u64)> = self.entries.iter().map(|e| (e.id, (e.used, e.continued))).collect();
        let mut convs: HashMap<ConvId, usize> = HashMap::new();
        let mut items: Vec<(Item, Vec<&str>)> = vec![];
        for f in &found {
            let one = |what, build: u64, stem: &str| Item { what, build, own: build == self.build, bytes: f.bytes, used: f.modified, continued: 0, held: self.held.contains(stem) };
            match f.name {
                Name::Temp => items.push((one(What::Unfinished, 0, ""), vec![&f.file])),
                Name::Start { build, .. } => items.push((one(What::Start, build, &f.file), vec![&f.file])),
                Name::Index(id) | Name::Part(id, _) => {
                    let k = *convs.entry(id).or_insert_with(|| {
                        items.push((Item { bytes: 0, used: 0, ..one(What::Unfinished, id.build, &id.stem()) }, vec![]));
                        items.len() - 1
                    });
                    let (it, files) = &mut items[k];
                    it.bytes += f.bytes;
                    if matches!(f.name, Name::Index(_)) {
                        it.what = What::Chat;
                        files.insert(0, &f.file);
                    } else {
                        files.push(&f.file);
                    }
                    it.used = it.used.max(f.modified);
                    if let Some(&(used, continued)) = known.get(&id) {
                        (it.used, it.continued) = (used, continued);
                    }
                }
            }
        }
        let free = (self.free)(&self.dir).unwrap_or(u64::MAX / 2);
        let plain: Vec<Item> = items.iter().map(|i| i.0).collect();
        let sp = Space { now: now_s(), free, incoming, start };
        let plan = purge_plan(&plain, &sp, &self.limits);
        let mut done: HashMap<&'static str, (u64, u64)> = HashMap::new();
        let mut stuck = 0;
        for &(k, why) in &plan.remove {
            let (it, files) = &items[k];
            // (an index that cannot be removed keeps its states)
            let r = files.iter().try_for_each(|f| match std::fs::remove_file(self.dir.join(f)) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            });
            if r.is_err() {
                stuck += 1;
                continue;
            }
            let d = done
                .entry(match why {
                    Why::Leftover => "unfinished",
                    Why::OtherBuild => "other_build",
                    Why::Old => "old",
                    Why::StartsLimit => "starts_limit",
                    Why::Room => "room",
                })
                .or_default();
            *d = (d.0 + 1, d.1 + it.bytes);
        }
        if !plan.remove.is_empty() {
            let n = |k: &str| done.get(k).map_or(0, |d| d.0);
            let bytes: u64 = done.values().map(|d| d.1).sum();
            tracing::info!(event = "turns", action = "chat-pool-purge", when, unfinished = n("unfinished"), other_build = n("other_build"), old = n("old"), starts_limit = n("starts_limit"), for_room = n("room"), bytes, not_removed = stuck, "{} saved items removed ({:.2} GB)", done.values().map(|d| d.0).sum::<u64>(), gb(bytes));
            self.entries.retain(|e| self.dir.join(e.id.index()).exists());
            self.starts.retain(|&(t, h)| self.dir.join(start_name(self.build, t, h)).exists());
        }
        let fits = plan.fits && stuck == 0;
        if !fits && incoming > 0 {
            let other: u64 = plain.iter().enumerate().filter(|(k, i)| !i.own && i.what != What::Unfinished && !plan.remove.iter().any(|r| r.0 == *k)).map(|(_, i)| i.bytes).sum();
            tracing::warn!(event = "turns", action = "chat-pool-full", incoming, free_bytes = free, other_builds_bytes = other, "no room in the chat pool for {:.2} GB ({:.2} GB belong to other builds)", gb(incoming), gb(other));
        }
        Ok(fits)
    }

    /// No conversation runs: look for old files now and then.
    pub fn idle(&mut self) {
        if self.looked.elapsed() >= IDLE_PURGE && !self.flushing() {
            if let Err(e) = self.purge(0, false, "idle") {
                tracing::warn!(event = "turns", action = "chat-pool", error = %e, "the chat pool could not be looked through");
            }
        }
    }

    /// Room for `incoming` bytes about to be written (`start`: a prompt start); an error when they do not fit.
    /// `write` and `save_start` ask themselves: ask before, where making the bytes costs something.
    pub fn make_room(&mut self, incoming: u64, start: bool) -> Result<()> {
        const LATE: &str = "the chat pool's disk does not answer";
        ensure!(!self.stuck(), LATE);
        let fits = self.purge(incoming, start, "write")?;
        ensure!(!self.stuck(), LATE);
        ensure!(fits, "no room in the chat pool");
        Ok(())
    }

    // --- conversations

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Is exactly this conversation saved already (by itself, or as a rewind point of a longer one)? Then that copy
    /// counts as used now. A `complete` one is not covered by a copy without next-token values.
    pub fn has(&mut self, tokens: &[u32], complete: bool) -> bool {
        let covers = |e: &&mut Entry| e.tokens.starts_with(tokens) && ((e.tokens.len() == tokens.len() && (e.complete() || !complete)) || e.points.iter().any(|p| p.pos == tokens.len()));
        let stuck = self.disk.stuck();
        let Some(e) = self.entries.iter_mut().find(covers) else { return false };
        if stuck {
            return true; // as far as anybody knows; the disk is not asked now
        }
        let dir = &self.dir;
        let whole = std::iter::once(&e.state).chain(&e.points).all(|p| std::fs::metadata(dir.join(e.id.part(p.part))).is_ok_and(|m| m.len() == p.bytes));
        if !whole || !touch(&dir.join(e.id.index())) {
            return false;
        }
        e.used = now_s();
        true
    }

    /// Write the states of one conversation (the whole one first). They count for nothing until `publish`, and nothing
    /// removes them before `publish` or `abandon`. None: `stop` said so before the end, and nothing is left of them.
    pub fn write(&mut self, images: &[Image], stop: &dyn Fn() -> bool) -> Result<Option<Written>> {
        let size = |i: &Image| (HEADER + i.payload.len() + i.logits.map_or(0, |l| l.len() * 4)) as u64;
        let index = 4096 + images.first().map_or(0, |i| i.pos * 4) as u64;
        self.make_room(images.iter().map(size).sum::<u64>() + index, false)?;
        // a random number per run keeps the runs apart; should a file of that name exist all the same, another one
        let id = loop {
            let id = ConvId { build: self.build, nonce: self.nonce, id: self.next };
            self.next += 1;
            if !self.dir.join(id.index()).exists() && !self.dir.join(id.part(0)).exists() {
                break id;
            }
            self.nonce = random();
        };
        let mut w = Written { id, parts: vec![], bytes: 0 };
        for (part, i) in images.iter().enumerate() {
            let part = part as u64;
            match write_state(&self.dir.join(id.part(part)), [id.nonce, id.id, part], i.payload, i.logits, stop) {
                Ok(Some((bytes, sum))) => {
                    w.parts.push(Part { part, pos: i.pos, bytes, sum, logits: i.logits.is_some() });
                    w.bytes += bytes;
                }
                Ok(None) => {
                    self.abandon(&w);
                    return Ok(None);
                }
                Err(e) => {
                    self.abandon(&w);
                    return Err(e.into());
                }
            }
        }
        self.held.insert(id.stem());
        Ok(Some(w))
    }

    /// Remove states that were written but are not wanted. A disk that does not answer is not asked: they are removed
    /// later then, or by the next start (they have no index).
    pub fn abandon(&mut self, w: &Written) {
        if self.stuck() {
            self.held.insert(w.id.stem());
            self.left.push(w.clone());
            return;
        }
        for p in &w.parts {
            let _ = std::fs::remove_file(self.dir.join(w.id.part(p.part)));
        }
        self.held.remove(&w.id.stem());
    }

    /// The disk answers again: what was abandoned meanwhile goes.
    fn clear_left(&mut self) {
        if !self.left.is_empty() && !self.stuck() {
            for w in std::mem::take(&mut self.left) {
                self.abandon(&w);
            }
        }
    }

    /// Make written states a saved conversation: its index, then the older copies it replaces go. Points without
    /// next-token values (between prompt chunks) are dropped: no later prompt can start from them.
    pub fn publish(&mut self, w: Written, tokens: Vec<u32>) -> Result<()> {
        if self.stuck() {
            self.abandon(&w);
            bail!("the chat pool's disk does not answer");
        }
        let r = self.publish_inner(&w, tokens);
        if r.is_err() {
            self.abandon(&w);
        }
        self.held.remove(&w.id.stem());
        r
    }

    fn publish_inner(&mut self, w: &Written, tokens: Vec<u32>) -> Result<()> {
        let Some((&state, points)) = w.parts.split_first() else { bail!("nothing was written") };
        ensure!(!tokens.is_empty() && state.pos == tokens.len(), "the state is not the one of these tokens");
        for p in points.iter().filter(|p| !p.logits) {
            let _ = std::fs::remove_file(self.dir.join(w.id.part(p.part)));
        }
        // an older copy (the same conversation, shorter) is replaced (`replaces`); that it got longer means it was
        // continued
        let older = |o: &Entry| tokens.starts_with(&o.tokens);
        let continued = self.entries.iter().filter(|o| older(o)).map(|o| o.continued.max((o.tokens.len() < tokens.len()) as u64)).max().unwrap_or(0);
        let e = Entry { id: w.id, points: points.iter().filter(|p| p.logits).copied().collect(), state, used: now_s(), continued, unreadable: 0, refused: 0, tokens };
        self.write_index(&e)?;
        let old: Vec<ConvId> = self.entries.iter().filter(|o| replaces(&e.tokens, e.complete(), &o.tokens, o.complete())).map(|o| o.id).collect();
        self.entries.retain(|o| !old.contains(&o.id));
        if !old.is_empty() {
            // a power loss must not find the older copy gone and the newer one not there yet
            let new = std::iter::once(&e.state).chain(&e.points).map(|p| self.dir.join(e.id.part(p.part))).collect();
            self.disk.give(Job::Replace { new, index: self.dir.join(e.id.index()), old });
        }
        self.entries.push(e);
        Ok(())
    }

    /// Where an index goes, and its name until it is whole.
    fn index_paths(&self, e: &Entry) -> (PathBuf, PathBuf) {
        (self.dir.join(e.id.index()), self.dir.join(format!(".{}.{:016x}.tmp", e.id.index(), self.nonce)))
    }

    fn write_index(&self, e: &Entry) -> io::Result<()> {
        let (path, tmp) = self.index_paths(e);
        let _ = std::fs::remove_file(&tmp);
        let r = new_file(&tmp).and_then(|mut f| f.write_all(&e.encode(&self.ctx))).and_then(|_| std::fs::rename(&tmp, &path));
        if r.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        r
    }

    /// Take conversation `i` off the list to load it: until `loaded`, `not_loaded` or `discard` nothing removes it.
    pub fn take(&mut self, i: usize) -> Entry {
        let e = self.entries.remove(i);
        self.held.insert(e.id.stem());
        e
    }

    /// The whole state of a conversation (`point` None) or one of its points; its next-token values are there.
    pub fn read(&self, e: &Entry, point: Option<usize>) -> std::result::Result<StateFile, ReadFail> {
        let p = match point {
            Some(k) => e.points.get(k).ok_or_else(|| ReadFail::Bad("missing checkpoint metadata".into()))?,
            None => &e.state,
        };
        self.read_part(&e.id, p)
    }

    pub fn read_part(&self, id: &ConvId, p: &Part) -> std::result::Result<StateFile, ReadFail> {
        let f = read_state(&self.dir.join(id.part(p.part)), [id.nonce, id.id, p.part])?;
        if f.logits.is_some() != p.logits || f.buf.len() as u64 != p.bytes || u64::from_le_bytes(f.buf[HEADER - 8..HEADER].try_into().unwrap()) != p.sum {
            return Err(ReadFail::Bad("the file is not the one its index names".into()));
        }
        Ok(f)
    }

    /// A checkpoint used either immediately or on a later edit must carry usable next-token values.
    pub fn read_checkpoint(&self, e: &Entry, k: usize, vocab: usize) -> std::result::Result<StateFile, ReadFail> {
        let f = self.read(e, Some(k))?;
        if !f.logits.as_ref().is_some_and(|v| v.len() == vocab && v.iter().all(|x| x.is_finite())) {
            return Err(ReadFail::Bad("invalid checkpoint logits".into()));
        }
        Ok(f)
    }

    /// Recover checkpoints along the imported prefix, including the point just used for an edit.
    /// Walk backwards so scarce buffers go to the newest usable points and removals never shift
    /// pending indices. Later points still belong to the original branch on disk.
    pub fn restore_checkpoints<S>(
        &mut self,
        e: &mut Entry,
        end: usize,
        mut selected: Option<StateFile>,
        vocab: usize,
        free: &mut Vec<S>,
        mut load: impl FnMut(&[u8], &mut S) -> Result<usize>,
    ) -> Vec<(usize, S, Vec<f32>)> {
        let mut kept = Vec::new();
        for k in (0..e.points.partition_point(|p| p.pos <= end)).rev() {
            if free.is_empty() || kept.len() == super::turns_policy::CHECKPOINTS_PER_SLOT {
                break;
            }
            let pos = e.points[k].pos;
            let file = if pos == end { selected.take() } else { None };
            let mut f = match file.map_or_else(|| self.read_checkpoint(e, k, vocab), Ok) {
                Ok(f) => f,
                Err(x) => {
                    tracing::warn!(event = "turns", action = "point-skipped", tokens = pos, error = %x, "checkpoint unavailable");
                    if !matches!(x, ReadFail::Io(ref i) if i.kind() != io::ErrorKind::NotFound) {
                        self.drop_point(e, k);
                    }
                    continue;
                }
            };
            let Some(logits) = f.logits.take() else { continue };
            let Some(mut snap) = free.pop() else { break };
            match load(f.payload(), &mut snap) {
                Ok(at) if at == pos => kept.push((pos, snap, logits)),
                Ok(at) => {
                    free.push(snap);
                    tracing::warn!(event = "turns", action = "point-dropped", tokens = pos, at, "checkpoint contradicts its index");
                    self.drop_point(e, k);
                }
                Err(x) => {
                    // A device failure is not evidence of file damage.
                    free.push(snap);
                    tracing::warn!(event = "turns", action = "point-skipped", tokens = pos, error = %x, "checkpoint could not be restored");
                }
            }
        }
        kept.reverse();
        kept
    }

    /// The conversation is back on the GPU. It stays here until a newer copy of it is written.
    pub fn loaded(&mut self, mut e: Entry) {
        e.continued += 1;
        e.used = now_s();
        (e.unreadable, e.refused) = (0, 0);
        // (a request waits for this conversation: its index is written again behind its back)
        let (path, tmp) = self.index_paths(&e);
        touch(&path);
        self.disk.give(Job::Index { path, tmp, bytes: e.encode(&self.ctx) });
        self.held.remove(&e.id.stem());
        self.entries.push(e);
    }

    /// Loading failed: the conversation stays for another try, unless it had its tries (`NotLoaded`).
    pub fn not_loaded(&mut self, mut e: Entry, why: NotLoaded) {
        match why {
            NotLoaded::Unreadable => e.unreadable += 1,
            NotLoaded::Refused => e.refused += 1,
            NotLoaded::NoFault => {}
        }
        if e.unreadable >= 2 || e.refused >= 5 {
            tracing::warn!(event = "turns", action = "chat-pool-given-up", tokens = e.tokens.len(), unreadable = e.unreadable, refused = e.refused, "a saved conversation did not load time after time; it is removed");
            return self.discard(e);
        }
        self.held.remove(&e.id.stem());
        self.entries.push(e);
    }

    /// Rewind point `k` of a conversation that is being loaded does not come back: it goes, the conversation stays.
    pub fn drop_point(&mut self, e: &mut Entry, k: usize) {
        let p = e.points.remove(k);
        // (an index that still names it does no harm: the next start leaves the point out)
        // (and one the disk thread still has to write must not meet this one)
        if self.settle(None) {
            let _ = self.write_index(e);
        }
        let _ = std::fs::remove_file(self.dir.join(e.id.part(p.part)));
    }

    /// The state of this conversation is bad: all of it goes.
    pub fn discard(&mut self, e: Entry) {
        self.remove_conv(&e.id);
        self.held.remove(&e.id.stem());
    }

    /// The engine produced invalid numbers: none of this build's saved states may come back. The files of conversations
    /// that wait for a seat are their owner's to `abandon`. Returns (conversations, prompt starts) removed.
    pub fn wipe(&mut self) -> (usize, usize) {
        let n = (self.entries.len(), self.starts.len());
        self.settle(None);
        // by their files, not by the list: an older copy that could not be replaced must not come back either
        let mut ids: Vec<ConvId> = std::mem::take(&mut self.entries).iter().map(|e| e.id).collect();
        ids.extend(self.list().into_iter().flatten().filter_map(|f| match f.name {
            Name::Index(id) if id.build == self.build && !self.held.contains(&id.stem()) => Some(id),
            _ => None,
        }));
        for id in ids {
            self.remove_conv(&id);
        }
        for (t, h) in std::mem::take(&mut self.starts) {
            let _ = std::fs::remove_file(self.dir.join(start_name(self.build, t, h)));
        }
        self.seen.clear();
        n
    }

    // --- prompt starts

    /// The longest saved start of `key` with at least `cone` prompt tokens after it.
    pub fn find_start(&self, key: &[u32], cone: usize) -> Option<(usize, PathBuf)> {
        self.starts
            .iter()
            .filter(|&&(t, h)| t > 0 && (t as usize) < key.len() && key.len() - t as usize >= cone && token_hash(&key[..t as usize]) == h)
            .max_by_key(|s| s.0)
            .map(|&(t, h)| (t as usize, self.dir.join(start_name(self.build, t, h))))
    }

    /// Should the start `tokens` be written now? Yes the second time it is seen, or when it came from another
    /// conversation (`shared`).
    pub fn wants_start(&mut self, tokens: &[u32], shared: bool) -> bool {
        if tokens.is_empty() || tokens.len() > self.start_tokens || self.limits.starts == 0 || self.stuck() {
            return false;
        }
        let k = (tokens.len() as u64, token_hash(tokens));
        if self.starts.contains(&k) {
            return false;
        }
        if !shared && self.seen.len() >= SEEN_MAX && !self.seen.contains(&k) {
            self.seen.clear();
        }
        shared || !self.seen.insert(k)
    }

    pub fn save_start(&mut self, tokens: &[u32], payload: &[u8]) -> Result<u64> {
        let (t, h) = (tokens.len() as u64, token_hash(tokens));
        self.make_room((HEADER + payload.len()) as u64, true)?;
        let name = start_name(self.build, t, h);
        let tmp = self.dir.join(format!(".{name}.{:016x}.tmp", self.nonce));
        let _ = std::fs::remove_file(&tmp);
        let Some((bytes, _)) = write_state(&tmp, [t, h, u64::MAX], payload, None, &|| false)? else { bail!("stopped") };
        if let Err(e) = std::fs::rename(&tmp, self.dir.join(name)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        self.starts.push((t, h));
        Ok(bytes)
    }

    pub fn read_start(&self, path: &Path) -> std::result::Result<StateFile, ReadFail> {
        match path.file_name().and_then(|n| n.to_str()).and_then(parse_name) {
            Some(Name::Start { tokens, hash, .. }) => read_state(path, [tokens, hash, u64::MAX]),
            _ => Err(ReadFail::Bad("not a prompt start".into())),
        }
    }

    /// A prompt start about to be loaded is not removed until it is let go.
    pub fn hold_start(&mut self, path: &Path, hold: bool) {
        let Some(n) = path.file_name().and_then(|n| n.to_str()) else { return };
        if hold {
            self.held.insert(n.to_string());
        } else {
            self.held.remove(n);
            touch(path);
        }
    }

    /// A prompt start that did not load: off the disk, so the next sighting writes it again.
    pub fn retire_start(&mut self, path: &Path) {
        let _ = std::fs::remove_file(path);
        let dir = &self.dir;
        let build = self.build;
        self.starts.retain(|&(t, h)| dir.join(start_name(build, t, h)) != path);
    }
}

/// Delete a conversation's files, the index first: no reader ever sees an index without its states.
fn remove_files(dir: &Path, id: &ConvId) {
    let _ = std::fs::remove_file(dir.join(id.index()));
    let stem = format!("{}-", id.stem());
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if e.file_name().to_str().is_some_and(|n| n.starts_with(&stem) && matches!(parse_name(n), Some(Name::Part(..)))) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// The file counts as used now.
fn touch(path: &Path) -> bool {
    File::options().write(true).open(path).and_then(|f| f.set_modified(SystemTime::now())).is_ok()
}

#[cfg(test)]
mod tests;
