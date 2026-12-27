//! The engine abstraction and the single OS thread that runs it (GPU contexts are thread-bound).

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_new: usize,
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    /// EOS and friends. The worker enforces these and `max_new` too, so an engine may ignore them.
    pub stop_token_ids: Vec<u32>,
    /// logit penalty on hesitation tokens while the model is reasoning (None = off)
    pub hesitation: Option<Hesitation>,
    /// Fresh state per generation. Never stored with the prefix cache.
    pub thinking_budget: Option<ThinkingBudget>,
    /// images in the prompt, in order (their spans already expanded in the prompt ids)
    pub images: std::sync::Arc<Vec<crate::vision::ImageInput>>,
}

/// How `ThinkingBudget` closes an active thinking block when its token budget runs out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkingClosureMode {
    Hard,
    Ramp,
    Inject,
    #[default]
    Soft,
}

impl ThinkingClosureMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hard => "hard",
            Self::Ramp => "ramp",
            Self::Inject => "inject",
            Self::Soft => "soft",
        }
    }
}

impl std::fmt::Display for ThinkingClosureMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ThinkingClosureMode {
    type Err = &'static str;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "hard" => Ok(Self::Hard),
            "ramp" => Ok(Self::Ramp),
            "inject" => Ok(Self::Inject),
            "soft" => Ok(Self::Soft),
            _ => Err("expected one of: hard, ramp, inject, soft"),
        }
    }
}

/// Shared tokenizer-derived policy for soft-landing thinking budget closure.
#[derive(Clone, Debug)]
pub struct ThinkingClosePolicy {
    pub mode: ThinkingClosureMode,
    /// Logit bias added to `close` at the end of the ramp and throughout grace.
    pub max_bias: f32,
    pub ramp_frac: f32,
    pub grace_frac: f32,
    pub max_ramp_tokens: usize,
    pub max_grace_tokens: usize,
    /// Pre-tokenized wind-down phrase + `close`.
    pub wind_down: Arc<[u32]>,
    /// Pre-tokenized `"\n"` + `close`.
    pub hard_nl_close: Arc<[u32]>,
    /// Sorted, deduped vocab IDs ending in `\n\n` or `[.!?。！？]` + `\n`.
    pub strong_end_ids: Arc<[u32]>,
    /// Sorted, deduped vocab IDs ending in `\n`.
    pub ends_with_nl_ids: Arc<[u32]>,
    /// True if `wind_down[0]` is a pure-newline token so `start_drain` skips it when `last_tok` already ends in `\n`.
    pub wind_down_starts_nl: bool,
}

impl ThinkingClosePolicy {
    pub const DEFAULT_WIND_DOWN_TEXT: &str = "\n\nConsidering the limited time, I have to give the final answer now.\n";

    pub fn default_max_bias(mode: ThinkingClosureMode) -> f32 {
        match mode {
            ThinkingClosureMode::Ramp => 10.0,
            _ => 6.0,
        }
    }
}

fn sample_biased(sampler: &mut super::sample::Sampler, logits: &[f32], close: u32, bias: f32) -> u32 {
    if bias > 0.0 && bias.is_finite() {
        if let Some(&base) = logits.get(close as usize) {
            let mut biased = logits.to_vec();
            biased[close as usize] = base + bias;
            return sampler.sample(&biased);
        }
    }
    sampler.sample(logits)
}

/// Counts content tokens across all reasoning blocks in one assistant turn.
#[derive(Clone, Debug)]
pub struct ThinkingBudget {
    limit: usize,
    open: u32,
    close: u32,
    in_think: bool,
    think_tokens_used: usize,
    forced_closed: bool,
    policy: Option<Arc<ThinkingClosePolicy>>,
    grace_used: usize,
    last_tok: Option<u32>,
    draining: Option<(Arc<[u32]>, usize)>,
}

impl ThinkingBudget {
    pub fn new(limit: usize, enabled: bool, markers: Option<(u32, u32)>, prompt: &[u32]) -> Option<Self> {
        Self::new_with_policy(limit, enabled, markers, prompt, None)
    }

    pub fn new_with_policy(
        limit: usize,
        enabled: bool,
        markers: Option<(u32, u32)>,
        prompt: &[u32],
        policy: Option<Arc<ThinkingClosePolicy>>,
    ) -> Option<Self> {
        let (open, close) = markers?;
        (enabled && limit > 0).then_some(Self {
            limit,
            open,
            close,
            in_think: prompt.last() == Some(&open),
            think_tokens_used: 0,
            forced_closed: false,
            policy,
            grace_used: 0,
            last_tok: prompt.last().copied(),
            draining: None,
        })
    }

    /// True while emitting queued wind-down tokens before forcing `close`.
    pub fn is_draining(&self) -> bool {
        self.draining.is_some()
    }

    #[cfg(test)]
    pub(crate) fn state_snapshot(&self) -> (bool, usize, bool, usize) {
        (self.in_think, self.think_tokens_used, self.forced_closed, self.grace_used)
    }

    fn ramp_tokens(&self, policy: &ThinkingClosePolicy) -> usize {
        ((self.limit as f32 * policy.ramp_frac) as usize).min(policy.max_ramp_tokens).min(self.limit)
    }

    fn grace_tokens(&self, policy: &ThinkingClosePolicy) -> usize {
        ((self.limit as f32 * policy.grace_frac) as usize).min(policy.max_grace_tokens)
    }

    fn start_drain(&mut self, queue: Arc<[u32]>, skip_leading_nl: bool) -> u32 {
        let mut pos = 0;
        if skip_leading_nl
            && queue.len() > 1
            && self.last_tok.is_some_and(|t| {
                self.policy.as_ref().is_some_and(|p| p.ends_with_nl_ids.binary_search(&t).is_ok())
            })
        {
            pos = 1;
        }
        self.draining = Some((queue, pos));
        self.pop_drain()
    }

    fn pop_drain(&mut self) -> u32 {
        let (queue, pos) = self.draining.as_mut().expect("draining");
        let tok = queue.get(*pos).copied().unwrap_or(self.close);
        *pos += 1;
        self.last_tok = Some(tok);
        if *pos >= queue.len() {
            self.draining = None;
            self.in_think = false;
            self.forced_closed = true;
        }
        tok
    }

    /// Sample the next token while enforcing the thinking budget and soft-landing closure policy.
    pub fn sample(&mut self, sampler: &mut super::sample::Sampler, logits: &[f32]) -> u32 {
        // 1. Continue draining an active wind-down sequence without incrementing `think_tokens_used`.
        if self.draining.is_some() {
            return self.pop_drain();
        }
        // 2. After a forced close, never reopen a thinking block.
        if self.forced_closed {
            let mut masked = logits.to_vec();
            if let Some(l) = masked.get_mut(self.open as usize) {
                *l = f32::NEG_INFINITY;
            }
            let token = sampler.sample(&masked);
            // Even a degenerate distribution must not reopen the block.
            let token = if token == self.open { self.close } else { token };
            self.last_tok = Some(token);
            return token;
        }
        // 3. Outside a thinking block: sample normally and watch for reopening.
        if !self.in_think {
            let token = sampler.sample(logits);
            if token == self.open {
                self.in_think = true;
            }
            self.last_tok = Some(token);
            return token;
        }
        // 4. Inside a thinking block at or past budget: apply closure policy.
        if self.think_tokens_used >= self.limit {
            let Some(policy) = self.policy.clone() else {
                self.in_think = false;
                self.forced_closed = true;
                self.last_tok = Some(self.close);
                return self.close;
            };
            if matches!(policy.mode, ThinkingClosureMode::Hard) || self.limit < 64 {
                self.in_think = false;
                self.forced_closed = true;
                self.last_tok = Some(self.close);
                return self.close;
            }
            if matches!(policy.mode, ThinkingClosureMode::Inject) {
                return self.start_drain(policy.wind_down.clone(), policy.wind_down_starts_nl);
            }
            // Ramp | Soft
            let (queue, skip_nl) = match policy.mode {
                ThinkingClosureMode::Soft => (policy.wind_down.clone(), policy.wind_down_starts_nl),
                ThinkingClosureMode::Ramp => (policy.hard_nl_close.clone(), false),
                ThinkingClosureMode::Hard | ThinkingClosureMode::Inject => unreachable!(),
            };
            let grace_limit = self.grace_tokens(&policy);
            let at_strong_end = self.last_tok.is_some_and(|t| policy.strong_end_ids.binary_search(&t).is_ok());
            if self.grace_used >= grace_limit || at_strong_end {
                return self.start_drain(queue, skip_nl);
            }
            self.grace_used += 1;
            let token = sample_biased(sampler, logits, self.close, policy.max_bias);
            self.last_tok = Some(token);
            if token == self.close {
                // Natural close during grace: keep `forced_closed == false`.
                self.in_think = false;
            }
            return token;
        }
        // 5. Inside ramp window [limit - ramp_tokens, limit) for Ramp | Soft.
        if let Some(policy) = self.policy.as_ref() {
            if self.limit >= 64 && matches!(policy.mode, ThinkingClosureMode::Ramp | ThinkingClosureMode::Soft) {
                let ramp_tokens = self.ramp_tokens(policy);
                let ramp_start = self.limit - ramp_tokens;
                if ramp_tokens > 0 && self.think_tokens_used >= ramp_start {
                    let progress = ((self.think_tokens_used - ramp_start + 1) as f32 / ramp_tokens as f32).clamp(0.0, 1.0);
                    let token = sample_biased(sampler, logits, self.close, policy.max_bias * progress);
                    if token == self.open {
                        self.in_think = true;
                    } else if token == self.close {
                        self.in_think = false;
                    } else {
                        self.think_tokens_used += 1;
                    }
                    self.last_tok = Some(token);
                    return token;
                }
            }
        }
        // 6. Normal thinking before ramp (zero copy).
        let token = sampler.sample(logits);
        if token == self.open {
            self.in_think = true;
        } else if token == self.close {
            self.in_think = false;
        } else {
            self.think_tokens_used += 1;
        }
        self.last_tok = Some(token);
        token
    }
}

/// Subtract `lambda` from the logits of `ids` until `close` (`</think>`) is generated.
#[derive(Debug, Clone)]
pub struct Hesitation {
    pub lambda: f32,
    pub ids: std::sync::Arc<Vec<u32>>,
    pub close: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    Cancelled,
}

/// What an engine knows about its last `generate` call. Unset timings fall back to the worker's wall clock
/// (prefill = until the first token, decode = the rest).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenStats {
    pub prefill: Option<Duration>,
    pub decode: Option<Duration>,
    /// prompt tokens served from a KV/prefix cache
    pub cached_prompt_tokens: usize,
}

pub trait Engine: Send {
    /// Generate after `prompt`. Call `emit(token)` per generated token; stop early when it returns false.
    fn generate(&mut self, prompt: &[u32], p: &GenParams, emit: &mut dyn FnMut(u32) -> bool) -> Result<Finish>;
    /// `generate`, also reporting the prompt tokens a KV/prefix cache served: `cached(n)` at most once, before the
    /// first `emit`, and as soon as the engine has decided what to reuse (before the prompt is read): the client's
    /// first event (and the API's usage: `prompt_cache_hit_tokens`, `cached_tokens`, ...) waits for it. The default
    /// reports 0 at once.
    fn generate_reporting(&mut self, prompt: &[u32], p: &GenParams, cached: &mut dyn FnMut(usize), emit: &mut dyn FnMut(u32) -> bool) -> Result<Finish> {
        // report 0 at once: the client's first event is not held back while the prompt is read
        cached(0);
        self.generate(prompt, p, emit)
    }
    /// Timings/cache stats of the last `generate` call.
    fn last_stats(&self) -> GenStats {
        GenStats::default()
    }
    /// Called on the engine thread while no job is queued: one short slice of background work (a few ms at most, so a
    /// new job waits no longer). Returns true when more work is waiting (the next slice follows at once).
    fn idle(&mut self) -> bool {
        false
    }
    /// True once the engine entered an unrecoverable poisoned state (e.g. a mid-step GPU/CPU handoff failure):
    /// the engine thread fails active/queued requests and exits immediately without calling `idle()` again so
    /// the server exits non-zero and a supervisor can restart it cleanly.
    fn is_fatal(&self) -> bool {
        false
    }
}

/// How long the engine thread waits for a job before giving `Engine::idle` a slice.
const IDLE_TICK: Duration = Duration::from_millis(200);

/// An engine that runs many sequences at once (continuous batching). The worker thread admits queued requests while
/// `has_room`, then calls `step` in a loop; each step advances every running sequence (prefill chunks and/or one
/// decoded token) and returns the tokens it produced. The worker enforces stop tokens, `max_new` and disconnects,
/// and calls `finish` when a sequence ends.
pub trait BatchEngine: Send {
    /// Can another sequence start now?
    fn has_room(&self) -> bool;
    /// Start sequence `id` after `prompt` (its prefill may run over the following steps).
    fn start(&mut self, id: u64, prompt: &[u32], p: &GenParams) -> Result<()>;
    /// Advance every running sequence by one step: (id, token) for each token produced.
    fn step(&mut self) -> Result<Vec<(u64, u32)>>;
    /// Sequence `id` is done (stop, length, cancelled or failed): free its slot.
    fn finish(&mut self, id: u64);
    /// Prompt tokens of sequence `id` served from a cache (known after `start`; sent to the client and logged).
    fn cached_prompt_tokens(&self, _id: u64) -> usize {
        0
    }
    /// Is `cached_prompt_tokens` settled? False while a started sequence waits for a place: the worker asks again after
    /// each step and reports it then, before its first token.
    fn cache_known(&self, _id: u64) -> bool {
        true
    }
    /// Sequences the engine ended on its own since the last call (for example at the context limit), with why.
    fn take_ended(&mut self) -> Vec<(u64, Finish)> {
        Vec::new()
    }
    /// Sequences that failed on their own since the last call (the others keep running), with the error.
    fn take_failed(&mut self) -> Vec<(u64, String)> {
        Vec::new()
    }
    /// Called on the engine thread while no sequence runs and none is queued, like `Engine::idle`: one short slice of
    /// background work. Returns true when more work is waiting (the next slice follows at once).
    fn idle(&mut self) -> bool {
        false
    }
    /// Before the first job: `calls` says when long background work has to make way.
    fn attach(&mut self, _calls: Calls) {}
    /// The server is about to exit (`EngineHandle::stop`). Every sequence has been finished and none starts any more:
    /// save what should outlive the process, until `until` at most.
    fn stop(&mut self, _until: Instant) {}
    /// True once the engine entered an unrecoverable poisoned state (e.g. a mid-step GPU/CPU handoff failure):
    /// the engine thread fails all active/queued requests and exits immediately without running `idle()` or
    /// `stop()` so the server exits non-zero and a supervisor can restart it cleanly.
    fn is_fatal(&self) -> bool {
        false
    }
}

/// Engine thread -> request handler.
#[derive(Debug)]
pub enum Event {
    /// The prompt is processed; `cached_prompt_tokens` of it came from a cache. Sent at most once, before any token.
    Prefilled { cached_prompt_tokens: usize },
    Token(u32),
    Done { finish: Finish },
    Error(String),
    /// the server is stopping: the request was cut off or never started, and can be sent again
    Stopping,
}

/// Aborts the process if the engine thread panics. The HTTP side would otherwise keep running with no engine: every
/// request fails ("engine thread is gone") while /health still answers ok, so an external supervisor
/// never restarts it and the model's RAM and GPUs stay held. Exiting lets the supervisor start a fresh server.
struct AbortOnPanic;

impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("dsx: the engine thread panicked; aborting so a supervisor can restart the server");
            std::process::abort();
        }
    }
}

struct Job {
    id: String,
    prompt: Vec<u32>,
    params: GenParams,
    tx: mpsc::UnboundedSender<Event>,
    queued: Instant,
}

/// A planned stop: asked for once (`until` set), reported once.
#[derive(Default)]
struct Stop {
    until: OnceLock<Instant>,
    done: (Mutex<bool>, Condvar),
}

impl Stop {
    fn asked(&self) -> bool {
        self.until.get().is_some()
    }

    /// On the engine thread, nothing running any more: the jobs not started are told, then the engine may save.
    fn finish(&self, waiting: impl Iterator<Item = Job>, pending: &AtomicUsize, save: impl FnOnce(Instant)) {
        for j in waiting {
            let _ = j.tx.send(Event::Stopping);
            pending.fetch_sub(1, Ordering::SeqCst);
        }
        save(*self.until.get().expect("a stop was asked for"));
        *self.done.0.lock().unwrap() = true;
        self.done.1.notify_all();
    }
}

/// What long background work on the engine's thread looks at, to make way: requests and a planned stop.
#[derive(Clone, Default)]
pub struct Calls {
    pending: Arc<AtomicUsize>,
    stop: Arc<Stop>,
}

impl Calls {
    /// A planned stop was asked for: whatever is not done, `BatchEngine::stop` does with its time limit.
    pub fn stop(&self) -> bool {
        self.stop.asked()
    }

    /// For work in `BatchEngine::idle`: a request arrived, or the server stops.
    pub fn any(&self) -> bool {
        self.stop() || self.pending.load(Ordering::SeqCst) > 0
    }

    /// `items` one after the other until there is a call: only a stop counts, or with `idle` a request too.
    pub fn until<T>(&self, idle: bool, items: Vec<T>) -> impl Iterator<Item = T> + use<T> {
        let calls = self.clone();
        items.into_iter().take_while(move |_| !if idle { calls.any() } else { calls.stop() })
    }
}

/// Terminal unrecoverable engine failure (e.g. poisoned GPU/CPU handoff): latched once and broadcast to the server.
struct Fatal {
    tx: tokio::sync::watch::Sender<Option<String>>,
    rx: tokio::sync::watch::Receiver<Option<String>>,
}

impl Default for Fatal {
    fn default() -> Self {
        let (tx, rx) = tokio::sync::watch::channel(None);
        Self { tx, rx }
    }
}

impl Fatal {
    fn trip(&self, reason: String) {
        let _ = self.tx.send_if_modified(|cur| {
            if cur.is_some() {
                false
            } else {
                *cur = Some(reason);
                true
            }
        });
    }

    fn is_tripped(&self) -> bool {
        self.rx.borrow().is_some()
    }

    fn reason(&self) -> Option<String> {
        self.rx.borrow().clone()
    }

    async fn wait(&self) -> String {
        let mut rx = self.rx.clone();
        loop {
            if let Some(r) = rx.borrow_and_update().clone() {
                return r;
            }
            if rx.changed().await.is_err() {
                return "engine thread exited".into();
            }
        }
    }
}

/// Cloneable handle to the engine thread: a FIFO of jobs, one at a time.
#[derive(Clone)]
pub struct EngineHandle {
    tx: std_mpsc::Sender<Job>,
    pending: Arc<AtomicUsize>,
    stop: Arc<Stop>,
    fatal: Arc<Fatal>,
}

impl EngineHandle {
    /// Construct the engine on a dedicated thread (`make` runs there) and start serving jobs.
    pub fn spawn(make: impl FnOnce() -> Result<Box<dyn Engine>> + Send + 'static) -> Result<Self> {
        let (tx, rx) = std_mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = std_mpsc::channel::<Result<()>>();
        let pending = Arc::new(AtomicUsize::new(0));
        let pend = pending.clone();
        let stop = Arc::new(Stop::default());
        let stopped = stop.clone();
        let fatal = Arc::new(Fatal::default());
        let fatal_w = fatal.clone();
        std::thread::Builder::new()
            .name("dsx-engine".into())
            .spawn(move || {
                let mut engine = match make() {
                    Ok(e) => {
                        let _ = ready_tx.send(Ok(()));
                        e
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _guard = AbortOnPanic;
                let mut more = false;
                loop {
                    if stopped.asked() {
                        stopped.finish(rx.try_iter(), &pend, |_| {});
                        std::mem::forget(engine); // the process is about to end, as without a planned stop
                        break;
                    }
                    match rx.recv_timeout(if more { Duration::from_millis(1) } else { IDLE_TICK }) {
                        Ok(job) => {
                            let err = run_job(engine.as_mut(), job, &stopped);
                            pend.fetch_sub(1, Ordering::SeqCst);
                            if engine.is_fatal() {
                                let reason = err.unwrap_or_else(|| "engine entered fatal poisoned state".into());
                                tracing::error!(reason = %reason, "engine entered fatal state; failing queued requests and stopping engine loop");
                                fatal_w.trip(reason.clone());
                                for j in rx.try_iter() {
                                    let _ = j.tx.send(Event::Error(reason.clone()));
                                    pend.fetch_sub(1, Ordering::SeqCst);
                                }
                                *stopped.done.0.lock().unwrap() = true;
                                stopped.done.1.notify_all();
                                std::mem::forget(engine);
                                break;
                            }
                            more = false;
                        }
                        Err(std_mpsc::RecvTimeoutError::Timeout) => {
                            more = engine.idle();
                            if engine.is_fatal() {
                                let reason = "engine entered fatal poisoned state during idle".to_string();
                                tracing::error!(reason = %reason, "engine entered fatal state during idle; stopping engine loop");
                                fatal_w.trip(reason.clone());
                                for j in rx.try_iter() {
                                    let _ = j.tx.send(Event::Error(reason.clone()));
                                    pend.fetch_sub(1, Ordering::SeqCst);
                                }
                                *stopped.done.0.lock().unwrap() = true;
                                stopped.done.1.notify_all();
                                std::mem::forget(engine);
                                break;
                            }
                        }
                        Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })?;
        ready_rx.recv().context("engine thread died during construction")??;
        Ok(Self { tx, pending, stop, fatal })
    }

    /// Construct a batched engine on a dedicated thread and serve jobs concurrently (continuous batching).
    pub fn spawn_batch(make: impl FnOnce() -> Result<Box<dyn BatchEngine>> + Send + 'static) -> Result<Self> {
        let (tx, rx) = std_mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = std_mpsc::channel::<Result<()>>();
        let pending = Arc::new(AtomicUsize::new(0));
        let pend = pending.clone();
        let stop = Arc::new(Stop::default());
        let stopped = stop.clone();
        let fatal = Arc::new(Fatal::default());
        let fatal_w = fatal.clone();
        std::thread::Builder::new()
            .name("dsx-engine".into())
            .spawn(move || {
                let engine = match make() {
                    Ok(e) => {
                        let _ = ready_tx.send(Ok(()));
                        e
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _guard = AbortOnPanic;
                run_batch(engine, rx, pend, stopped, fatal_w);
            })?;
        ready_rx.recv().context("engine thread died during construction")??;
        Ok(Self { tx, pending, stop, fatal })
    }

    /// Queue a generation; tokens and the final event arrive on the returned channel.
    /// Dropping the receiver cancels the job (queued or running).
    /// An error once the engine stops or enters a fatal state.
    pub fn submit(&self, id: String, prompt: Vec<u32>, params: GenParams) -> Result<mpsc::UnboundedReceiver<Event>> {
        if let Some(reason) = self.fatal_reason() {
            anyhow::bail!("engine fatal: {reason}");
        }
        anyhow::ensure!(!self.stopping(), "the engine is stopping");
        let (tx, rx) = mpsc::unbounded_channel();
        let ahead = self.pending.fetch_add(1, Ordering::SeqCst);
        tracing::info!(%id, prompt_tokens = prompt.len(), max_new = params.max_new, queue_position = ahead, "queued");
        let job = Job { id, prompt, params, tx, queued: Instant::now() };
        if self.tx.send(job).is_err() {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            anyhow::bail!("engine thread is gone");
        }
        Ok(rx)
    }

    /// A planned stop, for a process that exits afterwards: the engine ends its current step, every request gets
    /// `Event::Stopping`, and the engine saves what should outlive the process (`BatchEngine::stop`). Blocks until that
    /// is done, or until `limit` and a second have passed (false).
    pub fn stop(&self, limit: Duration) -> bool {
        if self.is_fatal() {
            return false;
        }
        let until = *self.stop.until.get_or_init(|| Instant::now() + limit);
        let end = until + Duration::from_secs(1);
        let mut done = self.stop.done.0.lock().unwrap();
        while !*done {
            if self.is_fatal() {
                return false;
            }
            let Some(left) = end.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) else { return false };
            done = self.stop.done.1.wait_timeout(done, left).unwrap().0;
        }
        !self.is_fatal()
    }

    /// Was a stop asked for? No request is taken any more.
    pub fn stopping(&self) -> bool {
        self.stop.asked()
    }

    /// True if the engine entered a fatal poisoned state and shut down its worker loop.
    pub fn is_fatal(&self) -> bool {
        self.fatal.is_tripped()
    }

    /// Fatal shutdown reason, if the engine entered a fatal poisoned state.
    pub fn fatal_reason(&self) -> Option<String> {
        self.fatal.reason()
    }

    /// Resolves once the engine enters a fatal poisoned state (used by `dsx-server` to flush
    /// error responses and exit non-zero for supervisor restart).
    pub async fn wait_fatal(&self) -> String {
        self.fatal.wait().await
    }

    /// Jobs queued or running.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::SeqCst)
    }
}

fn run_job(engine: &mut dyn Engine, job: Job, stop: &Stop) -> Option<String> {
    let Job { id, prompt, params, tx, queued } = job;
    if tx.is_closed() {
        tracing::info!(%id, "cancelled while queued");
        return None;
    }
    let wait = queued.elapsed();
    let t0 = Instant::now();
    let mut first: Option<Instant> = None;
    let mut generated = 0usize;
    let (mut hit_stop, mut hit_len, mut gone, mut cut) = (false, false, false, false);
    let ptx = tx.clone();
    let mut cached = |n: usize| {
        let _ = ptx.send(Event::Prefilled { cached_prompt_tokens: n });
    };
    let r = {
        let mut emit = |tok: u32| -> bool {
            if hit_stop || hit_len || gone || cut {
                return false;
            }
            if stop.asked() {
                cut = true;
                return false;
            }
            first.get_or_insert_with(Instant::now);
            if params.stop_token_ids.contains(&tok) {
                hit_stop = true;
                return false;
            }
            generated += 1;
            if tx.send(Event::Token(tok)).is_err() {
                gone = true;
                return false;
            }
            if generated >= params.max_new {
                hit_len = true;
                return false;
            }
            true
        };
        if params.max_new == 0 { Ok(Finish::Length) } else { engine.generate_reporting(&prompt, &params, &mut cached, &mut emit) }
    };
    let total = t0.elapsed();
    // a failed generate leaves the previous request's stats behind: log wall-clock timings instead
    let st = if r.is_ok() { engine.last_stats() } else { GenStats::default() };
    let ttft = first.map(|f| f - t0).unwrap_or(total);
    let prefill = st.prefill.unwrap_or(ttft);
    let decode = st.decode.unwrap_or(total.saturating_sub(ttft));
    let (finish, err_msg) = match r {
        Ok(f) => {
            // the worker's own stop/length/disconnect checks win over what the engine says
            let f = if hit_stop { Finish::Stop } else if hit_len { Finish::Length } else if gone || cut { Finish::Cancelled } else { f };
            let _ = tx.send(if cut { Event::Stopping } else { Event::Done { finish: f } });
            (format!("{f:?}"), None)
        }
        Err(e) => {
            let msg = format!("{e:#}");
            tracing::error!(%id, "engine error: {msg}");
            let _ = tx.send(Event::Error(msg.clone()));
            ("Error".into(), Some(msg))
        }
    };
    let decode_tps = if generated > 1 { (generated - 1) as f64 / decode.as_secs_f64().max(1e-9) } else { 0.0 };
    tracing::info!(
        %id,
        prompt_tokens = prompt.len(),
        cached_prompt_tokens = st.cached_prompt_tokens,
        generated,
        queue_ms = wait.as_millis() as u64,
        prefill_ms = prefill.as_millis() as u64,
        decode_ms = decode.as_millis() as u64,
        prefill_tps = format!("{:.1}", (prompt.len() - st.cached_prompt_tokens.min(prompt.len())) as f64 / prefill.as_secs_f64().max(1e-9)),
        decode_tps = format!("{decode_tps:.2}"),
        finish,
        "done"
    );
    err_msg
}

struct Running {
    job_id: String,
    prompt_tokens: usize,
    params: GenParams,
    tx: mpsc::UnboundedSender<Event>,
    queued: Instant,
    started: Instant,
    first: Option<Instant>,
    generated: usize,
    /// `Event::Prefilled` was sent
    reported: bool,
}

/// Tell sequence `id`'s client once how much of its prompt came from a cache, as soon as the engine knows.
fn report_cached(engine: &dyn BatchEngine, running: &mut std::collections::HashMap<u64, Running>, id: u64) {
    if let Some(r) = running.get_mut(&id).filter(|r| !r.reported && engine.cache_known(id)) {
        r.reported = true;
        let _ = r.tx.send(Event::Prefilled { cached_prompt_tokens: engine.cached_prompt_tokens(id) });
    }
}

/// The batched engine thread: admit, step, route tokens, end sequences.
fn run_batch(
    mut engine: Box<dyn BatchEngine>,
    rx: std_mpsc::Receiver<Job>,
    pend: Arc<AtomicUsize>,
    stop: Arc<Stop>,
    fatal: Arc<Fatal>,
) {
    engine.attach(Calls { pending: pend.clone(), stop: stop.clone() });
    let mut queue: std::collections::VecDeque<Job> = Default::default();
    let mut running: std::collections::HashMap<u64, Running> = Default::default();
    let mut next_id = 1u64;
    let done = |engine: &mut dyn BatchEngine, running: &mut std::collections::HashMap<u64, Running>, id: u64, f: Option<Finish>, err: Option<String>| {
        // read before `finish`, which may drop the sequence's record
        let cached = engine.cached_prompt_tokens(id);
        engine.finish(id);
        pend.fetch_sub(1, Ordering::SeqCst);
        if let Some(r) = running.remove(&id) {
            let total = r.started.elapsed();
            let ttft = r.first.map(|t| t - r.started).unwrap_or(total);
            let fin = match (&f, &err) {
                (_, Some(e)) => {
                    let _ = r.tx.send(Event::Error(e.clone()));
                    "Error".to_string()
                }
                (Some(f), None) => {
                    let _ = r.tx.send(Event::Done { finish: *f });
                    format!("{f:?}")
                }
                _ => "?".into(),
            };
            let decode = total.saturating_sub(ttft);
            let tps = if r.generated > 1 { (r.generated - 1) as f64 / decode.as_secs_f64().max(1e-9) } else { 0.0 };
            tracing::info!(id = %r.job_id, prompt_tokens = r.prompt_tokens, cached_prompt_tokens = cached.min(r.prompt_tokens), generated = r.generated,
                queue_ms = (r.started - r.queued).as_millis() as u64, prefill_ms = ttft.as_millis() as u64, decode_ms = decode.as_millis() as u64,
                decode_tps = format!("{tps:.2}"), finish = fin, running = running.len(), "done");
        }
    };
    let terminate_fatal = |mut engine: Box<dyn BatchEngine>,
                           running: &mut std::collections::HashMap<u64, Running>,
                           queue: &mut std::collections::VecDeque<Job>,
                           reason: String| {
        tracing::error!(reason = %reason, "batch engine entered fatal state; failing active and queued requests and stopping engine loop");
        let ids: Vec<u64> = running.keys().copied().collect();
        for id in ids {
            done(engine.as_mut(), running, id, None, Some(reason.clone()));
        }
        fatal.trip(reason.clone());
        for j in queue.drain(..).chain(rx.try_iter()) {
            let _ = j.tx.send(Event::Error(reason.clone()));
            pend.fetch_sub(1, Ordering::SeqCst);
        }
        *stop.done.0.lock().unwrap() = true;
        stop.done.1.notify_all();
        // Do not run destructors against abandoned GPU1 / worker waits; the server exits non-zero.
        std::mem::forget(engine);
    };
    let mut more = false;
    loop {
        // a planned stop, between two steps: the replies in progress end here
        if stop.asked() {
            for id in running.keys().copied().collect::<Vec<_>>() {
                let _ = running[&id].tx.send(Event::Stopping);
                done(engine.as_mut(), &mut running, id, Some(Finish::Cancelled), None);
            }
            stop.finish(queue.drain(..).chain(rx.try_iter()), &pend, |until| engine.stop(until));
            std::mem::forget(engine); // the process is about to end, as without a planned stop
            return;
        }
        // intake: wait when there is nothing to do, giving the engine's idle work a slice now and then
        if running.is_empty() && queue.is_empty() {
            match rx.recv_timeout(if more { Duration::from_millis(1) } else { IDLE_TICK }) {
                Ok(j) => {
                    queue.push_back(j);
                    more = false;
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => {
                    more = engine.idle();
                    if engine.is_fatal() {
                        terminate_fatal(engine, &mut running, &mut queue, "batch engine entered fatal poisoned state during idle".into());
                        return;
                    }
                    continue;
                }
                Err(std_mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
        while let Ok(j) = rx.try_recv() {
            queue.push_back(j);
        }
        // admit
        while engine.has_room() {
            let Some(j) = queue.pop_front() else { break };
            if j.tx.is_closed() {
                tracing::info!(id = %j.id, "cancelled while queued");
                pend.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            if j.params.max_new == 0 {
                let _ = j.tx.send(Event::Done { finish: Finish::Length });
                pend.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            let id = next_id;
            next_id += 1;
            let r = Running { job_id: j.id.clone(), prompt_tokens: j.prompt.len(), params: j.params.clone(), tx: j.tx, queued: j.queued, started: Instant::now(), first: None, generated: 0, reported: false };
            running.insert(id, r);
            match engine.start(id, &j.prompt, &j.params) {
                Ok(()) => {
                    // a batch engine settles its cache reuse in `start`, or when a waiting sequence gets its place
                    report_cached(engine.as_ref(), &mut running, id);
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    tracing::error!(id = %j.id, "start failed: {msg}");
                    done(engine.as_mut(), &mut running, id, None, Some(msg.clone()));
                    if engine.is_fatal() {
                        terminate_fatal(engine, &mut running, &mut queue, msg);
                        return;
                    }
                }
            }
        }
        if running.is_empty() {
            continue;
        }
        // disconnects
        let gone: Vec<u64> = running.iter().filter(|(_, r)| r.tx.is_closed()).map(|(&id, _)| id).collect();
        for id in gone {
            done(engine.as_mut(), &mut running, id, Some(Finish::Cancelled), None);
        }
        if running.is_empty() {
            continue;
        }
        match engine.step() {
            Ok(out) => {
                let late: Vec<u64> = running.iter().filter(|(_, r)| !r.reported).map(|(&id, _)| id).collect();
                for id in late {
                    report_cached(engine.as_ref(), &mut running, id);
                }
                for (id, tok) in out {
                    let Some(r) = running.get_mut(&id) else { continue };
                    r.first.get_or_insert_with(Instant::now);
                    if r.params.stop_token_ids.contains(&tok) {
                        done(engine.as_mut(), &mut running, id, Some(Finish::Stop), None);
                        continue;
                    }
                    r.generated += 1;
                    if r.tx.send(Event::Token(tok)).is_err() {
                        done(engine.as_mut(), &mut running, id, Some(Finish::Cancelled), None);
                        continue;
                    }
                    if r.generated >= r.params.max_new {
                        done(engine.as_mut(), &mut running, id, Some(Finish::Length), None);
                    }
                }
                for (id, f) in engine.take_ended() {
                    if running.contains_key(&id) {
                        done(engine.as_mut(), &mut running, id, Some(f), None);
                    }
                }
                let mut last_err = None;
                for (id, e) in engine.take_failed() {
                    if running.contains_key(&id) {
                        tracing::error!(seq = id, "request failed: {e}");
                        last_err = Some(e.clone());
                        done(engine.as_mut(), &mut running, id, None, Some(e));
                    }
                }
                if engine.is_fatal() {
                    let reason = last_err.unwrap_or_else(|| "engine entered fatal poisoned state".into());
                    terminate_fatal(engine, &mut running, &mut queue, reason);
                    return;
                }
            }
            Err(e) => {
                let msg = format!("{e:#}");
                tracing::error!("engine step failed: {msg}");
                let ids: Vec<u64> = running.keys().copied().collect();
                for id in ids {
                    done(engine.as_mut(), &mut running, id, None, Some(msg.clone()));
                }
                if engine.is_fatal() {
                    terminate_fatal(engine, &mut running, &mut queue, msg);
                    return;
                }
            }
        }
    }
}

static REQ: AtomicU64 = AtomicU64::new(0);

/// Unique-enough request id: prefix + unix seconds + counter.
pub fn request_id(prefix: &str) -> String {
    let n = REQ.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("{prefix}{t:x}{n:04x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sequence 2 waits for a place until sequence 1 has written 3 tokens; it then finds 7 prompt tokens in a cache.
    #[derive(Default)]
    struct Waits {
        written: std::collections::BTreeMap<u64, u32>,
    }

    impl BatchEngine for Waits {
        fn has_room(&self) -> bool {
            self.written.len() < 2
        }
        fn start(&mut self, id: u64, _: &[u32], _: &GenParams) -> Result<()> {
            self.written.insert(id, 0);
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(u64, u32)>> {
            std::thread::sleep(Duration::from_millis(1));
            let seated: Vec<u64> = self.written.keys().copied().filter(|&id| self.cache_known(id)).collect();
            Ok(seated.into_iter().map(|id| { *self.written.get_mut(&id).unwrap() += 1; (id, 100 + id as u32) }).collect())
        }
        fn finish(&mut self, id: u64) {
            self.written.remove(&id);
        }
        fn cached_prompt_tokens(&self, id: u64) -> usize {
            if id == 2 && self.cache_known(2) { 7 } else { 0 }
        }
        fn cache_known(&self, id: u64) -> bool {
            id != 2 || self.written.get(&1).is_none_or(|&n| n >= 3)
        }
    }

    #[test]
    fn a_sequence_that_waited_reports_its_cache_once_and_before_its_first_token() {
        let h = EngineHandle::spawn_batch(|| Ok(Box::new(Waits::default()))).unwrap();
        let p = |max_new| GenParams { max_new, temperature: 0.0, top_p: 1.0, seed: None, stop_token_ids: vec![], hesitation: None, thinking_budget: None, images: Default::default() };
        let (mut a, mut b) = (h.submit("a".into(), vec![1; 9], p(50)).unwrap(), h.submit("b".into(), vec![1; 9], p(2)).unwrap());
        let all = |rx: &mut mpsc::UnboundedReceiver<Event>| {
            let mut v = vec![];
            while let Some(e) = rx.blocking_recv() {
                v.push(match e {
                    Event::Prefilled { cached_prompt_tokens: n } => format!("cached {n}"),
                    Event::Token(t) => format!("token {t}"),
                    Event::Done { .. } => "done".into(),
                    Event::Error(e) => e,
                    Event::Stopping => "stopping".into(),
                });
            }
            v
        };
        assert_eq!(all(&mut b), ["cached 7", "token 102", "token 102", "done"]);
        let a = all(&mut a);
        assert_eq!((a[0].as_str(), a.iter().filter(|e| e.starts_with("cached")).count(), a.len()), ("cached 0", 1, 52));
    }

    #[test]
    fn batched_stop_and_disconnect_leave_survivor_running() {
        // Pause the first three-way step until the third receiver disconnects.
        let (started, ready) = std_mpsc::channel();
        let (release, resume) = std_mpsc::channel();
        struct Three {
            ids: Vec<u64>,
            gate: Option<(std_mpsc::Sender<()>, std_mpsc::Receiver<()>)>,
        }
        impl BatchEngine for Three {
            fn has_room(&self) -> bool { self.ids.len() < 3 }
            fn start(&mut self, id: u64, _: &[u32], _: &GenParams) -> Result<()> {
                self.ids.push(id);
                Ok(())
            }
            fn step(&mut self) -> Result<Vec<(u64,u32)>> {
                if self.gate.is_some() {
                    if self.ids.len() < 3 { return Ok(vec![]); }
                    let (tx, rx) = self.gate.take().unwrap();
                    tx.send(())?;
                    rx.recv_timeout(Duration::from_secs(5))?;
                } else {
                    assert_eq!(self.ids.len(), 1);
                }
                Ok(self.ids.iter().map(|&id| (id, 77)).collect())
            }
            fn finish(&mut self, id: u64) { self.ids.retain(|&i| i != id); }
        }
        let h = EngineHandle::spawn_batch(move || Ok(Box::new(Three { ids: vec![], gate: Some((started, resume)) }))).unwrap();
        let submit = |name: &str, stop_token_ids| h.submit(name.into(), vec![1], GenParams {
            max_new: 2, temperature: 0., top_p: 1., seed: None, stop_token_ids, hesitation: None, thinking_budget: None, images: Default::default(),
        }).unwrap();
        let mut a = submit("stop", vec![77]);
        let mut b = submit("stay", vec![]);
        let c = submit("gone", vec![]);
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(c);
        release.send(()).unwrap();
        assert!(matches!(a.blocking_recv(), Some(Event::Prefilled { .. })));
        assert!(matches!(a.blocking_recv(), Some(Event::Done { finish: Finish::Stop })));
        assert!(matches!(b.blocking_recv(), Some(Event::Prefilled { .. })));
        for _ in 0..2 { assert!(matches!(b.blocking_recv(), Some(Event::Token(77)))); }
        assert!(matches!(b.blocking_recv(), Some(Event::Done { finish: Finish::Length })));
    }

    #[tokio::test]
    async fn fatal_engine_fails_active_and_queued_requests_and_stops_idle() {
        struct FatalSingle {
            poisoned: bool,
            idle_calls: Arc<AtomicUsize>,
            release_fatal: Arc<std::sync::Barrier>,
        }
        impl Engine for FatalSingle {
            fn generate(&mut self, _prompt: &[u32], _p: &GenParams, _emit: &mut dyn FnMut(u32) -> bool) -> Result<Finish> {
                // Hold until the test has deterministically queued the second request.
                self.release_fatal.wait();
                self.poisoned = true;
                anyhow::bail!("mid-step handoff poisoned")
            }
            fn idle(&mut self) -> bool {
                self.idle_calls.fetch_add(1, Ordering::SeqCst);
                false
            }
            fn is_fatal(&self) -> bool {
                self.poisoned
            }
        }

        let idle_calls = Arc::new(AtomicUsize::new(0));
        let ic = idle_calls.clone();
        let release_fatal = Arc::new(std::sync::Barrier::new(2));
        let rf = release_fatal.clone();
        let h = EngineHandle::spawn(move || Ok(Box::new(FatalSingle { poisoned: false, idle_calls: ic, release_fatal: rf }))).unwrap();
        let p = GenParams { max_new: 4, temperature: 0.0, top_p: 1.0, seed: None, stop_token_ids: vec![], hesitation: None, thinking_budget: None, images: Default::default() };
        let mut rx1 = h.submit("a".into(), vec![1], p.clone()).unwrap();
        let mut rx2 = h.submit("b".into(), vec![2], p.clone()).unwrap();
        // Both requests are now queued before request 1 trips the fatal latch.
        release_fatal.wait();

        let reason = tokio::time::timeout(Duration::from_secs(2), h.wait_fatal()).await.expect("wait_fatal must resolve");
        assert!(reason.contains("handoff poisoned"), "unexpected reason: {reason}");
        assert!(h.is_fatal());

        let mut saw_err1 = false;
        while let Some(ev) = rx1.recv().await {
            if let Event::Error(e) = ev {
                assert!(e.contains("handoff poisoned"));
                saw_err1 = true;
            }
        }
        assert!(saw_err1, "active request must receive Event::Error");

        let mut saw_err2 = false;
        while let Some(ev) = rx2.recv().await {
            if let Event::Error(e) = ev {
                assert!(e.contains("handoff poisoned"));
                saw_err2 = true;
            }
        }
        assert!(saw_err2, "queued request must receive Event::Error");

        // Subsequent submissions must fail immediately, and idle must never run after fatal exit.
        assert!(h.submit("c".into(), vec![3], p).is_err());
        let idle_before = idle_calls.load(Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(260)).await;
        assert_eq!(idle_calls.load(Ordering::SeqCst), idle_before, "idle must not run after fatal shutdown");
    }

    #[tokio::test]
    async fn fatal_batch_engine_fails_all_requests_and_stops_idle() {
        struct FatalBatch {
            poisoned: bool,
            active: Vec<u64>,
            idle_calls: Arc<AtomicUsize>,
            release_fatal: Arc<std::sync::Barrier>,
        }
        impl BatchEngine for FatalBatch {
            fn has_room(&self) -> bool {
                self.active.is_empty()
            }
            fn start(&mut self, id: u64, _prompt: &[u32], _p: &GenParams) -> Result<()> {
                self.active.push(id);
                Ok(())
            }
            fn step(&mut self) -> Result<Vec<(u64, u32)>> {
                // Hold until the test has deterministically queued the second request.
                self.release_fatal.wait();
                self.poisoned = true;
                anyhow::bail!("batch step handoff poisoned")
            }
            fn finish(&mut self, id: u64) {
                self.active.retain(|&x| x != id);
            }
            fn idle(&mut self) -> bool {
                self.idle_calls.fetch_add(1, Ordering::SeqCst);
                false
            }
            fn is_fatal(&self) -> bool {
                self.poisoned
            }
        }

        let idle_calls = Arc::new(AtomicUsize::new(0));
        let ic = idle_calls.clone();
        let release_fatal = Arc::new(std::sync::Barrier::new(2));
        let rf = release_fatal.clone();
        let h = EngineHandle::spawn_batch(move || Ok(Box::new(FatalBatch { poisoned: false, active: vec![], idle_calls: ic, release_fatal: rf }))).unwrap();
        let p = GenParams { max_new: 4, temperature: 0.0, top_p: 1.0, seed: None, stop_token_ids: vec![], hesitation: None, thinking_budget: None, images: Default::default() };
        let mut rx1 = h.submit("a".into(), vec![1], p.clone()).unwrap();
        let mut rx2 = h.submit("b".into(), vec![2], p.clone()).unwrap();
        // Both requests are now queued before request 1's step trips the fatal latch.
        release_fatal.wait();

        let reason = tokio::time::timeout(Duration::from_secs(2), h.wait_fatal()).await.expect("wait_fatal must resolve");
        assert!(reason.contains("batch step handoff poisoned"), "unexpected reason: {reason}");
        assert!(h.is_fatal());

        let mut errs = 0;
        for rx in [&mut rx1, &mut rx2] {
            while let Some(ev) = rx.recv().await {
                if matches!(ev, Event::Error(ref e) if e.contains("batch step handoff poisoned")) {
                    errs += 1;
                }
            }
        }
        assert_eq!(errs, 2, "both active and queued batch requests must receive Event::Error");
        assert!(h.submit("c".into(), vec![3], p).is_err());
        let idle_before = idle_calls.load(Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(260)).await;
        assert_eq!(idle_calls.load(Ordering::SeqCst), idle_before, "batch idle must not run after fatal shutdown");
    }
}
