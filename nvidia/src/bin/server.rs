//! dsx-server: OpenAI / Anthropic compatible HTTP API for the dsx engine.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow};
use clap::Parser;
use dsx::server::mock::{MockEngine, MockMode};
use dsx::server::{AppState, EngineHandle, ServerConfig};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "OpenAI / Anthropic compatible API server for DeepSeek-V4.1-Flash (dsx)")]
struct Cli {
    /// DeepSeek V4.1 tokenizer.json; default: the one stored in the model GGUF (`dsx.tokenizer_json`)
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8090)]
    port: u16,
    /// model id reported by /v1/models
    #[arg(long, default_value = "deepseek-v4.1-flash")]
    model_name: String,
    /// context window (prompt + generated tokens)
    #[arg(long, default_value_t = 32768)]
    ctx: usize,
    /// generation cap when a request sets no max_tokens
    #[arg(long, default_value_t = 8192)]
    max_tokens: usize,
    /// default sampling when a request sets none
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    /// logit penalty on hesitation tokens ("Wait", "But", "Alternatively", ...) while reasoning; 0 = off.
    /// A request's `hesitation_penalty` field overrides it.
    #[arg(long, default_value_t = 0.0)]
    hesitation_penalty: f32,
    /// Effort when omitted by the client (1..=100, low, medium, high, max or none)
    #[arg(long, env = "DSX_REASONING_EFFORT_DEFAULT")]
    reasoning_effort_default: Option<dsx::server::EffortDefault>,
    /// Total reasoning tokens per turn across all thinking blocks (0 = unlimited)
    #[arg(long, env = "DSX_THINKING_BUDGET", default_value_t = 0)]
    thinking_budget: usize,
    /// How to close an active thinking block when thinking_budget is reached (hard, ramp, inject, soft)
    #[arg(long, env = "DSX_THINKING_BUDGET_CLOSURE", default_value = "soft")]
    thinking_budget_closure: dsx::server::engine::ThinkingClosureMode,
    /// add CPU expert outputs ranked R or lower (0 = best of 6) one layer late; changes model numerics.
    /// T16 decode eval measured KL ~0.208 without deferral vs ~0.237 at R=3; speed depends on workload.
    /// Off unless set here or through DSX_DEFER=R.
    #[arg(long)]
    defer_rank: Option<usize>,
    /// checkpoint directory with DSpark's `mtp.*` shards (`dsx fetch-mtp DIR` downloads only those): speculative
    /// decoding, off unless given. Drafts only while the answer repeats its prompt or itself, and only while that
    /// measures faster; its stack (several GB, DSX_DSPARK_SLOTS) is set aside before the experts are placed, on an aux GPU with room for it
    /// or else the main GPU. See docs/dspark.md.
    #[arg(long)]
    dspark: Option<std::path::PathBuf>,
    /// run the deterministic mock engine instead of the model
    #[arg(long)]
    mock: bool,
    /// mock: repeat the prompt tokens instead of the scripted replies
    #[arg(long)]
    mock_echo: bool,
    /// mock: sleep per generated token
    #[arg(long, default_value_t = 0)]
    mock_delay_ms: u64,
    /// require this key on every API request (`Authorization: Bearer <key>` or `x-api-key: <key>`);
    /// `openssl rand -hex 32` makes one. Health checks and the web UI's files stay open.
    #[arg(long, env = "DSX_API_KEY")]
    api_key: Option<String>,
    /// model: GGUF export or HF checkpoint dir
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    engram: Option<PathBuf>,
    /// a GGUF of replacement tensors laid over the model's, e.g. an abliterated build's few edited matrices
    #[arg(long, env = "DSX_OVERLAY")]
    overlay: Option<PathBuf>,
    #[arg(long, default_value_t = 4096)]
    chunk: usize,
    /// GB of routed experts on the main GPU (picked by host-link bandwidth); negative = its free memory minus that
    #[arg(long = "main-gb", alias = "gpu0-gb", value_name = "GB", default_value_t = -1.5, allow_negative_numbers = true)]
    gpu0_gb: f64,
    /// GB of routed experts on each other GPU; negative = its free memory minus that; 0 = main GPU only
    #[arg(long = "aux-gb", alias = "gpu1-gb", value_name = "GB", default_value_t = -0.25, allow_negative_numbers = true)]
    gpu1_gb: f64,
    #[arg(long, default_value_t = 0.0)]
    arena_gb: f64,
    /// expert hotness ranking (rank.json from calibration)
    #[arg(long)]
    rank: Option<std::path::PathBuf>,
    /// vision weights (`vision.safetensors`, or the official checkpoint directory): enables image input.
    /// Default: `vision.safetensors` next to the model, when present.
    #[arg(long)]
    vision: Option<std::path::PathBuf>,
    /// text only: don't load the vision weights even if `vision.safetensors` sits next to the model
    #[arg(long)]
    no_vision: bool,
    /// most LLM tokens one image may cost; larger images are scaled down to fit. 1024 is DeepSeek's
    /// `vision_max_n_token`; more keeps finer detail on big images but goes beyond what the model was tuned on
    #[arg(long, env = "DSX_VISION_MAX_TOKENS", default_value_t = dsx_core::vision::MAX_TOKENS)]
    vision_max_tokens: usize,
    /// conversation lineages kept for prefix reuse, including the active one. `1` (default) is the current
    /// single-lineage behaviour with no host parking; `>1` parks inactive lineages in the host cache so `A -> B -> A`
    /// resumes instead of prefilling from token 0.
    #[arg(long, default_value_t = 1)]
    cache_sessions: usize,
    /// hard budget for the host cache of inactive lineages, decimal GB (committed arena memory and the logical host
    /// payload never exceed it). Ignored with `--cache-sessions 1`.
    #[arg(long, default_value_t = 8.0)]
    session_cache_gb: f64,
    /// periodic sparse prefix-anchor interval in prompt tokens (`0` disables anchors): a new agent that shares a
    /// long system/tools prefix can replay only the divergent tail from an earlier anchor.
    #[arg(long, default_value_t = 16384)]
    prefix_anchor_tokens: usize,
    /// conversations served at once: `1` (default) runs one request at a time; `N > 1` lets N conversations take
    /// turns (each step: one prompt chunk of a conversation reading its prompt, then one token of each one writing).
    /// Each extra conversation holds its own KV state on the main GPU (about 0.84 GB at --ctx 262144), which comes off
    /// the experts kept there. Replaces --cache-sessions (each slot keeps its conversation's state and rewind points).
    /// Decodes without --dspark drafts; --loop is refused.
    #[arg(long, default_value_t = 1)]
    parallel: usize,
    /// with --parallel: prompt chunk (tokens) while other conversations are writing; smaller chunks keep their tokens
    /// coming more often, larger ones read prompts faster
    #[arg(long, default_value_t = 1024)]
    turn_chunk: usize,
    /// with --parallel: share of the time the writing conversations get while another one reads its prompt (0.5 = half;
    /// writers then keep about half their speed and the reader about half of its own)
    #[arg(long, default_value_t = 0.5)]
    turn_write_share: f64,
    /// with --parallel: reserve every slot's GPU memory at load instead of taking it from the main GPU's expert store
    /// only while a slot holds a conversation
    #[arg(long)]
    turn_static: bool,
    /// with --parallel: GROWING SEATS. A conversation's slot takes GPU memory only for the tokens it has (about 3.2 KB a
    /// token plus 68 MB) instead of for the whole --ctx, and takes more as it gets longer. The main GPU's expert store is
    /// cut into pieces of --turn-piece-mib and gives one up when free GPU memory falls below --turn-reserve-mib; it takes
    /// them back as conversations go idle. When memory runs out, the conversation idle longest goes to disk, then the one
    /// that needs the memory waits on disk for a seat (at most --turn-wait-limit-s). Off by default (every slot takes its full
    /// memory at once). Which experts sit on the GPU changes more often than without it, and answers can differ with
    /// that. Not with --turn-static, --cache-sessions or --turn-park-gb 0.
    #[arg(long)]
    turn_grow: bool,
    /// with --turn-grow: size of one piece of the main GPU's expert store, MiB. Smaller pieces follow the need more
    /// closely but each leaves up to one expert's size unused
    #[arg(long, default_value_t = 256)]
    turn_piece_mib: usize,
    /// with --turn-grow: a conversation's memory grows by this many tokens at a time (8192 = about 25 MiB)
    #[arg(long, default_value_t = 8192)]
    turn_grow_tokens: usize,
    /// with --turn-grow: GPU memory the conversations leave free, MiB. Encoding one image of 1024 tokens takes about 550 MB
    /// of it for a moment and reading its rows up to 270 MB; raise it with --vision-max-tokens
    #[arg(long, default_value_t = 1024)]
    turn_reserve_mib: usize,
    /// with --turn-grow: share of the expert store's pieces the experts keep while a conversation could wait instead (0
    /// to 1). Giving up 3 of 8 parts (0.625 left) cost no measured decode speed; less than that is not measured. It is
    /// lowered by itself when one conversation at the full --ctx would not fit otherwise
    #[arg(long, default_value_t = 0.6)]
    turn_store_floor: f64,
    /// with --turn-grow: seconds a conversation may wait for GPU memory before its request fails with an error that says
    /// so (10 to 86400). What it had read and written is kept on disk like any idle conversation's, so the same request
    /// goes on from there. The time counts from when it began to wait, also when it was already writing
    #[arg(long, default_value_t = 1800)]
    turn_wait_limit_s: u64,
    /// with --parallel (dynamic): seconds a slot may stay idle before it gives its memory back to the experts (its
    /// conversation waits on disk, see --turn-park-gb)
    #[arg(long, default_value_t = 300)]
    turn_idle_release_s: u64,
    /// with --parallel: conversations that lose their GPU slot wait as files on disk (about 3.4 KB per token) up to
    /// this many GB, oldest dropped first; 0 = drop them instead (they are read again when they return)
    #[arg(long, default_value_t = 64.0)]
    turn_park_gb: f64,
    /// with --parallel: folder for prompt prefixes two conversations share (e.g. the global guidance), loaded from
    /// disk instead of read again, also after a restart; default $XDG_CACHE_HOME/dsx/prefix-states
    #[arg(long)]
    prefix_disk_dir: Option<std::path::PathBuf>,
    /// with --parallel: longest prefix written to disk, tokens
    #[arg(long, default_value_t = 65536)]
    prefix_disk_tokens: usize,
    /// with --parallel: size limit of the prefix folder in GB (oldest files go first); 0 = no prefixes on disk
    #[arg(long, default_value_t = 4.0)]
    prefix_disk_gb: f64,
    /// with --parallel: CONVERSATIONS KEPT ACROSS RESTARTS. Folder for the conversations that lose their GPU slot and for
    /// shared prompt starts; the next start of the same build with the same model and settings goes on from them. One
    /// folder per server, and it must exist: a missing one (an encrypted container that is not mounted) means nothing
    /// is saved, never that it is created. Not given: conversations on disk do not outlive the server (--turn-park-gb)
    #[arg(long, value_name = "DIR")]
    chat_pool_dir: Option<std::path::PathBuf>,
    /// with --chat-pool-dir: size limit of everything in the folder in GiB, prompt starts included (--prefix-disk-gb is
    /// their own limit, all builds together). The least useful conversations go first; 4 GiB of the disk stay free
    #[arg(long, default_value_t = 24.0)]
    chat_pool_gib: f64,
    /// with --chat-pool-dir: at SIGTERM or SIGINT the replies in progress end with an error event that asks to send the
    /// request again, the conversations that still have a slot are saved, then the server exits. This many seconds at
    /// most from the signal; what is not saved by then is read again. A second signal exits at once. Whatever stops the
    /// server (TimeoutStopSec of its service, unloadTimeout of llama-swap) must wait at least 5 s longer
    #[arg(long, value_name = "S", default_value_t = 45)]
    stop_save_s: u64,
    /// with --chat-pool-dir: once the server had no request for this many seconds, the conversations that still have a
    /// slot and changed are saved, so that a crash or a power loss costs only what came after; they keep their slots,
    /// and a request that arrives goes first. 0 = only when they lose their slot or the server stops
    #[arg(long, value_name = "S", default_value_t = 60)]
    idle_save_s: u64,
    /// forget what automatic tiering learned for this model (usage, GPU and disk measurements, SSD buffer) and start
    /// from the shipped ranking; tiering itself needs no option (docs/tiering.md)
    #[arg(long)]
    tier_reset: bool,
    /// the loop adapter (Looped-DeepSeek-V4.1-Flash: loop.json, entry.safetensors, lora.safetensors): runs the core
    /// layers --loop-passes times per token, about 25% slower decode. Off by default; same as DSX_LOOP.
    #[arg(long = "loop", value_name = "DIR")]
    loop_dir: Option<std::path::PathBuf>,
    /// core passes with --loop (the adapter trains 2-3; 1 is the stock model)
    #[arg(long, value_name = "N", default_value_t = 2)]
    loop_passes: usize,
}

/// Growing seats as asked for (None without --turn-grow); combinations they do not support are refused.
fn grow_cfg(cli: &Cli) -> Result<Option<dsx::seats::GrowCfg>> {
    dsx::seats::GrowOptions {
        grow: cli.turn_grow,
        parallel: cli.parallel,
        turn_static: cli.turn_static,
        cache_sessions: cli.cache_sessions,
        step_tokens: cli.turn_grow_tokens,
        piece_mib: cli.turn_piece_mib,
        reserve_mib: cli.turn_reserve_mib,
        floor: cli.turn_store_floor,
        park_gb: cli.turn_park_gb,
        wait_limit_s: cli.turn_wait_limit_s,
    }
    .check()
    .map_err(|e| anyhow!(e))
}

/// The chat pool as asked for (None without --chat-pool-dir); combinations it does not support are refused.
fn pool_cfg(cli: &Cli) -> Result<Option<dsx::server::chatpool::PoolCfg>> {
    use dsx::server::chatpool::{GIB, Limits, PoolCfg};
    let Some(dir) = &cli.chat_pool_dir else { return Ok(None) };
    if cli.parallel < 2 {
        anyhow::bail!("--chat-pool-dir needs --parallel 2 or more");
    }
    if cli.prefix_disk_dir.is_some() {
        anyhow::bail!("--chat-pool-dir and --prefix-disk-dir exclude each other (prompt starts are kept in the chat pool)");
    }
    if !(cli.chat_pool_gib.is_finite() && cli.chat_pool_gib > 0.0) {
        anyhow::bail!("--chat-pool-gib {}: must be above 0", cli.chat_pool_gib);
    }
    let limits = Limits::new((cli.chat_pool_gib * GIB as f64) as u64, (cli.prefix_disk_gb.max(0.0) * 1e9) as u64);
    Ok(Some(PoolCfg { dir: dir.clone(), limits, start_tokens: cli.prefix_disk_tokens, idle_save: (cli.idle_save_s > 0).then(|| Duration::from_secs(cli.idle_save_s)) }))
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let mut cli = Cli::parse();
    if let Some(dir) = &cli.loop_dir {
        let l = dsx::looped::Loop::configure(dir, cli.loop_passes)?;
        tracing::info!("loop adapter: {}", l.ident);
    }
    if cli.tier_reset {
        dsx::tier::request_reset();
    }
    if let Some(r) = cli.defer_rank {
        // read once by the engine (handoff::defer) before the model starts
        unsafe { std::env::set_var("DSX_DEFER", r.to_string()) };
    }
    if cli.no_vision {
        cli.vision = None;
    } else if cli.vision.is_none() {
        // vision.safetensors next to the model (the quant repo ships it beside the shards)
        let dir = cli.model.as_ref().and_then(|m| if m.is_dir() { Some(m.clone()) } else { m.parent().map(|p| p.to_path_buf()) });
        cli.vision = dir.map(|d| d.join("vision.safetensors")).filter(|p| p.is_file());
    }
    if cli.vision_max_tokens < 4 {
        anyhow::bail!("--vision-max-tokens {}: an image needs at least 4", cli.vision_max_tokens);
    }
    dsx_core::vision::set_max_tokens(cli.vision_max_tokens);
    if let Some(v) = &cli.vision {
        tracing::info!("vision: {} (at most {} tokens per image)", v.display(), cli.vision_max_tokens);
    }
    if cli.parallel > 1 && !(cli.turn_write_share.is_finite() && (0.0..=0.95).contains(&cli.turn_write_share)) {
        anyhow::bail!("--turn-write-share {}: must be between 0 and 0.95", cli.turn_write_share);
    }
    let grow = grow_cfg(&cli)?;
    let chat_pool = pool_cfg(&cli)?;
    let planned = chat_pool.is_some();
    if cli.parallel > 1 && cli.loop_dir.is_some() {
        // the loop's extra window rings are conversation state that slots, rewind points and parking do not carry
        anyhow::bail!("--loop and --parallel {} together are not supported", cli.parallel);
    }
    if cli.parallel > 1 && cli.dspark.is_some() {
        // the take-turns runner decodes without drafts (DSpark's draft rings and controller follow one conversation)
        tracing::warn!("--parallel {}: --dspark is not used (speculative decoding runs with --parallel 1 only)", cli.parallel);
        cli.dspark = None;
    }
    if cli.parallel > 1 && cli.cache_sessions > 1 {
        tracing::warn!("--parallel {}: --cache-sessions {} is not used (each conversation slot keeps its own state)", cli.parallel, cli.cache_sessions);
        cli.cache_sessions = 1;
    }
    if cli.cache_sessions > 1 {
        tracing::info!(
            "session cache: {} lineages, {:.1} GB host budget, prefix anchor every {} tokens",
            cli.cache_sessions,
            cli.session_cache_gb,
            cli.prefix_anchor_tokens
        );
        // the cache's pinned slabs come on top of the expert arena: refuse a budget that cannot fit next to it
        let avail_gb = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
            .map(|kb| kb / 1e6);
        if let Some(avail) = avail_gb {
            let need = cli.arena_gb + cli.session_cache_gb + 8.0;
            if need > avail {
                return Err(anyhow!(
                    "--arena-gb {} + --session-cache-gb {} + 8 GB headroom = {need:.0} GB exceeds the {avail:.0} GB of available RAM",
                    cli.arena_gb,
                    cli.session_cache_gb
                ));
            }
        }
        if cli.session_cache_gb <= 0.0 {
            tracing::warn!("session cache: --session-cache-gb 0 makes every lineage uncacheable (cold prefills only)");
        }
    }
    let tok = Arc::new(match (&cli.tokenizer, &cli.model) {
        (Some(t), _) => Tokenizer::from_file(t).map_err(|e| anyhow!("{}: {e}", t.display()))?,
        (None, Some(m)) if m.is_file() => {
            let g = dsx::gguf::Gguf::open(m)?;
            let s = g.kv.get("dsx.tokenizer_json").and_then(|v| v.as_str()).ok_or_else(|| anyhow!("{} has no dsx.tokenizer_json: pass --tokenizer", m.display()))?;
            s.parse::<Tokenizer>().map_err(|e| anyhow!("dsx.tokenizer_json in {}: {e}", m.display()))?
        }
        _ => return Err(anyhow!("--tokenizer is required unless the model GGUF stores dsx.tokenizer_json")),
    });
    let engine = if cli.mock {
        let (tok, mode, delay) = (tok.clone(), if cli.mock_echo { MockMode::Echo } else { MockMode::Scripted }, cli.mock_delay_ms);
        EngineHandle::spawn(move || {
            let mut m = MockEngine::new(tok, mode);
            m.delay = Duration::from_millis(delay);
            Ok(Box::new(m) as Box<dyn dsx::server::Engine>)
        })?
    } else {
        real(&cli, grow, chat_pool)?
    };
    let cfg = ServerConfig {
        model_name: cli.model_name.clone(),
        ctx: cli.ctx,
        slots: if cli.mock { 1 } else { cli.parallel.max(1) },
        default_max_tokens: cli.max_tokens,
        default_temperature: cli.temperature,
        default_top_p: cli.top_p,
        hesitation_penalty: cli.hesitation_penalty,
        reasoning_effort_default: cli.reasoning_effort_default,
        thinking_budget: cli.thinking_budget,
        thinking_closure: cli.thinking_budget_closure,
        vision: cli.vision.is_some() && !cli.mock,
        api_key: cli.api_key.clone(),
        ..ServerConfig::default()
    };
    // (without a chat pool there is nothing to save: signals end the process as they always did, while a fatal
    // poisoned engine still triggers a clean non-zero exit so a supervisor restarts the server)
    let engine_ctl = engine.clone();
    let st = AppState::new(engine, tok, cfg)?;
    let listener = tokio::net::TcpListener::bind((cli.host.as_str(), cli.port)).await?;
    tracing::info!("listening on http://{} ({})", listener.local_addr()?, if cli.mock { "mock engine" } else { "dsx engine" });
    if planned {
        serve_until_stopped(listener, st, engine_ctl, Duration::from_secs(cli.stop_save_s)).await
    } else {
        serve_until_fatal(listener, st, engine_ctl).await
    }
}

/// Serve until the engine enters a fatal poisoned state; flush error responses briefly and exit non-zero so a
/// supervisor (`systemd` `Restart=on-failure` or `llama-swap`) starts a clean process.
async fn serve_until_fatal(listener: tokio::net::TcpListener, st: Arc<AppState>, engine: EngineHandle) -> Result<()> {
    let (quit, quitting) = tokio::sync::oneshot::channel::<()>();
    let mut server = tokio::spawn(dsx::server::serve_until(listener, st, async {
        let _ = quitting.await;
    }));
    let reason = tokio::select! {
        r = &mut server => return Ok(r??),
        reason = engine.wait_fatal() => reason,
    };
    tracing::error!(event = "server", action = "fatal-exit", reason = %reason, "engine entered fatal poisoned state; flushing error responses and exiting non-zero for supervisor restart");
    let _ = quit.send(());
    let _ = tokio::time::timeout(Duration::from_secs(2), &mut server).await;
    exit_now(1)
}

/// Serve until SIGTERM/SIGINT (planned stop with `--stop-save-s`) or a fatal poisoned engine state. Returns only when serving fails.
async fn serve_until_stopped(listener: tokio::net::TcpListener, st: Arc<AppState>, engine: EngineHandle, limit: Duration) -> Result<()> {
    let mut signals = StopSignals::new()?;
    let (quit, quitting) = tokio::sync::oneshot::channel::<()>();
    let mut server = tokio::spawn(dsx::server::serve_until(listener, st, async {
        let _ = quitting.await;
    }));
    let sig = tokio::select! {
        r = &mut server => return Ok(r??),
        reason = engine.wait_fatal() => {
            tracing::error!(event = "server", action = "fatal-exit", reason = %reason, "engine entered fatal poisoned state; flushing error responses and exiting non-zero for supervisor restart");
            let _ = quit.send(());
            let _ = tokio::time::timeout(Duration::from_secs(2), &mut server).await;
            exit_now(1)
        }
        s = signals.next() => s,
    };
    tracing::info!(event = "server", action = "stopping", signal = sig, pending = engine.pending(), limit_s = limit.as_secs(), "stop asked for: no more requests; a second signal exits at once");
    let t = std::time::Instant::now();
    let engine_stop = engine.clone();
    let last = async {
        let done = tokio::task::spawn_blocking(move || engine_stop.stop(limit)).await.unwrap_or(false);
        // the last words of every response go out; a client that does not read does not hold the exit up
        let _ = quit.send(());
        let _ = tokio::time::timeout(Duration::from_secs(2), &mut server).await;
        done
    };
    let code = tokio::select! {
        done = last => {
            let ms = t.elapsed().as_millis() as u64;
            if engine.is_fatal() {
                let reason = engine.fatal_reason().unwrap_or_else(|| "engine entered fatal poisoned state".into());
                tracing::error!(event = "server", action = "fatal-exit", ms, reason = %reason, "engine entered fatal poisoned state during planned stop; exiting non-zero");
                1
            } else {
                if done {
                    tracing::info!(event = "server", action = "stopped", ms, "stopped");
                } else {
                    tracing::warn!(event = "server", action = "stopped", ms, "the time limit is over: stopped with what is saved");
                }
                0
            }
        }
        s = signals.next() => {
            tracing::warn!(event = "server", action = "stopped", signal = s, "second signal: stopped at once");
            if engine.is_fatal() { 1 } else { 128 + s }
        }
    };
    exit_now(code)
}

/// SIGTERM and SIGINT (Windows: Ctrl-C) from the moment it is made.
#[cfg(unix)]
struct StopSignals(tokio::signal::unix::Signal, tokio::signal::unix::Signal);
#[cfg(windows)]
struct StopSignals(tokio::signal::windows::CtrlC);

impl StopSignals {
    #[cfg(unix)]
    fn new() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self(signal(SignalKind::terminate())?, signal(SignalKind::interrupt())?))
    }
    #[cfg(windows)]
    fn new() -> std::io::Result<Self> {
        Ok(Self(tokio::signal::windows::ctrl_c()?))
    }

    /// The number of the next one.
    #[cfg(unix)]
    async fn next(&mut self) -> i32 {
        tokio::select! { _ = self.0.recv() => 15, _ = self.1.recv() => 2 }
    }
    #[cfg(windows)]
    async fn next(&mut self) -> i32 {
        self.0.recv().await;
        2
    }
}

/// End the process without exit handlers and destructors: the engine thread and the GPU driver's may still work.
fn exit_now(code: i32) -> ! {
    unsafe extern "C" {
        fn _exit(code: i32) -> !;
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe { _exit(code) }
}

#[cfg(feature = "cuda")]
fn real(cli: &Cli, grow: Option<dsx::seats::GrowCfg>, chat_pool: Option<dsx::server::chatpool::PoolCfg>) -> Result<EngineHandle> {
    let args = dsx::server::real::RealEngineArgs {
        model: cli.model.clone().ok_or_else(|| anyhow!("--model is required (or --mock)"))?,
        engram: cli.engram.clone(),
        overlay: cli.overlay.clone(),
        ctx: cli.ctx,
        chunk: cli.chunk,
        gpu0_gb: cli.gpu0_gb,
        gpu1_gb: cli.gpu1_gb,
        arena_gb: cli.arena_gb,
        rank: cli.rank.clone(),
        vision: cli.vision.clone(),
        cache_sessions: cli.cache_sessions,
        session_cache_gb: cli.session_cache_gb,
        prefix_anchor_tokens: cli.prefix_anchor_tokens,
        dspark: cli.dspark.clone(),
    };
    if cli.parallel > 1 {
        // no XDG_CACHE_HOME or HOME: a relative path, which turns the disk features off
        let cache = std::env::var_os("XDG_CACHE_HOME").map(std::path::PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache"))).unwrap_or_default();
        let t = dsx::server::turns::TurnsArgs { parallel: cli.parallel, turn_chunk: cli.turn_chunk, write_share: cli.turn_write_share, dynamic: !cli.turn_static, idle_release: std::time::Duration::from_secs(cli.turn_idle_release_s), park: (cache.join("dsx/parked"), (cli.turn_park_gb.max(0.0) * 1e9) as u64), prefix_disk: (cli.prefix_disk_gb > 0.0).then(|| {
            let dir = cli.prefix_disk_dir.clone().unwrap_or_else(|| cache.join("dsx/prefix-states"));
            (dir, cli.prefix_disk_tokens, (cli.prefix_disk_gb * 1e9) as u64)
        }), grow, chat_pool };
        return EngineHandle::spawn_batch(move || dsx::server::turns::turns_engine(&args, &t));
    }
    EngineHandle::spawn(move || dsx::server::real::real_engine(&args))
}

#[cfg(not(feature = "cuda"))]
fn real(_: &Cli, _: Option<dsx::seats::GrowCfg>, _: Option<dsx::server::chatpool::PoolCfg>) -> Result<EngineHandle> {
    anyhow::bail!("built without the cuda feature: only --mock is available")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_defaults_from_env_and_flags() {
        // Use a child so concurrent tests never see a modified process environment.
        if std::env::var_os("DSX_TEST_THINKING_CHILD").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tests::thinking_defaults_from_env_and_flags"])
                .env("DSX_TEST_THINKING_CHILD", "1")
                .env("DSX_REASONING_EFFORT_DEFAULT", "25")
                .env("DSX_THINKING_BUDGET", "9")
                .env("DSX_THINKING_BUDGET_CLOSURE", "inject")
                .status().unwrap();
            assert!(status.success());
            return;
        }
        let cli = Cli::try_parse_from(["dsx-server"]).unwrap();
        assert_eq!(cli.reasoning_effort_default.unwrap(), "25".parse().unwrap());
        assert_eq!(cli.thinking_budget, 9);
        assert_eq!(cli.thinking_budget_closure, dsx::server::engine::ThinkingClosureMode::Inject);
        let cli = Cli::try_parse_from([
            "dsx-server",
            "--reasoning-effort-default",
            "none",
            "--thinking-budget",
            "0",
            "--thinking-budget-closure",
            "ramp",
        ])
        .unwrap();
        assert_eq!(cli.reasoning_effort_default.unwrap(), "none".parse().unwrap());
        assert_eq!(cli.thinking_budget, 0);
        assert_eq!(cli.thinking_budget_closure, dsx::server::engine::ThinkingClosureMode::Ramp);
        for (flag, mode) in [
            ("hard", dsx::server::engine::ThinkingClosureMode::Hard),
            ("ramp", dsx::server::engine::ThinkingClosureMode::Ramp),
            ("inject", dsx::server::engine::ThinkingClosureMode::Inject),
            ("soft", dsx::server::engine::ThinkingClosureMode::Soft),
        ] {
            let cli = Cli::try_parse_from(["dsx-server", "--thinking-budget-closure", flag]).unwrap();
            assert_eq!(cli.thinking_budget_closure, mode);
        }
        assert!(Cli::try_parse_from(["dsx-server", "--reasoning-effort-default", "101"]).is_err());
        assert!(Cli::try_parse_from(["dsx-server", "--thinking-budget-closure", "bogus"]).is_err());
    }

    #[test]
    fn thinking_closure_defaults_to_soft_without_env() {
        if std::env::var_os("DSX_TEST_CLOSURE_DEFAULT_CHILD").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tests::thinking_closure_defaults_to_soft_without_env"])
                .env("DSX_TEST_CLOSURE_DEFAULT_CHILD", "1")
                .env_remove("DSX_THINKING_BUDGET_CLOSURE")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let cli = Cli::try_parse_from(["dsx-server"]).unwrap();
        assert_eq!(cli.thinking_budget_closure, dsx::server::engine::ThinkingClosureMode::Soft);
    }

    fn cfg(args: &[&str]) -> Result<Option<dsx::seats::GrowCfg>> {
        grow_cfg(&Cli::try_parse_from(std::iter::once("dsx-server").chain(args.iter().copied())).expect("arguments"))
    }

    #[test]
    fn growing_seats_are_off_unless_asked_for() {
        assert_eq!(cfg(&[]).unwrap(), None);
        assert_eq!(cfg(&["--parallel", "4"]).unwrap(), None);
        // the tuning options alone do nothing, in any combination
        assert_eq!(cfg(&["--parallel", "4", "--turn-static", "--cache-sessions", "3", "--turn-piece-mib", "1"]).unwrap(), None);
    }

    #[test]
    fn growing_seats_take_their_options() {
        let c = cfg(&["--parallel", "8", "--turn-grow"]).unwrap().unwrap();
        assert_eq!((c.piece, c.reserve, c.step_tokens, c.floor), (256 << 20, 1 << 30, 8192, 0.6));
        assert_eq!(c.wait_limit.as_secs(), 1800);
        // the chunk size of a 256K server without the option, for comparing the two on one placement
        let c = cfg(&["--parallel", "2", "--turn-grow", "--turn-piece-mib", "984", "--turn-reserve-mib", "512", "--turn-grow-tokens", "4096", "--turn-store-floor", "0", "--turn-wait-limit-s", "60"]).unwrap().unwrap();
        assert_eq!((c.piece, c.reserve, c.step_tokens, c.floor), (1_031_798_784, 512 << 20, 4096, 0.0));
        assert_eq!(c.wait_limit.as_secs(), 60);
    }

    #[test]
    fn chat_pool_is_off_unless_asked_for_and_takes_its_options() {
        let cfg = |args: &[&str]| pool_cfg(&Cli::try_parse_from(std::iter::once("dsx-server").chain(args.iter().copied())).expect("arguments"));
        assert!(cfg(&[]).unwrap().is_none());
        assert!(cfg(&["--parallel", "4", "--chat-pool-gib", "3", "--prefix-disk-dir", "/x"]).unwrap().is_none());
        let c = cfg(&["--parallel", "4", "--chat-pool-dir", "/pool/dsx"]).unwrap().unwrap();
        assert_eq!((c.dir.to_str().unwrap(), c.start_tokens, c.idle_save), ("/pool/dsx", 65536, Some(Duration::from_secs(60))));
        assert_eq!(cfg(&["--parallel", "4", "--chat-pool-dir", "/pool/dsx", "--idle-save-s", "0"]).unwrap().unwrap().idle_save, None);
        assert_eq!((c.limits.budget, c.limits.starts, c.limits.min_free, c.limits.other_builds), (24 << 30, 4_000_000_000, 4 << 30, 8 << 30));
        for (args, name) in [
            (&["--chat-pool-dir", "/x"][..], "--parallel"),
            (&["--parallel", "2", "--chat-pool-dir", "/x", "--prefix-disk-dir", "/y"][..], "--prefix-disk-dir"),
            (&["--parallel", "2", "--chat-pool-dir", "/x", "--chat-pool-gib", "0"][..], "--chat-pool-gib"),
            (&["--parallel", "2", "--chat-pool-dir", "/x", "--chat-pool-gib", "nan"][..], "--chat-pool-gib"),
        ] {
            assert!(cfg(args).unwrap_err().to_string().contains(name), "{args:?}");
        }
    }

    #[test]
    fn growing_seats_refuse_the_other_modes() {
        for (args, name) in [
            (&["--turn-grow"][..], "--parallel"),
            (&["--parallel", "4", "--turn-grow", "--turn-static"][..], "--turn-static"),
            (&["--turn-grow", "--cache-sessions", "4"][..], "--cache-sessions"),
            (&["--parallel", "4", "--turn-grow", "--cache-sessions", "4"][..], "--cache-sessions"),
            (&["--parallel", "4", "--turn-grow", "--turn-park-gb", "0"][..], "--turn-park-gb"),
        ] {
            let e = cfg(args).unwrap_err().to_string();
            assert!(e.contains("--turn-grow") && e.contains(name), "{args:?}: {e}");
        }
    }
}
