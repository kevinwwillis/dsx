//! OpenAI / Anthropic compatible HTTP API over one engine thread, built on DeepSeek's `deepseek-recipe` crates:
//! request -> Conversation -> V4.1 prompt -> token ids -> engine -> token ids -> StreamProcessor -> protocol events.
//! Text only: image inputs are rejected.

pub mod auth;
pub mod engine;
pub mod mock;
pub mod sample;
pub mod webui;
mod thinking;
pub use thinking::EffortDefault;
use thinking::Api;

use std::pin::{Pin, pin};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::{ChatCompletionRequest, ResponsesRequest};
use deepseek_recipe::request::{ConversationRequest, ConversionError, ConversionOptions, ModelVersion, ProtocolRequest};
use deepseek_recipe::response::{Accumulate, ProtocolResponse};
use deepseek_recipe::stream::{ChunkGenerator, InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor};
use deepseek_recipe_encoding::{PromptEncoding, PromptTokenizer, TokenizerEncoder};
use deepseek_recipe_core::multimodal::ImageSource;
use deepseek_recipe_core::special_tokens::SpecialTokensMap;
use crate::vision::ImageInput;
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::json;
use tokenizers::Tokenizer;
use tokio_stream::{Stream, StreamExt};

pub use engine::{BatchEngine, Calls, Engine, EngineHandle, Event, Finish, GenParams, GenStats, Hesitation};

/// Tokens that end generation (never forwarded to the parser).
pub const STOP_TOKENS: [&str; 2] = ["<｜end▁of▁sentence｜>", "<｜User｜>"];

#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// reported by /v1/models and used when a request names no model
    pub model_name: String,
    /// context window: prompt + generated tokens
    pub ctx: usize,
    /// conversations served at once (each with the full `ctx`); reported by /props and /slots
    pub slots: usize,
    /// generation cap when the request sets none
    pub default_max_tokens: usize,
    pub default_temperature: f32,
    pub default_top_p: f32,
    /// hesitation-token logit penalty while reasoning; 0 = off. Requests can set `hesitation_penalty`.
    pub hesitation_penalty: f32,
    pub reasoning_effort_default: Option<EffortDefault>,
    pub thinking_budget: usize,
    /// how to close an active thinking block when `thinking_budget` is reached
    pub thinking_closure: engine::ThinkingClosureMode,
    /// the engine has the vision tower loaded: image inputs are accepted
    pub vision: bool,
    /// required from every API request, as `Authorization: Bearer <key>` or `x-api-key: <key>`; None = open
    pub api_key: Option<String>,
    /// SSE comment interval while nothing else is sent (long prefills)
    pub keepalive: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: "deepseek-v4.1-flash".into(),
            ctx: 32768,
            slots: 1,
            default_max_tokens: 8192,
            default_temperature: 1.0,
            default_top_p: 1.0,
            hesitation_penalty: 0.0,
            reasoning_effort_default: None,
            thinking_budget: 0,
            thinking_closure: engine::ThinkingClosureMode::Soft,
            vision: false,
            api_key: None,
            keepalive: Duration::from_secs(10),
        }
    }
}

/// Every control-token spelling of a mapping (the V4.1 template, image and grounding tokens included).
fn special_spellings(m: &SpecialTokensMap) -> Vec<&str> {
    [
        &m.bos, &m.eos, &m.thinking_start, &m.thinking_end, &m.system, &m.user, &m.assistant, &m.latest_reminder,
        &m.dsml, &m.image, &m.r#ref, &m.ref_end, &m.r#box, &m.box_end, &m.point, &m.point_end, &m.polygon,
        &m.polygon_end,
    ]
    .into_iter()
    .map(String::as_str)
    .collect()
}

pub struct AppState {
    pub engine: EngineHandle,
    pub tok: Arc<Tokenizer>,
    pub cfg: ServerConfig,
    /// V4.1 control-token spellings, with this tokenizer's image-token spelling
    special: SpecialTokensMap,
    /// V4.1 template with those spellings
    enc: DeepseekV41Encoding,
    /// the tokenizer split for prompt encoding: template control tokens by id, everything else as plain text
    ptok: PromptTokenizer,
    stop_ids: Vec<u32>,
    /// single-token spellings of HESITATION_WORDS, and the reasoning delimiters
    hes_ids: Arc<Vec<u32>>,
    think: Option<(u32, u32)>,
    thinking_policy: Option<Arc<engine::ThinkingClosePolicy>>,
}

/// Words a quantized model over-uses when it second-guesses itself (Lotfi et al., arXiv 2606.00206). Each is
/// penalized in the spellings the tokenizer has as one token: as is, lowercase, with a leading space.
pub const HESITATION_WORDS: [&str; 16] = [
    "Wait", "But", "Alternatively", "Hmm", "However", "Actually", "Hold", "Perhaps", "Maybe", "Oh", "Oops", "Instead",
    "Again", "Recheck", "Double", "Verify",
];

impl AppState {
    pub fn new(engine: EngineHandle, tok: Arc<Tokenizer>, mut cfg: ServerConfig) -> anyhow::Result<Arc<Self>> {
        // an empty --api-key would be a lock whose key is the empty string; treat it as what it is, no lock
        if cfg.api_key.as_deref().is_some_and(|k| k.trim().is_empty()) {
            tracing::warn!("api key: empty, the API is unauthenticated");
            cfg.api_key = None;
        }
        match &cfg.api_key {
            Some(k) => {
                tracing::info!("api key: required on the API routes ({} chars)", k.len());
                if k.trim() != k {
                    tracing::warn!("api key: leading or trailing whitespace, it is compared verbatim");
                }
                if k.len() < 16 {
                    tracing::warn!("api key: {} chars is short; 32 random hex chars is better (openssl rand -hex 32)", k.len());
                }
            }
            None => tracing::info!("api key: none, the API is open to anyone who can reach the port"),
        }
        let stop_ids: Vec<u32> = STOP_TOKENS
            .iter()
            .map(|t| tok.token_to_id(t).ok_or_else(|| anyhow::anyhow!("tokenizer has no {t} token: not a DeepSeek V4.1 tokenizer?")))
            .collect::<anyhow::Result<_>>()?;
        let mut hes: Vec<u32> = vec![];
        for w in HESITATION_WORDS {
            let lw = w.to_lowercase();
            for v in [w.to_string(), lw.clone(), format!(" {w}"), format!(" {lw}")] {
                if let Some(id) = tok.token_to_id(&v).or_else(|| {
                    let e = tok.encode(v.as_str(), false).ok()?;
                    (e.get_ids().len() == 1).then(|| e.get_ids()[0])
                }) {
                    hes.push(id);
                }
            }
        }
        hes.sort_unstable();
        hes.dedup();
        let think = tok.token_to_id("<think>").zip(tok.token_to_id("</think>"));
        let thinking_policy = think.map(|(open, close)| {
            let p = thinking::build_close_policy(&tok, cfg.thinking_closure, open, close, &stop_ids);
            tracing::info!(
                mode = %p.mode,
                max_bias = p.max_bias,
                wind_down_tokens = p.wind_down.len(),
                wind_down_starts_nl = p.wind_down_starts_nl,
                strong_end_tokens = p.strong_end_ids.len(),
                ends_with_nl_tokens = p.ends_with_nl_ids.len(),
                "thinking closure policy"
            );
            p
        });
        tracing::info!(tokens = hes.len(), "hesitation penalty: {} tokens, default {}", hes.len(), cfg.hesitation_penalty);
        // The image placeholder is written by request conversion (`conversion_options`) and the rest by the
        // renderer; both use these spellings. The library default `<｜image｜>` is not what the V4.1 tokenizer has
        // at the image token id (1017 and 1214, and DeepSeek's encoding.py: `<｜deepseek_image｜>`).
        let mut special = SpecialTokensMap::default();
        if let Some(t) = tok.id_to_token(crate::vision::IMAGE_TOKEN_ID) {
            special.image = t;
        }
        // Every spelling the template can write must be a token of this tokenizer's added vocabulary: prompt
        // encoding looks each one up by id, and a missing one would fail every request that renders it (DSML only
        // with tools, the latest reminder only with reminders), so refuse to start instead.
        let added = tok.get_added_vocabulary().get_vocab();
        let missing: Vec<&str> = special_spellings(&special).into_iter().filter(|t| !added.contains_key(*t)).collect();
        if !missing.is_empty() {
            anyhow::bail!("tokenizer lacks the V4.1 control tokens {missing:?}: not a DeepSeek V4.1 tokenizer?");
        }
        let enc = DeepseekV41Encoding::new().with_special_tokens(special.clone());
        let ptok = PromptTokenizer::new(&tok);
        // PromptTokenizer encodes a prompt's text regions as one batch, which `tokenizers` spreads over rayon's
        // global pool, the pool the CPU expert code runs on; keep prompt tokenization on the request thread, as
        // with deepseek-recipe 0.1.
        tokenizers::utils::parallelism::set_parallelism(false);
        Ok(Arc::new(Self { engine, tok, cfg, special, enc, ptok, stop_ids, hes_ids: Arc::new(hes), think, thinking_policy }))
    }

    /// Request conversion settings: the library defaults with this tokenizer's control-token spellings, accepting
    /// whatever model name the request uses (one model is served here; deepseek-recipe 0.2 otherwise rejects names
    /// other than DeepSeek-V4-Pro and DeepSeek-V4.1-Flash), and no `max_tokens` ceiling of its own (generation is
    /// capped by the room left in the context window, as before).
    pub fn conversion_options(&self, model: &str) -> ConversionOptions {
        ConversionOptions::default()
            .with_special_tokens(self.special.clone())
            .with_model_alias(model, ModelVersion::DeepseekV41Flash)
            .with_thinking_max_tokens_upper_bound(u32::MAX)
            .with_non_thinking_max_tokens_upper_bound(u32::MAX)
    }
}

pub fn router(st: Arc<AppState>) -> Router {
    // everything that runs the model or reports on it: behind the key when one is set
    let api = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/responses", post(responses))
        .route("/v1/models", get(models))
        .route("/props", get(webui::props))
        .route("/slots", get(webui::slots))
        .route("/tools", get(webui::no_tools).post(webui::no_tools))
        .route("/v1/streams/lookup", post(webui::no_streams))
        .route_layer(middleware::from_fn_with_state(st.clone(), auth::require_key));
    // open: health checks, and the UI shell and its assets, which load before the UI can ask for a key
    // (a browser cannot put a header on a <script src>)
    let open = Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .fallback(get(webui::asset));
    // request bodies up to 32 MB (base64 images; axum's default is 2 MB)
    api.merge(open).layer(axum::extract::DefaultBodyLimit::max(32 * 1024 * 1024)).with_state(st)
}

pub async fn serve(listener: tokio::net::TcpListener, st: Arc<AppState>) -> std::io::Result<()> {
    serve_until(listener, st, std::future::pending()).await
}

/// `serve` until `quit` is done: then no connection is taken any more, and it returns once every response is sent.
pub async fn serve_until(listener: tokio::net::TcpListener, st: Arc<AppState>, quit: impl Future<Output = ()> + Send + 'static) -> std::io::Result<()> {
    if st.cfg.api_key.is_none() {
        if let Some(a) = listener.local_addr().ok().filter(|a| !a.ip().is_loopback()) {
            tracing::warn!("{a} is not loopback and there is no api key: anyone who can reach this port can use the model");
        }
    }
    // ConnectInfo hands auth::require_key the peer address for its rejection log
    axum::serve(listener, router(st).into_make_service_with_connect_info::<std::net::SocketAddr>()).with_graceful_shutdown(quit).await
}

// ---- errors

#[derive(Clone, Copy, PartialEq)]
enum Proto {
    OpenAi,
    Anthropic,
}

/// Which protocol's error envelope a path expects: Anthropic under /v1/messages, OpenAI everywhere else.
fn proto_for(path: &str) -> Proto {
    if path.starts_with("/v1/messages") { Proto::Anthropic } else { Proto::OpenAi }
}

struct ApiError(Proto, ConversionError);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.1.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = match self.0 {
            Proto::OpenAi => serde_json::to_value(self.1.into_error_response()).unwrap_or_default(),
            Proto::Anthropic => {
                let kind = if status.is_client_error() { "invalid_request_error" } else { "api_error" };
                json!({"type": "error", "error": {"type": kind, "message": self.1.to_string()}})
            }
        };
        (status, axum::Json(body)).into_response()
    }
}

fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T, ConversionError> {
    serde_json::from_slice(body).map_err(|e| ConversionError::bad_request(format!("invalid JSON request: {e}")))
}

/// The request as parsed, the model name it reports, and its sampling as sent.
struct Parsed<T> {
    req: T,
    model: String,
    sampling: Sampling,
}

/// `temperature` and `top_p` as the client sent them. deepseek-recipe 0.2 resolves both to DeepSeek API values
/// (temperature 1.0 in thinking mode, top_p >= 0.95 in thinking mode and 1.0 outside it); this server keeps the
/// 0.1 behavior: the client's value, else the server default (`--temperature`, `--top-p`).
#[derive(Clone, Copy, Default)]
struct Sampling {
    temperature: Option<f32>,
    top_p: Option<f32>,
    hesitation: Option<f32>,
    effort: Option<u8>,
    budget: usize,
}

/// parse, filling in this server's model name when the request has none (llama.cpp's web UI omits it in
/// single-model mode; there is only one model here anyway)
fn parse_with_model<T: DeserializeOwned>(st: &AppState, body: &[u8], api: Api) -> Result<Parsed<T>, ConversionError> {
    let mut v: serde_json::Value = parse(body)?;
    if let Some(o) = v.as_object_mut() {
        if !o.get("model").is_some_and(|m| m.as_str().is_some_and(|s| !s.is_empty())) {
            o.insert("model".into(), json!(st.cfg.model_name));
        }
    }
    let effort = thinking::normalize(&mut v, api, st.cfg.reasoning_effort_default.as_ref())?;
    let budget = thinking::budget(&v, st.cfg.thinking_budget)?;
    let model = v.get("model").and_then(|m| m.as_str()).unwrap_or(&st.cfg.model_name).to_string();
    let num = |k: &str| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
    let sampling = Sampling { temperature: num("temperature"), top_p: num("top_p"), hesitation: num("hesitation_penalty"), effort, budget };
    let req = serde_json::from_value(v).map_err(|e| ConversionError::bad_request(format!("invalid JSON request: {e}")))?;
    Ok(Parsed { req, model, sampling })
}


// ---- routes

async fn chat_completions(State(st): State<Arc<AppState>>, headers: axum::http::HeaderMap, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::OpenAi, err);
    let p: Parsed<ChatCompletionRequest> = parse_with_model(&st, &body, Api::Chat).map_err(e)?;
    let conv = p.req.convert(st.conversion_options(&p.model)).map_err(e)?;
    let trace = conv.stream && headers.get("x-dsx-token-timing").is_some_and(|v| v == "1");
    run::<ChatCompletionRequest>(st, conv, p.model, p.sampling, "chatcmpl-", trace).await.map_err(e)
}

async fn messages(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::Anthropic, err);
    let p: Parsed<MessagesRequest> = parse_with_model(&st, &body, Api::Messages).map_err(e)?;
    let conv = p.req.convert(st.conversion_options(&p.model)).map_err(e)?;
    run::<MessagesRequest>(st, conv, p.model, p.sampling, "msg_", false).await.map_err(e)
}

async fn responses(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::OpenAi, err);
    let p: Parsed<ResponsesRequest> = parse_with_model(&st, &body, Api::Responses).map_err(e)?;
    let conv = p.req.convert(st.conversion_options(&p.model)).map_err(e)?;
    run::<ResponsesRequest>(st, conv, p.model, p.sampling, "resp_", false).await.map_err(e)
}

/// Anthropic token counting: the exact prompt length this server would prefill.
async fn count_tokens(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::Anthropic, err);
    let p: Parsed<MessagesRequest> = parse_with_model(&st, &body, Api::Messages).map_err(e)?;
    let conv = p.req.convert(st.conversion_options(&p.model)).map_err(e)?;
    let (ids, _) = encode_effort(&st, &conv, p.sampling.effort).map_err(e)?;
    Ok(axum::Json(json!({"input_tokens": ids.len()})).into_response())
}

async fn models(State(st): State<Arc<AppState>>) -> Response {
    let created = now();
    axum::Json(json!({
        "object": "list",
        "data": [{"id": st.cfg.model_name, "object": "model", "created": created, "owned_by": "dsx",
                  "display_name": st.cfg.model_name, "type": "model", "context_length": st.cfg.ctx}],
    }))
    .into_response()
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    if let Some(reason) = st.engine.fatal_reason() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(json!({"status": "fatal", "error": reason, "model": st.cfg.model_name, "pending": st.engine.pending()})),
        )
            .into_response();
    }
    axum::Json(json!({"status": "ok", "model": st.cfg.model_name, "pending": st.engine.pending()})).into_response()
}

// ---- the shared request path

type Gen<T> = <<T as ProtocolRequest>::Response as ProtocolResponse>::ChunkGenerator;
type Chunk<T> = <Gen<T> as ChunkGenerator>::Chunk;

/// Render + tokenize the conversation (V4.1 template). Rejects images unless started with --vision.
///
/// Only the template's own control tokens (the byte ranges the renderer reports) become control tokens; a
/// control-token spelling anywhere else (user text, tool output, system text) is encoded as the plain text of its
/// characters, so a request cannot forge a turn boundary, an end of sequence or a tool call.
pub fn encode(st: &AppState, conv: &ConversationRequest) -> Result<(Vec<u32>, Vec<ImageInput>), ConversionError> {
    encode_effort(st, conv, None)
}

fn encode_effort(st: &AppState, conv: &ConversationRequest, effort: Option<u8>) -> Result<(Vec<u32>, Vec<ImageInput>), ConversionError> {
    let mut rendered = st.enc.render_conversation(&conv.conversation);
    if let Some(n) = effort.filter(|_| conv.conversation.thinking_mode) {
        thinking::set_score(&mut rendered, &st.special, n)?;
    }
    if !rendered.image_sources.is_empty() && !st.cfg.vision {
        return Err(ConversionError::bad_request(format!(
            "this server was started without the vision weights (--vision); the request has {} image(s)",
            rendered.image_sources.len()
        )));
    }
    tracing::debug!(prompt = rendered.prompt, "rendered prompt");
    let ids = st
        .ptok
        .encode_ids(&rendered.prompt, &rendered.special_ranges)
        .map_err(|e| ConversionError::internal(format!("tokenizer: {e}")))?;
    let bytes = rendered
        .image_sources
        .iter()
        .map(|s| match s {
            ImageSource::DataUrl { data_url, .. } => crate::vision::data_url_bytes(data_url).map_err(|e| ConversionError::bad_request(e.to_string())),
            ImageSource::Bytes { data, .. } => Ok(data.clone()),
            ImageSource::Url { .. } => Err(ConversionError::bad_request("remote image URLs are not fetched by this server; send the image as a data URL (base64)")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    crate::vision::expand(&ids, bytes).map_err(|e| ConversionError::bad_request(e.to_string()))
}

async fn run<T>(
    st: Arc<AppState>,
    conv: ConversationRequest,
    model: String,
    sampling: Sampling,
    id_prefix: &str,
    trace: bool,
) -> Result<Response, ConversionError>
where
    T: ProtocolRequest,
    Chunk<T>: Serialize + Send,
{
    let (prompt, images) = encode_effort(&st, &conv, sampling.effort)?;
    let cfg = &st.cfg;
    let lambda = sampling.hesitation.unwrap_or(cfg.hesitation_penalty);
    let hesitation = match st.think {
        Some((open, close)) if lambda > 0.0 && prompt.last() == Some(&open) => Some(Hesitation { lambda, ids: st.hes_ids.clone(), close }),
        _ => None,
    };
    if prompt.len() >= cfg.ctx {
        return Err(ConversionError::bad_request(format!(
            "prompt is {} tokens; this server's context window is {} tokens",
            prompt.len(),
            cfg.ctx
        )));
    }
    let io = &conv.inference_options;
    let room = cfg.ctx - prompt.len();
    let params = GenParams {
        max_new: io.max_tokens.map(|m| m as usize).unwrap_or(cfg.default_max_tokens).min(room),
        temperature: sampling.temperature.unwrap_or(cfg.default_temperature),
        top_p: sampling.top_p.unwrap_or(cfg.default_top_p),
        seed: io.seed,
        stop_token_ids: st.stop_ids.clone(),
        hesitation,
        thinking_budget: engine::ThinkingBudget::new_with_policy(sampling.budget, conv.conversation.thinking_mode, st.think, &prompt, st.thinking_policy.clone()),
        images: Arc::new(images),
    };
    let id = engine::request_id(id_prefix);
    let c = &conv.conversation;
    let named_effort = sampling.effort.is_none().then(|| tracing::field::debug(&c.reasoning_effort));
    tracing::info!(
        %id, %model, stream = conv.stream, thinking = c.thinking_mode, effort = named_effort, reasoning_effort = sampling.effort,
        thinking_budget = params.thinking_budget.as_ref().map(|_| sampling.budget),
        thinking_closure = params.thinking_budget.as_ref().map(|_| cfg.thinking_closure.as_str()),
        messages = c.messages.len(), tools = c.tools.len(), temperature = params.temperature, top_p = params.top_p, hesitation = params.hesitation.as_ref().map_or(0.0, |h| h.lambda),
        "request"
    );
    // the generator applies the request's response settings (chat include_usage, Responses custom tools, echoes)
    let generator = T::chunk_generator(&conv, id.clone(), model.clone());
    let processor = StreamProcessor::new(generator, conv.parsing_options).with_tokenizer(st.tok.clone());
    let n_prompt = prompt.len();
    let rx = match st.engine.submit(id.clone(), prompt, params) {
        Ok(rx) => rx,
        Err(_) if st.engine.stopping() => return Ok(stopping_response(id_prefix)),
        Err(e) => return Err(ConversionError::internal(e.to_string())),
    };
    let failed = Arc::new(Mutex::new(None::<Failure>));
    let timing = Arc::new(Mutex::new(Timing::new(trace)));
    let inference = inference_stream(rx, n_prompt, failed.clone(), timing.clone());

    // Responses echoes the request settings. Keep the recipe's conversion placeholder
    // out of response objects, including the snapshots carried by SSE events.
    let echo_effort = sampling.effort.filter(|_| id_prefix == "resp_");
    if !conv.stream {
        let mut resp = T::Response::new(id, model, now(), n_prompt, 0);
        let mut chunks = pin!(processor.into_protocol_stream(inference));
        while let Some(chunk) = chunks.next().await {
            resp.accumulate(chunk.map_err(|e| ConversionError::internal(e.to_string()))?);
        }
        match failed.lock().unwrap().take() {
            Some(Failure::Engine(err)) => return Err(ConversionError::internal(format!("engine error: {err}"))),
            Some(Failure::Stopping) => return Ok(stopping_response(id_prefix)),
            None => {}
        }
        if let Some(n) = echo_effort {
            let mut value = serde_json::to_value(resp).map_err(|e| ConversionError::internal(e.to_string()))?;
            value["reasoning"]["effort"] = json!(n);
            return Ok(axum::Json(value).into_response());
        }
        return Ok(axum::Json(resp).into_response());
    }

    let events = processor.into_protocol_stream(inference).map(move |chunk| {
        let chunk = chunk.map_err(|e| std::io::Error::other(e.to_string()))?;
        let event = <T::Response as ProtocolResponse>::sse_event_name(&chunk);
        let data = match (echo_effort, event) {
            (Some(n), Some("response.created" | "response.in_progress" | "response.completed" | "response.incomplete")) => {
                let mut value = serde_json::to_value(&chunk).map_err(std::io::Error::other)?;
                value["response"]["reasoning"]["effort"] = json!(n);
                value.to_string()
            }
            _ => serde_json::to_string(&chunk).map_err(std::io::Error::other)?,
        };
        Ok::<_, std::io::Error>(match event {
            Some(ev) => format!("event: {ev}\ndata: {data}\n\n"),
            None => format!("data: {data}\n\n"),
        })
    });
    // llama.cpp extension for chat completions: a last chunk with `timings` (its web UI shows tok/s from it)
    let llama_timings = id_prefix == "chatcmpl-";
    let (tid, tmodel) = (id.clone(), model.clone());
    let timings = tokio_stream::iter([()]).filter_map(move |_| {
        llama_timings.then(|| {
            let t = timing.lock().unwrap().json(n_prompt);
            Ok(format!("data: {}\n\n", json!({"id": tid, "object": "chat.completion.chunk", "model": tmodel, "choices": [], "timings": t})))
        })
    });
    let done = <T::Response as ProtocolResponse>::sse_done_data().map(|m| Ok(format!("data: {m}\n\n")));
    let events = events.chain(timings).chain(tokio_stream::iter(done));
    // An engine error after the 200 header: the protocol's error event replaces everything after it (the synthesized
    // finish, timings, [DONE]), so a streaming client sees the failure as a non-streaming one does (HTTP 500).
    let mut errored = false;
    let prefix = id_prefix.to_string();
    let events = events.map_while(move |ev| {
        if errored {
            return None;
        }
        if let Some(e) = failed.lock().unwrap().clone() {
            errored = true;
            return Some(Ok(stream_error_event(&prefix, &e)));
        }
        Some(ev)
    });
    // SSE comments keep idle connections (long prefill, slow decode) alive; parsers ignore them
    let events = events.timeout(cfg.keepalive).map(|r| r.unwrap_or_else(|_| Ok(": keep-alive\n\n".to_string())));
    let mut res = Response::new(Body::from_stream(events));
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    Ok(res)
}

/// Why a request ended without a finished reply.
#[derive(Clone)]
enum Failure {
    Engine(String),
    /// the server stops (`EngineHandle::stop`): the same request can be sent again
    Stopping,
}

const STOPPING: &str = "the server is stopping; send the request again";
/// What a client is told to wait, seconds. The model takes 2 to 3 minutes to load, but the OpenAI library does not try
/// again at all when told more than 120.
const STOPPING_RETRY_S: &str = "120";

/// The SSE error event of each protocol: OpenAI chat `data: {"error": ...}`, Anthropic `event: error`, Responses
/// `event: error`.
fn stream_error_event(id_prefix: &str, err: &Failure) -> String {
    let (msg, anthropic, code) = match err {
        Failure::Engine(e) => (format!("engine error: {e}"), "api_error", None),
        // (Anthropic's clients take this type for one to retry)
        Failure::Stopping => (STOPPING.to_string(), "overloaded_error", Some("server_stopping")),
    };
    match id_prefix {
        "msg_" => format!("event: error\ndata: {}\n\n", json!({"type": "error", "error": {"type": anthropic, "message": msg}})),
        "resp_" => format!("event: error\ndata: {}\n\n", json!({"type": "error", "code": code.unwrap_or("server_error"), "message": msg})),
        _ => {
            let mut e = json!({"message": msg, "type": "server_error"});
            if let Some(c) = code {
                e["code"] = json!(c);
            }
            format!("data: {}\n\n", json!({"error": e}))
        }
    }
}

/// HTTP 503 with Retry-After for a request the stopping server does not take, or whose reply it cut off.
fn stopping_response(id_prefix: &str) -> Response {
    let body = match id_prefix {
        "msg_" => json!({"type": "error", "error": {"type": "overloaded_error", "message": STOPPING}}),
        _ => json!({"error": {"message": STOPPING, "type": "server_error", "param": null, "code": "server_stopping"}}),
    };
    (StatusCode::SERVICE_UNAVAILABLE, [(header::RETRY_AFTER, STOPPING_RETRY_S)], axum::Json(body)).into_response()
}

/// Engine events -> recipe inference chunks. Dropping the stream drops the receiver, which cancels generation.
/// `Ready` (with the prompt usage) is sent when the first engine event arrives, so it can carry the number of prompt
/// tokens the engine served from its cache (`Event::Prefilled`); engines that do not report it give 0.
fn inference_stream(
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    n_prompt: usize,
    failed: Arc<Mutex<Option<Failure>>>,
    timing: Arc<Mutex<Timing>>,
) -> Pin<Box<dyn Stream<Item = InferenceChunk> + Send>> {
    Box::pin(EventStream { rx, n_prompt, failed, timing, ready_sent: false, held: None, finished: false, ended: false })
}

struct EventStream {
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    n_prompt: usize,
    failed: Arc<Mutex<Option<Failure>>>,
    timing: Arc<Mutex<Timing>>,
    ready_sent: bool,
    /// a chunk that arrived together with the (late) `Ready`
    held: Option<InferenceChunk>,
    /// the engine said how the request ended
    finished: bool,
    ended: bool,
}

impl EventStream {
    fn ready(&mut self, cached: usize) -> InferenceChunk {
        self.ready_sent = true;
        InferenceChunk::Ready {
            system_fingerprint: Some("dsx".into()),
            prompt_usage: PromptUsage { prompt_tokens: self.n_prompt, prompt_cache_hit_tokens: cached.min(self.n_prompt) },
        }
    }

    /// The chunk for one event; `None` ends the stream.
    fn chunk(&mut self, ev: Event) -> Option<InferenceChunk> {
        self.finished |= !matches!(ev, Event::Token(_));
        if matches!(ev, Event::Done { .. }) {
            self.timing.lock().unwrap().done = Some(std::time::Instant::now());
        }
        match ev {
            Event::Prefilled { .. } => None, // handled by the caller
            Event::Token(t) => {
                self.timing.lock().unwrap().token();
                Some(InferenceChunk::Tokens { token_ids: vec![t], logprobs: None })
            }
            Event::Done { finish: Finish::Stop } => Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop }),
            Event::Done { finish: Finish::Length } => Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }),
            Event::Done { finish: Finish::Cancelled } => None,
            Event::Error(e) => {
                *self.failed.lock().unwrap() = Some(Failure::Engine(e));
                None
            }
            Event::Stopping => {
                *self.failed.lock().unwrap() = Some(Failure::Stopping);
                None
            }
        }
    }
}

impl Stream for EventStream {
    type Item = InferenceChunk;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<InferenceChunk>> {
        use std::task::Poll;
        let this = &mut *self;
        if let Some(c) = this.held.take() {
            return Poll::Ready(Some(c));
        }
        if this.ended {
            return Poll::Ready(None);
        }
        loop {
            let ev = match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(ev) => ev,
            };
            let Some(ev) = ev else {
                // the engine thread ended without a word about this request: it came in while the server stopped
                if !this.finished {
                    *this.failed.lock().unwrap() = Some(Failure::Stopping);
                }
                this.ended = true;
                return Poll::Ready(if this.ready_sent { None } else { Some(this.ready(0)) });
            };
            if let Event::Prefilled { cached_prompt_tokens: cached } = ev {
                if this.ready_sent {
                    continue;
                }
                return Poll::Ready(Some(this.ready(cached)));
            }
            let c = this.chunk(ev);
            if c.is_none() {
                this.ended = true;
            }
            if !this.ready_sent {
                this.held = c;
                return Poll::Ready(Some(this.ready(0)));
            }
            return Poll::Ready(c);
        }
    }
}

/// Request timing as seen by the HTTP layer: prompt = submit -> first token, predicted = first -> last token.
struct Timing {
    start: std::time::Instant,
    first: Option<std::time::Instant>,
    last: Option<std::time::Instant>,
    n: usize,
    done: Option<std::time::Instant>,
    // Explicit benchmark requests only. A common monotonic origin makes
    // overlapping streams comparable without exposing tokens or wall time.
    trace: Option<(std::time::Instant, Vec<u64>)>,
}

impl Timing {
    fn new(trace: bool) -> Self {
        static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let trace = trace.then(|| (*ORIGIN.get_or_init(std::time::Instant::now), Vec::new()));
        Self { start: std::time::Instant::now(), first: None, last: None, n: 0, done: None, trace }
    }
    fn token(&mut self) {
        let t = std::time::Instant::now();
        if let Some((origin, times)) = &mut self.trace {
            times.push(t.duration_since(*origin).as_nanos() as u64);
        }
        self.first.get_or_insert(t);
        self.last = Some(t);
        self.n += 1;
    }
    /// llama.cpp's `timings` object
    fn json(&self, n_prompt: usize) -> serde_json::Value {
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
        let prompt_ms = self.first.map_or(0.0, |f| ms(self.start, f));
        // the first token comes with the prefill; decode speed is over the tokens after it
        let predicted_ms = match (self.first, self.last) { (Some(f), Some(l)) => ms(f, l), _ => 0.0 };
        let dn = self.n.saturating_sub(1);
        let mut value = json!({
            "prompt_n": n_prompt, "prompt_ms": prompt_ms,
            "prompt_per_second": if prompt_ms > 0.0 { n_prompt as f64 * 1e3 / prompt_ms } else { 0.0 },
            "predicted_n": self.n, "predicted_ms": predicted_ms,
            "predicted_per_second": if predicted_ms > 0.0 { dn as f64 * 1e3 / predicted_ms } else { 0.0 },
        });
        if let Some((origin, times)) = &self.trace {
            value["token_ns"] = json!(times);
            value["done_ns"] = json!(self.done.map(|t| t.duration_since(*origin).as_nanos() as u64));
        }
        value
    }
}

#[test]
fn benchmark_clock_is_shared_and_opt_in() {
    let (mut a, mut b) = (Timing::new(true), Timing::new(true));
    a.token();
    b.token();
    a.token();
    a.done = Some(std::time::Instant::now());
    let (x, y) = (a.json(1), b.json(1));
    let times = x["token_ns"].as_array().unwrap();
    assert_eq!(times.len(), 2);
    assert!(times[0].as_u64().unwrap() <= y["token_ns"][0].as_u64().unwrap());
    assert!(y["token_ns"][0].as_u64().unwrap() <= times[1].as_u64().unwrap());
    assert!(times[1].as_u64().unwrap() <= x["done_ns"].as_u64().unwrap());
    assert!(Timing::new(false).json(1).get("token_ns").is_none());
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
