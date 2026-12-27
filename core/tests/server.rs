//! HTTP API end to end against the mock engine: OpenAI chat, Anthropic messages, Responses, tool calls, limits.

use std::io::Read;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::ChatCompletionRequest;
use deepseek_recipe::request::{ConversionOptions, ModelVersion, ProtocolRequest};
use deepseek_recipe_encoding::{PromptEncoding, PromptTokenizer};
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use dsx_core::server::mock::{MOCK_REASONING, MOCK_REPLY, MockEngine, MockMode};
use dsx_core::server::{AppState, BatchEngine, Engine, EngineHandle, GenParams, ServerConfig};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

/// The bundled V4.1 tokenizer (MIT, DeepSeek; see tests/data/LICENSE-tokenizer).
fn tokenizer() -> Arc<Tokenizer> {
    static TOK: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    TOK.get_or_init(|| {
        let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-v41.json.gz")).unwrap();
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut json).unwrap();
        Arc::new(Tokenizer::from_bytes(json).unwrap())
    })
    .clone()
}

async fn start(mode: MockMode, delay_ms: u64) -> String {
    start_cfg(mode, delay_ms, ServerConfig::default()).await
}

async fn start_cfg(mode: MockMode, delay_ms: u64, cfg: ServerConfig) -> String {
    start_full(mode, delay_ms, cfg, None).await
}

async fn start_full(mode: MockMode, delay_ms: u64, cfg: ServerConfig, cached: Option<usize>) -> String {
    start_mock(mode, delay_ms, cfg, cached, None).await
}

async fn start_mock(mode: MockMode, delay_ms: u64, cfg: ServerConfig, cached: Option<usize>, fail_after: Option<usize>) -> String {
    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || {
        let mut m = MockEngine::new(t2, mode);
        m.delay = Duration::from_millis(delay_ms);
        m.cached = cached;
        m.fail_after = fail_after;
        Ok(Box::new(m) as Box<dyn Engine>)
    })
    .unwrap();
    let st = AppState::new(engine, tok, cfg).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(dsx_core::server::serve(listener, st));
    base
}

async fn post(base: &str, path: &str, body: Value) -> (u16, String) {
    post_h(base, path, body, &[]).await
}

async fn post_h(base: &str, path: &str, body: Value, headers: &[(&str, &str)]) -> (u16, String) {
    let mut req = reqwest::Client::new().post(format!("{base}{path}")).json(&body);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let r = req.send().await.unwrap();
    (r.status().as_u16(), r.text().await.unwrap())
}

async fn get(base: &str, path: &str) -> u16 {
    reqwest::Client::new().get(format!("{base}{path}")).send().await.unwrap().status().as_u16()
}

async fn post_json(base: &str, path: &str, body: Value) -> Value {
    let (status, text) = post(base, path, body).await;
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap()
}

/// SSE body -> (event name, data JSON) pairs; `[DONE]` becomes a null data.
fn sse(text: &str) -> Vec<(String, Value)> {
    text.split("\n\n")
        .filter(|f| !f.trim().is_empty() && !f.starts_with(':'))
        .map(|f| {
            let mut ev = String::new();
            let mut data = Value::Null;
            for line in f.lines() {
                if let Some(e) = line.strip_prefix("event: ") {
                    ev = e.into();
                } else if let Some(d) = line.strip_prefix("data: ") {
                    data = if d == "[DONE]" { Value::Null } else { serde_json::from_str(d).unwrap() };
                }
            }
            (ev, data)
        })
        .collect()
}

fn weather_tool_openai() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
}

fn weather_tool_anthropic() -> Value {
    json!([{"name": "get_weather", "description": "Weather for a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}])
}

/// The library's own conversion, accepting the test model names as the server does.
fn opts() -> ConversionOptions {
    ConversionOptions::default().with_model_alias("m", ModelVersion::DeepseekV41Flash).with_model_alias("deepseek-v4.1-flash", ModelVersion::DeepseekV41Flash)
}

/// The library's own token encoding (template control tokens by id, message text as plain text).
fn lib_encode(conv: &deepseek_recipe_core::conversation::Conversation) -> usize {
    DeepseekV41Encoding::new().with_tokenizer(PromptTokenizer::new(&tokenizer())).encode(conv).unwrap().len()
}

fn chat_prompt_tokens(body: &Value) -> usize {
    let conv = serde_json::from_value::<ChatCompletionRequest>(body.clone()).unwrap().convert(opts()).unwrap();
    lib_encode(&conv.conversation)
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_chat_nonstream() {
    let base = start(MockMode::Scripted, 0).await;
    let body = json!({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "Hello"}]});
    let r = post_json(&base, "/v1/chat/completions", body.clone()).await;
    let m = &r["choices"][0]["message"];
    assert_eq!(m["content"], MOCK_REPLY);
    assert_eq!(m["reasoning_content"], MOCK_REASONING);
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["usage"]["prompt_tokens"], chat_prompt_tokens(&body));
    assert!(r["usage"]["completion_tokens"].as_u64().unwrap() > 5);
    // thinking disabled: no reasoning, the prompt ends in </think>
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["choices"][0]["message"]["content"], MOCK_REPLY);
    assert!(r["choices"][0]["message"]["reasoning_content"].is_null());
    // llama.cpp's switches (its web UI sends chat_template_kwargs.enable_thinking) do the same
    for off in [json!({"chat_template_kwargs": {"enable_thinking": false}}), json!({"thinking": false}),
                json!({"chat_template_kwargs": {"reasoning_effort": "none"}})] {
        let mut b = json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]});
        b.as_object_mut().unwrap().extend(off.as_object().unwrap().clone());
        let r = post_json(&base, "/v1/chat/completions", b).await;
        assert_eq!(r["choices"][0]["message"]["content"], MOCK_REPLY, "{off}");
        assert!(r["choices"][0]["message"]["reasoning_content"].is_null(), "{off}");
    }
    // an explicit thinking object wins over chat_template_kwargs
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "thinking": {"type": "enabled"},
        "chat_template_kwargs": {"enable_thinking": false}, "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["choices"][0]["message"]["reasoning_content"], MOCK_REASONING);
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_chat_stream() {
    let base = start(MockMode::Scripted, 0).await;
    let (status, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "stream": true,
        "stream_options": {"include_usage": true}, "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(status, 200);
    let ev = sse(&text);
    assert!(ev.last().unwrap().1.is_null(), "ends with [DONE]");
    let (mut content, mut reasoning, mut finish, mut usage) = (String::new(), String::new(), None, None);
    for (_, d) in &ev {
        if let Some(c) = d["choices"].get(0) {
            content += c["delta"]["content"].as_str().unwrap_or("");
            reasoning += c["delta"]["reasoning_content"].as_str().unwrap_or("");
            if let Some(f) = c["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
        }
        if d["usage"].is_object() {
            usage = Some(d["usage"].clone());
        }
    }
    assert_eq!(content, MOCK_REPLY);
    assert_eq!(reasoning, MOCK_REASONING);
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(usage.unwrap()["completion_tokens"].as_u64().unwrap() > 5);
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_messages_nonstream() {
    let base = start(MockMode::Scripted, 0).await;
    let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 256,
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["type"], "message");
    assert_eq!(r["content"][0]["type"], "thinking");
    assert_eq!(r["content"][0]["thinking"], MOCK_REASONING);
    assert_eq!(r["content"][1]["type"], "text");
    assert_eq!(r["content"][1]["text"], MOCK_REPLY);
    assert_eq!(r["stop_reason"], "end_turn");
    assert!(r["usage"]["input_tokens"].as_u64().unwrap() > 5);
    // errors use Anthropic's envelope
    let (status, text) = post(&base, "/v1/messages", json!({"model": "m"})).await;
    assert_eq!(status, 400);
    let e: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(e["type"], "error");
    assert_eq!(e["error"]["type"], "invalid_request_error");
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_messages_stream() {
    let base = start(MockMode::Scripted, 0).await;
    let (status, text) = post(&base, "/v1/messages", json!({"model": "m", "max_tokens": 256, "stream": true,
        "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(status, 200);
    let ev = sse(&text);
    let names: Vec<&str> = ev.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(names.last(), Some(&"message_stop"));
    assert!(names.contains(&"content_block_start") && names.contains(&"message_delta"));
    let text: String = ev
        .iter()
        .filter(|(e, d)| e == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .map(|(_, d)| d["delta"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(text, MOCK_REPLY);
    let delta = ev.iter().find(|(e, _)| e == "message_delta").unwrap();
    assert_eq!(delta.1["delta"]["stop_reason"], "end_turn");
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_tool_call_round_trip() {
    let base = start(MockMode::Scripted, 0).await;
    let user = json!({"role": "user", "content": "Weather in Paris?"});
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "tools": weather_tool_openai(), "messages": [user]})).await;
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    let call = &c["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "mock"}));
    // send the result back with the previous turn (thinking included) as history
    let mut assistant = c["message"].clone();
    assistant.as_object_mut().unwrap().retain(|k, _| ["role", "content", "reasoning_content", "tool_calls"].contains(&k.as_str()));
    let tool = json!({"role": "tool", "tool_call_id": call["id"], "content": "Sunny, 21C"});
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "tools": weather_tool_openai(),
        "messages": [user, assistant, tool]})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "The tool returned: Sunny, 21C");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");

    // streamed tool call: name and argument deltas reassemble
    let (_, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "stream": true, "tools": weather_tool_openai(),
        "messages": [{"role": "user", "content": "Weather?"}]})).await;
    let (mut name, mut args, mut finish) = (String::new(), String::new(), String::new());
    for (_, d) in sse(&text) {
        if let Some(c) = d["choices"].get(0) {
            if let Some(tc) = c["delta"]["tool_calls"].get(0) {
                name += tc["function"]["name"].as_str().unwrap_or("");
                args += tc["function"]["arguments"].as_str().unwrap_or("");
            }
            if let Some(f) = c["finish_reason"].as_str() {
                finish = f.into();
            }
        }
    }
    assert_eq!(name, "get_weather");
    assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"city": "mock"}));
    assert_eq!(finish, "tool_calls");
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_tool_use_round_trip() {
    let base = start(MockMode::Scripted, 0).await;
    let user = json!({"role": "user", "content": "Weather in Paris?"});
    let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 512, "tools": weather_tool_anthropic(),
        "messages": [user]})).await;
    assert_eq!(r["stop_reason"], "tool_use");
    let blocks = r["content"].as_array().unwrap();
    let tu = blocks.iter().find(|b| b["type"] == "tool_use").unwrap();
    assert_eq!(tu["name"], "get_weather");
    assert_eq!(tu["input"], json!({"city": "mock"}));
    let result = json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": "Rain"}]});
    let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 512, "tools": weather_tool_anthropic(),
        "messages": [user, {"role": "assistant", "content": r["content"]}, result]})).await;
    let text = r["content"].as_array().unwrap().iter().find(|b| b["type"] == "text").unwrap();
    assert_eq!(text["text"], "The tool returned: Rain");
    assert_eq!(r["stop_reason"], "end_turn");
}

#[tokio::test(flavor = "multi_thread")]
async fn responses_api() {
    let base = start(MockMode::Scripted, 0).await;
    let r = post_json(&base, "/v1/responses", json!({"model": "m", "input": "Hello"})).await;
    assert_eq!(r["status"], "completed");
    let out = r["output"].as_array().unwrap();
    let msg = out.iter().find(|o| o["type"] == "message").unwrap();
    assert_eq!(msg["content"][0]["text"], MOCK_REPLY);
    let (status, text) = post(&base, "/v1/responses", json!({"model": "m", "input": "Hello", "stream": true})).await;
    assert_eq!(status, 200);
    let ev = sse(&text);
    assert!(ev.iter().any(|(e, _)| e == "response.output_text.delta"));
    assert_eq!(ev.last().unwrap().0, "response.completed");
}

#[tokio::test(flavor = "multi_thread")]
async fn long_prompt_token_count() {
    let base = start(MockMode::Scripted, 0).await;
    let long: String = (0..6000).map(|i| format!("word{} ", i % 97)).collect();
    let body = json!({"model": "m", "max_tokens": 64, "messages": [{"role": "system", "content": "Be terse."},
        {"role": "user", "content": long}]});
    let r = post_json(&base, "/v1/chat/completions", body.clone()).await;
    let n = r["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    assert_eq!(n, chat_prompt_tokens(&body));
    assert!(n > 12_000 && n < 40_000, "{n}");
    // Anthropic count_tokens agrees with what /v1/messages prefills
    let mb = json!({"model": "m", "max_tokens": 64, "system": "Be terse.", "messages": [{"role": "user", "content": long}]});
    let c = post_json(&base, "/v1/messages/count_tokens", mb.clone()).await["input_tokens"].as_u64().unwrap();
    let conv = serde_json::from_value::<MessagesRequest>(mb.clone()).unwrap().convert(opts()).unwrap();
    assert_eq!(c as usize, lib_encode(&conv.conversation));
    let m = post_json(&base, "/v1/messages", mb).await;
    assert_eq!(m["usage"]["input_tokens"].as_u64().unwrap(), c);
    // over the context window: 400
    let huge: String = (0..40_000).map(|i| format!("w{i} ")).collect();
    let (status, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "messages": [{"role": "user", "content": huge}]})).await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("context window"));
}

#[tokio::test(flavor = "multi_thread")]
async fn limits_and_stops() {
    let base = start(MockMode::Scripted, 0).await;
    let off = json!({"type": "disabled"});
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "thinking": off, "max_tokens": 3,
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(r["usage"]["completion_tokens"], 3);
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "thinking": off, "stop": [" mock"],
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "Hello from the dsx");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 100, "thinking": off, "stop_sequences": [" mock"],
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["stop_reason"], "stop_sequence");
    assert_eq!(r["stop_sequence"], " mock");
    // images need the vision weights: rejected up front by a server without them
    let (status, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "messages": [{"role": "user",
        "content": [{"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]})).await;
    assert_eq!(status, 400);
    assert!(text.contains("vision weights"), "{text}");
}

#[tokio::test(flavor = "multi_thread")]
async fn disconnect_cancels_generation() {
    // echo a ~300-token prompt at 20 ms/token: ~6 s if nobody cancels
    let base = start(MockMode::Echo, 20).await;
    let long: String = (0..250).map(|i| format!("t{i} ")).collect();
    let client = reqwest::Client::new();
    let mut r = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": long}]}))
        .send()
        .await
        .unwrap();
    assert!(r.chunk().await.unwrap().is_some());
    let health = || async { client.get(format!("{base}/health")).send().await.unwrap().json::<Value>().await.unwrap() };
    assert_eq!(health().await["pending"], 1);
    drop(r);
    let t = Instant::now();
    while health().await["pending"] != 0 {
        assert!(t.elapsed() < Duration::from_secs(2), "generation was not cancelled");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let models: Value = client.get(format!("{base}/v1/models")).send().await.unwrap().json().await.unwrap();
    assert_eq!(models["data"][0]["id"], "deepseek-v4.1-flash");
}

// ---- api key

const KEY: &str = "sk-dsx-test-0123456789abcdef";

fn keyed() -> ServerConfig {
    ServerConfig { api_key: Some(KEY.into()), ..ServerConfig::default() }
}

async fn chat_status(base: &str, headers: &[(&str, &str)]) -> (u16, String) {
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]});
    post_h(base, "/v1/chat/completions", body, headers).await
}

#[tokio::test(flavor = "multi_thread")]
async fn api_key_guards_the_api() {
    let base = start_cfg(MockMode::Scripted, 0, keyed()).await;
    let bearer = format!("Bearer {KEY}");

    // no credentials: 401 in the OpenAI envelope, and no generation started
    let (status, text) = chat_status(&base, &[]).await;
    assert_eq!(status, 401, "{text}");
    let e: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(e["error"]["type"], "invalid_request_error");
    assert_eq!(e["error"]["code"], "invalid_api_key");
    let health: Value = reqwest::Client::new().get(format!("{base}/health")).send().await.unwrap().json().await.unwrap();
    assert_eq!(health["pending"], 0);

    // either header, either protocol
    assert_eq!(chat_status(&base, &[("authorization", &bearer)]).await.0, 200);
    assert_eq!(chat_status(&base, &[("x-api-key", KEY)]).await.0, 200);
    let msgs = json!({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello"}]});
    assert_eq!(post_h(&base, "/v1/messages", msgs.clone(), &[("x-api-key", KEY)]).await.0, 200);
    let lower = format!("bearer {KEY}");
    assert_eq!(chat_status(&base, &[("authorization", &lower)]).await.0, 200);

    // wrong key, a prefix of the key, and a bare key without the scheme are all rejected
    assert_eq!(chat_status(&base, &[("authorization", "Bearer nope")]).await.0, 401);
    assert_eq!(chat_status(&base, &[("x-api-key", &KEY[..8])]).await.0, 401);
    assert_eq!(chat_status(&base, &[("authorization", KEY)]).await.0, 401);
    assert_eq!(chat_status(&base, &[("x-api-key", "")]).await.0, 401);

    // Anthropic's error envelope on /v1/messages
    let (status, text) = post(&base, "/v1/messages", msgs).await;
    assert_eq!(status, 401);
    let e: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(e["type"], "error");
    assert_eq!(e["error"]["type"], "authentication_error");

    // the other API surfaces are guarded too
    for (path, body) in [
        ("/v1/responses", json!({"model": "m", "input": "hi"})),
        ("/v1/messages/count_tokens", json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})),
        ("/v1/streams/lookup", json!({})),
        ("/tools", json!({})),
    ] {
        let (status, text) = post(&base, path, body).await;
        assert_eq!(status, 401, "{path}: {text}");
    }
    for path in ["/v1/models", "/props", "/slots", "/tools"] {
        assert_eq!(get(&base, path).await, 401, "{path}");
    }

    // health stays open (tunnel health checks) and the UI shell loads so its key field is reachable
    assert_eq!(get(&base, "/health").await, 200);
    assert_eq!(get(&base, "/v1/health").await, 200);
    assert_eq!(get(&base, "/").await, 200);
    assert_eq!(get(&base, "/_app/immutable/entry/start.js").await, 404, "assets need no key, missing ones are just missing");
}

#[tokio::test(flavor = "multi_thread")]
async fn no_api_key_leaves_the_api_open() {
    // the default: no key configured, every request is served (as before the flag existed)
    let base = start(MockMode::Scripted, 0).await;
    assert_eq!(chat_status(&base, &[]).await.0, 200);
    assert_eq!(chat_status(&base, &[("authorization", "Bearer whatever")]).await.0, 200);
    // an empty --api-key is not a lock with no key, it is no lock at all
    let base = start_cfg(MockMode::Scripted, 0, ServerConfig { api_key: Some("  ".into()), ..ServerConfig::default() }).await;
    assert_eq!(chat_status(&base, &[]).await.0, 200);
}

#[tokio::test(flavor = "multi_thread")]
async fn large_request_bodies_are_accepted() {
    // base64 images make multi-MB requests; axum's default 2 MB body limit used to reject them with 413
    let base = start(MockMode::Scripted, 0).await;
    let big = "a ".repeat(4 * 1024 * 1024); // 8 MB of text
    let body = json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": big}]});
    let (status, text) = post(&base, "/v1/chat/completions", body).await;
    assert_ne!(status, 413, "{}", &text[..text.len().min(200)]);
}

/// Prompt tokens an engine served from its cache reach the client's usage (streamed and not), capped at the prompt
/// length; an engine that does not report it gives 0.
#[tokio::test(flavor = "multi_thread")]
async fn openai_usage_reports_cached_prompt_tokens() {
    let msgs = json!([{"role": "user", "content": "Hello"}]);
    for (cached, want) in [(None, 0u64), (Some(3usize), 3), (Some(1_000_000), u64::MAX)] {
        let base = start_full(MockMode::Scripted, 0, ServerConfig::default(), cached).await;
        let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "messages": msgs})).await;
        let prompt = r["usage"]["prompt_tokens"].as_u64().unwrap();
        let want = want.min(prompt);
        assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(want), "{cached:?}: {}", r["usage"]);
        let (status, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "stream": true,
            "stream_options": {"include_usage": true}, "messages": msgs})).await;
        assert_eq!(status, 200);
        let ev = sse(&text);
        let usage = ev.iter().rev().find(|(_, d)| d["usage"].is_object()).map(|(_, d)| d["usage"].clone()).unwrap();
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(want), "{cached:?} stream: {usage}");
        let content: String = ev.iter().filter_map(|(_, d)| d["choices"].get(0)?["delta"]["content"].as_str().map(String::from)).collect();
        assert_eq!(content, MOCK_REPLY);
    }
}

/// The first protocol event (role chunk / message_start / response.created) is not held back while the engine reads
/// the prompt: with or without cache reporting it arrives long before a slow first token (review of 0bce367).
#[tokio::test(flavor = "multi_thread")]
async fn first_event_is_not_delayed_by_prefill() {
    for cached in [None, Some(3usize)] {
        // 1500 ms before each token stands in for a long prompt read
        let base = start_full(MockMode::Scripted, 1500, ServerConfig::default(), cached).await;
        let t0 = std::time::Instant::now();
        let mut r = reqwest::Client::new()
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({"model": "m", "stream": true, "max_tokens": 1, "messages": [{"role": "user", "content": "Hello"}]}))
            .send()
            .await
            .unwrap();
        let mut buf = String::new();
        while !buf.contains("data: {") {
            let chunk = r.chunk().await.unwrap().expect("stream ended before any data event");
            buf += &String::from_utf8_lossy(&chunk);
        }
        let ms = t0.elapsed().as_millis();
        assert!(ms < 1000, "{cached:?}: first data event after {ms} ms");
        let first = buf.split("data: ").nth(1).unwrap().split("\n\n").next().unwrap();
        let v: Value = serde_json::from_str(first).unwrap();
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant", "{cached:?}: {first}");
    }
}

/// An engine failure during a streamed request ends the stream with the protocol's error event, not a normal finish
///; non-streamed requests get HTTP 500 as before.
#[tokio::test(flavor = "multi_thread")]
async fn stream_reports_engine_errors() {
    for fail_after in [0usize, 2] {
        let base = start_mock(MockMode::Scripted, 0, ServerConfig::default(), None, Some(fail_after)).await;
        let msgs = json!([{"role": "user", "content": "Hello"}]);
        let (status, _) = post(&base, "/v1/chat/completions", json!({"model": "m", "messages": msgs})).await;
        assert_eq!(status, 500, "non-stream after {fail_after}");
        for (path, body) in [
            ("/v1/chat/completions", json!({"model": "m", "stream": true, "messages": msgs})),
            ("/v1/messages", json!({"model": "m", "stream": true, "max_tokens": 50, "messages": msgs})),
            ("/v1/responses", json!({"model": "m", "stream": true, "input": "Hello"})),
        ] {
            let (status, text) = post(&base, path, body).await;
            assert_eq!(status, 200, "{path}");
            let ev = sse(&text);
            let last = &ev.last().unwrap();
            let is_err = last.0 == "error" || last.1.get("error").is_some();
            assert!(is_err, "{path} after {fail_after}: last event {last:?}");
            assert!(last.1.to_string().contains("mock engine failure"), "{path}: {last:?}");
            assert!(!text.contains("[DONE]"), "{path}: [DONE] after an error");
            assert!(!text.contains("\"finish_reason\":\"stop\""), "{path}: normal finish after an error");
            assert!(!text.contains("message_stop"), "{path}: message_stop after an error");
            assert!(!text.contains("response.completed"), "{path}: response.completed after an error");
        }
    }
}

/// An engine that reports `n` prompt tokens served from a cache, then replies like the scripted mock.
struct CachedMock {
    inner: MockEngine,
    n: usize,
}

impl Engine for CachedMock {
    fn generate(&mut self, prompt: &[u32], p: &dsx_core::server::GenParams, emit: &mut dyn FnMut(u32) -> bool) -> anyhow::Result<dsx_core::server::Finish> {
        self.inner.generate(prompt, p, emit)
    }
    fn generate_reporting(&mut self, prompt: &[u32], p: &dsx_core::server::GenParams, cached: &mut dyn FnMut(usize), emit: &mut dyn FnMut(u32) -> bool) -> anyhow::Result<dsx_core::server::Finish> {
        cached(self.n);
        self.inner.generate(prompt, p, emit)
    }
}

async fn start_cached(n: usize) -> String {
    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || Ok(Box::new(CachedMock { inner: MockEngine::new(t2, MockMode::Scripted), n }) as Box<dyn Engine>)).unwrap();
    let st = AppState::new(engine, tok, ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(dsx_core::server::serve(listener, st));
    base
}

#[tokio::test]
async fn usage_reports_cached_prompt_tokens() {
    let base = start_cached(7).await;
    let msgs = json!([{"role": "user", "content": "Hello there, how are you today?"}]);
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "messages": msgs})).await;
    assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
    assert_eq!(r["usage"]["prompt_cache_hit_tokens"], 7);
    assert_eq!(r["usage"]["prompt_cache_miss_tokens"].as_u64().unwrap() + 7, r["usage"]["prompt_tokens"].as_u64().unwrap());
    let (_, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "stream": true,
        "stream_options": {"include_usage": true}, "messages": msgs})).await;
    let u = sse(&text).into_iter().filter_map(|(_, d)| d.get("usage").filter(|u| u.is_object()).cloned()).last().unwrap();
    assert_eq!(u["prompt_cache_hit_tokens"], 7);
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 7);
    let m = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 64, "messages": msgs})).await;
    assert_eq!(m["usage"]["cache_read_input_tokens"], 7);
}

/// A batch engine for the planned stop: every sequence echoes its prompt over and over, one token per step, and it
/// notes what is called in which order.
struct NotedBatch {
    room: usize,
    step: Duration,
    save: Duration,
    seqs: std::collections::BTreeMap<u64, Vec<u32>>,
    n: usize,
    notes: Arc<std::sync::Mutex<Vec<String>>>,
}

impl BatchEngine for NotedBatch {
    fn has_room(&self) -> bool {
        self.seqs.len() < self.room
    }
    fn start(&mut self, id: u64, prompt: &[u32], _: &GenParams) -> anyhow::Result<()> {
        self.seqs.insert(id, prompt.to_vec());
        Ok(())
    }
    fn step(&mut self) -> anyhow::Result<Vec<(u64, u32)>> {
        std::thread::sleep(self.step);
        self.n += 1;
        Ok(self.seqs.iter().map(|(&id, p)| (id, p[self.n % p.len()])).collect())
    }
    fn finish(&mut self, id: u64) {
        self.seqs.remove(&id);
        self.notes.lock().unwrap().push(format!("finish {id}"));
    }
    fn stop(&mut self, until: Instant) {
        self.notes.lock().unwrap().push(format!("stop, {} running", self.seqs.len()));
        std::thread::sleep(self.save.min(until.saturating_duration_since(Instant::now())));
        self.notes.lock().unwrap().push("saved".into());
    }
}

async fn start_noted(room: usize, step_ms: u64, save_ms: u64) -> (String, EngineHandle, Arc<std::sync::Mutex<Vec<String>>>) {
    let notes = Arc::new(std::sync::Mutex::new(vec![]));
    let n = notes.clone();
    let engine = EngineHandle::spawn_batch(move || {
        Ok(Box::new(NotedBatch { room, step: Duration::from_millis(step_ms), save: Duration::from_millis(save_ms), seqs: Default::default(), n: 0, notes: n }) as Box<dyn BatchEngine>)
    })
    .unwrap();
    let st = AppState::new(engine.clone(), tokenizer(), ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(dsx_core::server::serve(listener, st));
    (base, engine, notes)
}

async fn pending(e: &EngineHandle, n: usize) {
    let t = Instant::now();
    while e.pending() != n {
        assert!(t.elapsed() < Duration::from_secs(5), "{} pending, not {n}", e.pending());
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn three_streams() -> [(&'static str, Value); 3] {
    let msgs = json!([{"role": "user", "content": "Hello there"}]);
    [
        ("/v1/chat/completions", json!({"model": "m", "stream": true, "messages": msgs})),
        ("/v1/messages", json!({"model": "m", "stream": true, "max_tokens": 5000, "messages": msgs})),
        ("/v1/responses", json!({"model": "m", "stream": true, "input": "Hello there"})),
    ]
}

/// A planned stop: replies in progress end with the protocol's error event, never like a finished or a cut-off-at-the-
/// limit reply; requests that wait or come later get a 503 to try again; only then the engine saves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn planned_stop_ends_replies_with_a_retryable_error_and_then_saves() {
    let (base, engine, notes) = start_noted(4, 10, 300).await;
    let mut running = vec![];
    for (path, body) in three_streams() {
        let base = base.clone();
        running.push(tokio::spawn(async move { (path, post(&base, path, body).await) }));
    }
    let plain = |path: &'static str, body: Value| {
        let base = base.clone();
        tokio::spawn(async move { reqwest::Client::new().post(format!("{base}{path}")).json(&body).send().await.unwrap() })
    };
    let msgs = json!([{"role": "user", "content": "Hello there"}]);
    let whole = plain("/v1/chat/completions", json!({"model": "m", "messages": msgs}));
    pending(&engine, 4).await;
    // a fifth one waits for a place
    let queued = plain("/v1/messages", json!({"model": "m", "max_tokens": 5000, "messages": msgs}));
    pending(&engine, 5).await;
    tokio::time::sleep(Duration::from_millis(100)).await;

    let e = engine.clone();
    let stop = tokio::task::spawn_blocking(move || e.stop(Duration::from_secs(10)));
    while !engine.stopping() {
        tokio::task::yield_now().await;
    }
    let late = plain("/v1/chat/completions", json!({"model": "m", "stream": true, "messages": msgs}));
    assert!(stop.await.unwrap(), "the engine was done in time");

    for r in running {
        let (path, (status, text)) = r.await.unwrap();
        assert_eq!(status, 200, "{path}");
        let ev = sse(&text);
        assert!(ev.len() > 3, "{path}: it was being written");
        let (name, last) = ev.last().unwrap();
        match path {
            "/v1/chat/completions" => assert_eq!((name.as_str(), &last["error"]["code"], &last["error"]["type"]), ("", &json!("server_stopping"), &json!("server_error"))),
            "/v1/messages" => assert_eq!((name.as_str(), &last["type"], &last["error"]["type"]), ("error", &json!("error"), &json!("overloaded_error"))),
            _ => assert_eq!((name.as_str(), &last["type"], &last["code"]), ("error", &json!("error"), &json!("server_stopping"))),
        }
        assert!(last.to_string().contains("send the request again"));
        for never in ["[DONE]", "\"finish_reason\":\"", "message_stop", "\"stop_reason\":\"", "response.completed", "response.incomplete"] {
            assert!(!text.contains(never), "{path}: {never} in a cut reply");
        }
    }
    for (name, r) in [("whole", whole), ("queued", queued), ("late", late)] {
        let r = r.await.unwrap();
        assert_eq!((r.status().as_u16(), r.headers().get("retry-after").map(|v| v.to_str().unwrap())), (503, Some("120")), "{name}");
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["type"], if name == "queued" { "overloaded_error" } else { "server_error" }, "{name}: {v}");
    }
    assert_eq!(engine.pending(), 0);
    let notes = notes.lock().unwrap();
    assert_eq!(notes[..4].iter().filter(|n| n.starts_with("finish")).count(), 4, "{notes:?}");
    assert_eq!(notes[4..], ["stop, 0 running", "saved"], "{notes:?}");
}

/// An engine whose background work goes on until a request arrives or the server stops.
struct MakesWay(dsx_core::server::Calls, bool);

impl BatchEngine for MakesWay {
    fn has_room(&self) -> bool {
        !self.1
    }
    fn start(&mut self, _: u64, _: &[u32], _: &GenParams) -> anyhow::Result<()> {
        self.1 = true;
        Ok(())
    }
    fn step(&mut self) -> anyhow::Result<Vec<(u64, u32)>> {
        Ok(vec![])
    }
    fn finish(&mut self, _: u64) {
        self.1 = false;
    }
    fn take_ended(&mut self) -> Vec<(u64, dsx_core::server::Finish)> {
        if self.1 { vec![(1, dsx_core::server::Finish::Stop)] } else { vec![] }
    }
    fn idle(&mut self) -> bool {
        let t = Instant::now();
        while !self.0.any() && t.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(1));
        }
        false
    }
    fn attach(&mut self, calls: dsx_core::server::Calls) {
        self.0 = calls;
    }
}

/// Background work sees a request that arrives while it runs (an idle save stops then).
#[tokio::test(flavor = "multi_thread")]
async fn idle_work_sees_a_request_arrive() {
    let engine = EngineHandle::spawn_batch(|| Ok(Box::new(MakesWay(Default::default(), false)) as Box<dyn BatchEngine>)).unwrap();
    // long enough for `idle` to be at it
    tokio::time::sleep(Duration::from_millis(600)).await;
    let t = Instant::now();
    let p = GenParams { max_new: 5, temperature: 0.0, top_p: 1.0, seed: None, stop_token_ids: vec![], hesitation: None, thinking_budget: None, images: Default::default() };
    let mut rx = engine.submit("a".into(), vec![1, 2], p).unwrap();
    while !matches!(rx.recv().await.expect("an answer"), dsx_core::server::Event::Done { .. }) {}
    assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
}

/// ... and a planned stop, which saves with a time limit of its own.
#[tokio::test(flavor = "multi_thread")]
async fn idle_work_sees_a_stop() {
    let engine = EngineHandle::spawn_batch(|| Ok(Box::new(MakesWay(Default::default(), false)) as Box<dyn BatchEngine>)).unwrap();
    tokio::time::sleep(Duration::from_millis(600)).await;
    let t = Instant::now();
    assert!(tokio::task::spawn_blocking(move || engine.stop(Duration::from_secs(10))).await.unwrap());
    assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
}

/// Releases ten seats, 100 ms each: while nothing runs (`idle`), or in the step of a request.
struct Releases(dsx_core::server::Calls, Arc<std::sync::atomic::AtomicUsize>, MakesWay);

impl Releases {
    fn release(&self, idle: bool) {
        for _ in self.0.until(idle, (0..10).collect()) {
            std::thread::sleep(Duration::from_millis(100));
            self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

impl BatchEngine for Releases {
    fn has_room(&self) -> bool {
        self.2.has_room()
    }
    fn start(&mut self, id: u64, p: &[u32], g: &GenParams) -> anyhow::Result<()> {
        self.2.start(id, p, g)
    }
    fn step(&mut self) -> anyhow::Result<Vec<(u64, u32)>> {
        self.release(false);
        Ok(vec![])
    }
    fn finish(&mut self, id: u64) {
        self.2.finish(id)
    }
    fn take_ended(&mut self) -> Vec<(u64, dsx_core::server::Finish)> {
        self.2.take_ended()
    }
    fn idle(&mut self) -> bool {
        self.release(true);
        false
    }
    fn attach(&mut self, calls: dsx_core::server::Calls) {
        self.0 = calls;
    }
}

/// Seats released one after the other: a request comes between two of them when nothing ran, a stop always does.
#[tokio::test(flavor = "multi_thread")]
async fn a_call_comes_between_two_seats() {
    use std::sync::atomic::Ordering::SeqCst;
    let made = || {
        let n = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let k = n.clone();
        (EngineHandle::spawn_batch(move || Ok(Box::new(Releases(Default::default(), k, MakesWay(Default::default(), false))) as Box<dyn BatchEngine>)).unwrap(), n)
    };
    let p = || GenParams { max_new: 5, temperature: 0.0, top_p: 1.0, seed: None, stop_token_ids: vec![], hesitation: None, thinking_budget: None, images: Default::default() };
    let began = |n: Arc<std::sync::atomic::AtomicUsize>, from: usize| async move {
        while n.load(SeqCst) <= from {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    // in `idle`: the request gets its step (all ten, though it counts as pending itself) after at most two more
    let (engine, n) = made();
    began(n.clone(), 0).await;
    let mut rx = engine.submit("a".into(), vec![1, 2], p()).unwrap();
    while !matches!(rx.recv().await.expect("an answer"), dsx_core::server::Event::Done { .. }) {}
    let all = n.load(SeqCst);
    assert!((11..=13).contains(&all), "{all}");
    // a stop, in a step
    let (engine, n) = made();
    let _rx = engine.submit("a".into(), vec![1, 2], p()).unwrap();
    began(n.clone(), 0).await;
    let t = Instant::now();
    assert!(tokio::task::spawn_blocking(move || engine.stop(Duration::from_secs(10))).await.unwrap());
    assert!(t.elapsed() < Duration::from_millis(500) && n.load(SeqCst) < 5, "{:?}, {}", t.elapsed(), n.load(SeqCst));
}

/// The time limit: a save that takes too long, and a step that never ends, do not hold the stop up.
#[tokio::test(flavor = "multi_thread")]
async fn planned_stop_keeps_its_time_limit() {
    let (_, engine, notes) = start_noted(1, 10, 60_000).await;
    let t = Instant::now();
    let e = engine.clone();
    assert!(tokio::task::spawn_blocking(move || e.stop(Duration::from_millis(500))).await.unwrap());
    assert!(t.elapsed() >= Duration::from_millis(450) && t.elapsed() < Duration::from_millis(1400), "{:?}", t.elapsed());
    assert_eq!(*notes.lock().unwrap(), ["stop, 0 running", "saved"]);

    let (base, engine, notes) = start_noted(1, 60_000, 0).await;
    let r = tokio::spawn(async move { post(&base, "/v1/responses", json!({"model": "m", "input": "Hello"})).await });
    pending(&engine, 1).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let t = Instant::now();
    let e = engine.clone();
    assert!(!tokio::task::spawn_blocking(move || e.stop(Duration::from_millis(200))).await.unwrap());
    assert!(t.elapsed() < Duration::from_millis(2000), "{:?}", t.elapsed());
    assert!(notes.lock().unwrap().is_empty() && !r.is_finished());
    r.abort();
}

/// The same for an engine that runs one request at a time.
#[tokio::test(flavor = "multi_thread")]
async fn planned_stop_of_a_single_engine() {
    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || {
        let mut m = MockEngine::new(t2, MockMode::Scripted);
        m.delay = Duration::from_millis(100);
        Ok(Box::new(m) as Box<dyn Engine>)
    })
    .unwrap();
    let st = AppState::new(engine.clone(), tok, ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(dsx_core::server::serve(listener, st));
    let mut running = vec![];
    for (path, body) in three_streams().into_iter().take(2) {
        let base = base.clone();
        running.push(tokio::spawn(async move { post(&base, path, body).await.1 }));
    }
    pending(&engine, 2).await;
    tokio::time::sleep(Duration::from_millis(250)).await;
    let e = engine.clone();
    assert!(tokio::task::spawn_blocking(move || e.stop(Duration::from_secs(5))).await.unwrap());
    for r in running {
        let text = r.await.unwrap();
        assert!(sse(&text).last().unwrap().1.to_string().contains("send the request again"), "{text}");
    }
    assert_eq!(engine.pending(), 0);
}

/// Capture the actual token IDs and per-request sampling state at the HTTP/engine boundary.
struct Capture(std::sync::mpsc::Sender<(Vec<u32>, GenParams)>);

impl Engine for Capture {
    fn generate(&mut self, prompt: &[u32], p: &GenParams, _: &mut dyn FnMut(u32) -> bool) -> anyhow::Result<dsx_core::server::Finish> {
        self.0.send((prompt.to_vec(), p.clone()))?;
        Ok(dsx_core::server::Finish::Stop)
    }
}

#[tokio::test]
async fn exact_effort_prompt_and_budget_on_all_routes() {
    let (tx, rx) = std::sync::mpsc::channel();
    let engine = EngineHandle::spawn(move || Ok(Box::new(Capture(tx)))).unwrap();
    let tok = tokenizer();
    let cfg = ServerConfig { reasoning_effort_default: Some("25".parse().unwrap()), thinking_budget: 2, ..Default::default() };
    let st = AppState::new(engine, tok.clone(), cfg).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(dsx_core::server::serve(listener, st));
    let chat = "/v1/chat/completions";
    let messages = json!([{"role":"user","content":"Hello"}]);
    let check = |score: u8, budget: bool| {
        let (ids, params) = rx.try_recv().unwrap();
        assert_eq!(params.thinking_budget.is_some(), budget);
        let text = tok.decode(&ids, false).unwrap();
        if score == 0 {
            assert!(!text.contains("Reasoning Effort:"));
            assert!(text.ends_with("</think>"));
        } else {
            assert_eq!(text, format!("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: {score} (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hello<｜Assistant｜><think>"));
            assert_eq!(ids.last(), tok.token_to_id("<think>").as_ref());
        }
        ids
    };
    for n in [1, 25, 50, 75, 100] {
        post_json(&base, chat, json!({"messages":messages,"reasoning_effort":n})).await;
        let ids = check(n, true);
        post_json(&base, chat, json!({"messages":messages,"chat_template_kwargs":{"reasoning_effort":n.to_string()}})).await;
        assert_eq!(ids, check(n, true));
        let reply = post_json(&base, "/v1/responses", json!({"input":"Hello","reasoning":{"effort":n},"max_thinking_tokens":0})).await;
        assert_eq!(reply["reasoning"]["effort"], n);
        assert_eq!(ids, check(n, false));
    }
    for (alias, n) in [("none",0),("minimal",50),("low",50),("medium",75),("high",75),("xhigh",75),("ultra",100),("max",100)] {
        post_json(&base, chat, json!({"messages":messages,"reasoning_effort":alias})).await;
        check(n, n != 0);
    }
    post_json(&base, chat, json!({"messages":messages,"thinking_token_budget":0})).await;
    check(25, false);
    post_json(&base, chat, json!({"messages":messages,"thinking":false,"reasoning_effort":1})).await;
    check(0, false);
    post_json(&base, "/v1/messages", json!({"messages":messages,"max_tokens":20,"max_thinking_tokens":1})).await;
    check(25, true);
}

#[tokio::test]
async fn bad_effort_and_budget_return_400() {
    let base = start(MockMode::Scripted, 0).await;
    let messages = json!([{"role":"user","content":"Hello"}]);
    for n in [json!(0), json!(101), json!(-5), json!("abc"), json!(1.5), json!("0"), json!("101")] {
        for (path, body) in [
            ("/v1/chat/completions", json!({"messages":messages,"reasoning_effort":n})),
            ("/v1/chat/completions", json!({"messages":messages,"chat_template_kwargs":{"reasoning_effort":n}})),
            ("/v1/responses", json!({"input":"Hello","reasoning":{"effort":n}})),
        ] {
            let (status, text) = post(&base, path, body).await;
            assert_eq!(status, 400, "{text}");
            assert!(text.contains("1..=100"), "{text}");
        }
    }
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        let (status, text) = post(&base, path, json!({"thinking_token_budget":-1})).await;
        assert_eq!(status, 400);
        assert!(text.contains("thinking_token_budget"), "{text}");
    }
}

#[tokio::test]
async fn responses_stream_echoes_numeric_effort() {
    let base = start(MockMode::Scripted, 0).await;
    let (status, text) = post(&base, "/v1/responses", json!({"input":"Hello","reasoning":{"effort":"25"},"stream":true})).await;
    assert_eq!(status, 200, "{text}");
    let events = sse(&text);
    let snapshots: Vec<_> = events.iter().filter_map(|(_, v)| v.get("response")).collect();
    assert!(snapshots.len() >= 2);
    for response in snapshots {
        assert_eq!(response["reasoning"]["effort"], 25);
    }
}
