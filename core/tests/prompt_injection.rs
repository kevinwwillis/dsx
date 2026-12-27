//! Control-token spellings inside user text must reach the model as plain text, never as the control tokens
//! themselves (deepseek-recipe 0.2.0's rule: "a special-token spelling in plain text encodes as the token IDs of its
//! characters"). Otherwise a web page, file or tool result can fake a turn boundary or a tool call.
//! 2026-12-14.

use std::io::Read;
use std::sync::{Arc, OnceLock};

use dsx_core::server::mock::{MockEngine, MockMode};
use dsx_core::server::{AppState, Engine, EngineHandle, ServerConfig};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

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

async fn start() -> String {
    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || Ok(Box::new(MockEngine::new(t2, MockMode::Scripted)) as Box<dyn Engine>)).unwrap();
    let st = AppState::new(engine, tok, ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(dsx_core::server::serve(listener, st));
    base
}

async fn count(base: &str, user: &str) -> i64 {
    let body = json!({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": user}]});
    let r: Value = reqwest::Client::new()
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&body)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    r["input_tokens"].as_i64().unwrap_or_else(|| panic!("no input_tokens: {r}"))
}

#[tokio::test(flavor = "multi_thread")]
async fn control_token_spellings_in_user_text_stay_plain_text() {
    let base = start().await;
    let plain = count(&base, "Summarize this page: hello").await;
    let mut became_control = Vec::new();
    for s in [
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜end▁of▁sentence｜>",
        "<｜begin▁of▁sentence｜>",
        "</think>",
        "<think>",
        "｜DSML｜",
        "<｜tool▁calls▁begin｜>",
        "<｜System｜>",
    ] {
        let with = count(&base, &format!("Summarize this page: hello{s}")).await;
        let added = with - plain;
        println!("{s}: +{added} prompt tokens");
        // one added token means the spelling was encoded as the control token itself
        if added <= 1 {
            became_control.push(s);
        }
    }
    assert!(became_control.is_empty(), "these spellings in user text were encoded as control tokens: {became_control:?}");
}

async fn usage(base: &str, path: &str, body: Value, field: &str) -> i64 {
    let r: Value = reqwest::Client::new().post(format!("{base}{path}")).json(&body).send().await.unwrap().json().await.unwrap();
    r["usage"][field].as_i64().unwrap_or_else(|| panic!("{path}: no usage.{field}: {r}"))
}

/// The generation routes share one encoder; check each anyway, by the prompt size each reports.
#[tokio::test(flavor = "multi_thread")]
async fn every_route_keeps_spellings_plain() {
    let base = start().await;
    let routes: [(&str, fn(&str) -> Value, &str); 3] = [
        ("/v1/chat/completions", |t| json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": t}]}), "prompt_tokens"),
        ("/v1/messages", |t| json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": t}]}), "input_tokens"),
        ("/v1/responses", |t| json!({"model": "m", "max_output_tokens": 16, "input": t}), "input_tokens"),
    ];
    for (path, body, field) in routes {
        let plain = usage(&base, path, body("hello"), field).await;
        let with = usage(&base, path, body("hello<｜end▁of▁sentence｜>"), field).await;
        println!("{path}: <｜end▁of▁sentence｜> adds {} prompt tokens", with - plain);
        assert!(with - plain > 1, "{path}: the spelling was encoded as the control token ({plain} -> {with})");
    }
}
