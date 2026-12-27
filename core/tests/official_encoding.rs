//! dsx's prompt encoding against DeepSeek's own: `tests/data/official-encoding/expected.json` holds the text and
//! token ids that the DeepSeek-V4.1-Flash-1214 repository's `encoding/encoding.py` (`encode_messages` +
//! `tokenize_prompt`) gives for each chat request in `cases.json` (generator: `gen.py` there). The cases cover
//! thinking on and off, reasoning efforts, earlier reasoning with and without tools, tool calls and results, a
//! mid-conversation system message, CJK and emoji, grounding tokens in history, and control-token spellings in
//! user, system, assistant, tool-result and tool-schema text, the OpenAI effort names, parallel tool calls with
//! results out of order, argument types, agent loops and content parts. 2026-12-14.
//!
//! Two known differences from encoding.py, both in deepseek-recipe 0.2.0 and not covered here:
//! - grounding-token spellings (`<｜ref｜>`, `<｜box｜>`, ...) inside tool-call arguments in history stay plain text
//!   here; encoding.py treats them as assistant output and encodes the grounding tokens;
//! - without `tools` in the request, an assistant message after the last user message (a trailing assistant
//!   message, or a tool loop sent without its tools) loses its reasoning here; encoding.py keeps it.

use std::io::Read;
use std::sync::{Arc, OnceLock};

use deepseek_recipe::openai::ChatCompletionRequest;
use deepseek_recipe::request::ProtocolRequest;
use deepseek_recipe_encoding::PromptEncoding;
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use dsx_core::server::mock::{MockEngine, MockMode};
use dsx_core::server::{AppState, Engine, EngineHandle, ServerConfig, encode};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

const IMAGE_ID: u32 = 129264;

/// The bundled V4.1 tokenizer JSON: the 1017/1214 tokenizer except that id 129264 is spelled `<｜image｜>`.
fn tokenizer_json() -> String {
    static J: OnceLock<String> = OnceLock::new();
    J.get_or_init(|| {
        let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-v41.json.gz")).unwrap();
        let mut json = String::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_string(&mut json).unwrap();
        json
    })
    .clone()
}

/// The 1017 and 1214 tokenizers (and DeepSeek's encoding.py) spell the image token `<｜deepseek_image｜>`.
fn production_spelled_tokenizer() -> Tokenizer {
    let json = tokenizer_json().replace("\"<｜image｜>\"", "\"<｜deepseek_image｜>\"");
    let tok: Tokenizer = json.parse().unwrap();
    assert_eq!(tok.id_to_token(IMAGE_ID).as_deref(), Some("<｜deepseek_image｜>"));
    tok
}

fn state(tok: Tokenizer, cfg: ServerConfig) -> anyhow::Result<Arc<AppState>> {
    let tok = Arc::new(tok);
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || Ok(Box::new(MockEngine::new(t2, MockMode::Scripted)) as Box<dyn Engine>)).unwrap();
    AppState::new(engine, tok, cfg)
}

/// What the server prefills for a chat request: (prompt ids, number of images).
fn server_ids(st: &AppState, req: &Value) -> Result<(Vec<u32>, usize), String> {
    let r: ChatCompletionRequest = serde_json::from_value(req.clone()).map_err(|e| e.to_string())?;
    let model = r.model.clone();
    let conv = r.convert(st.conversion_options(&model)).map_err(|e| format!("{e:?}"))?;
    let (ids, images) = encode(st, &conv).map_err(|e| format!("{e:?}"))?;
    Ok((ids, images.len()))
}

#[test]
fn matches_deepseek_encoding_py() {
    let doc: Value = serde_json::from_str(include_str!("data/official-encoding/expected.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_str(include_str!("data/official-encoding/cases.json")).unwrap();
    // the production spelling, as the server runs; text-only prompts encode the same with either spelling
    let st = state(production_spelled_tokenizer(), ServerConfig::default()).unwrap();
    let mut failed = Vec::new();
    for (case, want) in cases.iter().zip(doc["cases"].as_array().unwrap()) {
        let name = case["name"].as_str().unwrap();
        assert_eq!(want["name"], name);
        let want_ids: Vec<u32> = serde_json::from_value(want["ids"].clone()).unwrap();
        let r: ChatCompletionRequest = serde_json::from_value(case["request"].clone()).unwrap();
        let model = r.model.clone();
        let conv = r.convert(st.conversion_options(&model)).unwrap();
        let text = DeepseekV41Encoding::new().render_conversation(&conv.conversation).prompt;
        let (ids, _) = server_ids(&st, &case["request"]).unwrap();
        let text_ok = text == want["text"].as_str().unwrap();
        println!("{name}: {} ids, ids {}, text {}", ids.len(), if ids == want_ids { "match" } else { "DIFFER" }, if text_ok { "match" } else { "DIFFER" });
        if ids != want_ids || !text_ok {
            if !text_ok {
                println!("  dsx:      {text:?}\n  deepseek: {:?}", want["text"].as_str().unwrap());
            }
            failed.push(name.to_string());
        }
    }
    assert!(failed.is_empty(), "differs from DeepSeek's encoding.py: {failed:?}");
}

fn png_data_url() -> String {
    use base64::Engine as _;
    let img = image::RgbImage::from_fn(64, 48, |x, y| image::Rgb([(x * 4) as u8, (y * 5) as u8, 128]));
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png).unwrap();
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png.into_inner()))
}

/// An image request with the production tokenizer: the placeholder must be the tokenizer's image token, and image
/// spellings typed as text stay text.
#[test]
fn image_request_with_production_tokenizer() {
    let cfg = ServerConfig { vision: true, ..ServerConfig::default() };
    for (label, tok) in [("production <｜deepseek_image｜>", production_spelled_tokenizer()), ("bundled <｜image｜>", tokenizer_json().parse().unwrap())] {
        let st = state(tok, cfg.clone()).unwrap();
        let req = json!({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this? <｜image｜> <｜deepseek_image｜>"},
            {"type": "image_url", "image_url": {"url": png_data_url()}}]}]});
        let (ids, n_images) = server_ids(&st, &req).unwrap_or_else(|e| panic!("{label}: {e}"));
        let n_placeholder = ids.iter().filter(|&&t| t == IMAGE_ID).count();
        println!("{label}: {} ids, {n_images} image, {n_placeholder} image-token ids", ids.len());
        assert_eq!(n_images, 1, "{label}");
        // one image span, all image-token ids contiguous: the typed spellings added none
        let first = ids.iter().position(|&t| t == IMAGE_ID).unwrap();
        assert!(ids[first..first + n_placeholder].iter().all(|&t| t == IMAGE_ID), "{label}: image-token ids outside the image span");
        assert!(n_placeholder > 1, "{label}");
    }
}

/// A tokenizer without a control token the template writes is refused at startup, not per request.
#[test]
fn startup_refuses_a_tokenizer_missing_a_template_token() {
    let json = tokenizer_json().replace("\"<｜latest_reminder｜>\"", "\"<｜not_the_reminder｜>\"");
    let err = state(json.parse().unwrap(), ServerConfig::default()).err().expect("AppState::new accepted the tokenizer");
    assert!(err.to_string().contains("<｜latest_reminder｜>"), "{err}");
}
