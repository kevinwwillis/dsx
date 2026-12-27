//! dsx-server and stop signals, as a process of its own with the mock engine: what a client sees and how it exits
//! (`--chat-pool-dir`). What the GPU engine saves then is tested with a model.
#![cfg(unix)]

use std::io::{BufRead, BufReader, Read};
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

struct Server {
    child: Child,
    base: String,
    dir: PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Server {
    /// `delay_ms` a token; `pool`: with a chat pool and these options.
    fn start(name: &str, delay_ms: u64, pool: Option<&[&str]>) -> Server {
        let dir = std::env::temp_dir().join(format!("dsx-stop-signal-{}-{name}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../core/tests/data/tokenizer-v41.json.gz")).unwrap();
        let mut tok = Vec::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut tok).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok).unwrap();
        let mut c = Command::new(env!("CARGO_BIN_EXE_dsx-server"));
        c.args(["--mock", "--mock-echo", "--host", "127.0.0.1", "--port", "0", "--mock-delay-ms", &delay_ms.to_string()]).arg("--tokenizer").arg(dir.join("tokenizer.json"));
        if let Some(options) = pool {
            c.args(["--parallel", "2", "--chat-pool-dir"]).arg(&dir).args(options);
        }
        let mut child = c.env("RUST_LOG", "info").env("NO_COLOR", "1").stdout(Stdio::piped()).spawn().unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap()).lines();
        let base = loop {
            let l = out.next().expect("it says where it listens").unwrap();
            if let Some(a) = l.split("listening on ").nth(1) {
                break a.split_whitespace().next().unwrap().to_string();
            }
        };
        std::thread::spawn(move || out.for_each(drop));
        Server { child, base, dir }
    }

    fn signal(&self, name: &str) {
        assert!(Command::new("kill").args([name, &self.child.id().to_string()]).status().unwrap().success());
    }

    fn exit(&mut self, within: Duration) -> ExitStatus {
        let t = Instant::now();
        loop {
            if let Some(s) = self.child.try_wait().unwrap() {
                return s;
            }
            assert!(t.elapsed() < within, "still running after {within:?}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// A streamed chat reply up to its first text; the rest comes from `rest`.
    async fn chat(&self) -> (reqwest::Response, String) {
        let body = json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "one two three ".repeat(400)}]});
        let mut r = reqwest::Client::new().post(format!("{}/v1/chat/completions", self.base)).json(&body).send().await.unwrap();
        let mut text = String::new();
        while text.matches("data: ").count() < 3 {
            text += &String::from_utf8_lossy(&r.chunk().await.unwrap().expect("the reply goes on"));
        }
        (r, text)
    }
}

/// What is left of a reply, and whether its end arrived properly (not a broken connection).
async fn rest((mut r, mut text): (reqwest::Response, String)) -> (String, bool) {
    loop {
        match r.chunk().await {
            Ok(Some(b)) => text += &String::from_utf8_lossy(&b),
            Ok(None) => return (text, true),
            Err(_) => return (text, false),
        }
    }
}

#[tokio::test]
async fn with_a_pool_a_signal_ends_replies_with_an_error_and_exits_with_0() {
    for (name, sig) in [("term", "-TERM"), ("int", "-INT")] {
        let mut s = Server::start(name, 20, Some(&[]));
        let reply = s.chat().await;
        s.signal(sig);
        let (text, whole) = rest(reply).await;
        let last = text.trim_end().rsplit("data: ").next().unwrap();
        let v: Value = serde_json::from_str(last).unwrap();
        assert!(whole, "the response itself is complete");
        assert_eq!(v["error"]["code"], "server_stopping", "{last}");
        assert!(!text.contains("[DONE]") && !text.contains("\"finish_reason\":\""), "not like a finished one");
        assert_eq!(s.exit(Duration::from_secs(5)).code(), Some(0));
    }
}

#[tokio::test]
async fn without_a_pool_a_signal_ends_the_process_as_before() {
    let mut s = Server::start("plain", 20, None);
    let reply = s.chat().await;
    s.signal("-TERM");
    assert_eq!(s.exit(Duration::from_secs(5)).signal(), Some(15));
    let (text, whole) = rest(reply).await;
    assert!(!whole && !text.contains("error") && !text.contains("[DONE]"), "the connection breaks");
}

#[tokio::test]
async fn a_second_signal_and_the_time_limit_end_a_stop_that_hangs() {
    // a token takes a minute: the engine does not get to the stop
    let mut s = Server::start("second", 60_000, Some(&[]));
    let ask = |base: String| tokio::spawn(async move { reqwest::Client::new().post(format!("{base}/v1/chat/completions")).json(&json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]})).send().await });
    let busy = |base: String| async move {
        let t = Instant::now();
        while reqwest::get(format!("{base}/health")).await.unwrap().json::<Value>().await.unwrap()["pending"] != 1 {
            assert!(t.elapsed() < Duration::from_secs(5));
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let r = ask(s.base.clone());
    busy(s.base.clone()).await;
    s.signal("-TERM");
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert!(s.child.try_wait().unwrap().is_none(), "it waits for the engine");
    // meanwhile a new request is told to come back
    let new = ask(s.base.clone()).await.unwrap().unwrap();
    assert_eq!((new.status().as_u16(), new.headers()["retry-after"].to_str().unwrap()), (503, "120"));
    s.signal("-INT");
    assert_eq!(s.exit(Duration::from_secs(1)).code(), Some(130));
    assert!(r.await.unwrap().is_err());

    let mut s = Server::start("limit", 60_000, Some(&["--stop-save-s", "1"]));
    let _r = ask(s.base.clone());
    busy(s.base.clone()).await;
    let t = Instant::now();
    s.signal("-TERM");
    assert_eq!(s.exit(Duration::from_secs(6)).code(), Some(0));
    assert!(t.elapsed() > Duration::from_secs(1), "{:?}", t.elapsed());
}
