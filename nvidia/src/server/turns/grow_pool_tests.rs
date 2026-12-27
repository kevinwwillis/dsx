//! What stays in the chat pool of a conversation that ends while it waits for a seat (no GPU).

use super::super::super::chatpool::{Image, Limits, PoolCfg};
use super::*;

#[test]
fn a_waiting_conversation_stays_in_the_pool_as_far_as_it_got() {
    let dir = std::env::temp_dir().join(format!("dsx-grow-pool-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let cfg = PoolCfg { dir: dir.clone(), limits: Limits { min_free: 0, ..Limits::new(1 << 30, 1 << 30) }, start_tokens: 100, idle_save: None };
    let mut p = ChatPool::open(&cfg, "test").unwrap();
    let wait = |p: &mut ChatPool, salt: u32, then: Then| {
        let cached: Vec<u32> = (0..50).map(|k| k * 10 + salt).collect();
        let logits = matches!(then, Then::Decode { .. }).then_some(&[1.0f32, 2.0][..]);
        let w = p.write(&[Image { pos: 50, payload: &[1; 30], logits }, Image { pos: 20, payload: &[2; 30], logits: None }], &|| false).unwrap().unwrap();
        Wait { cached, saved: Some(Saved { file: Default::default(), points: vec![], bytes: w.bytes, pool: Some(w) }), then, tokens: 60, ..Wait::for_start() }.into_pool(p);
    };
    wait(&mut p, 1, Then::Decode { pending: Some(7) });
    wait(&mut p, 2, Then::Prefill { at: 50, next_anchor: 80 });
    Wait::for_start().into_pool(&mut p);
    assert_eq!(p.entries().iter().map(|e| (e.tokens[0], e.complete(), e.points.len())).collect::<Vec<_>>(), [(1, true, 0), (2, false, 0)]);
    // two files each, and the lock
    let names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
    drop(p);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(names.len(), 5, "{names:?}");
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "ChatPool::abandon")]
fn files_of_the_pool_are_not_deleted_past_it() {
    let w = Written { id: super::super::super::chatpool::ConvId { build: 1, nonce: 2, id: 3 }, parts: vec![], bytes: 0 };
    Saved { file: Default::default(), points: vec![], bytes: 0, pool: Some(w) }.delete();
}
