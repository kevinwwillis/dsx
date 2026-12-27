//! Suffix drafting for the one conversation that decodes alone (`DSX_SPEC_SUFFIX=1`; off by
//! default). Its own tokens draft the next few (`spec_suffix::SuffixDrafter`, no VRAM, no model) and one verify pass
//! checks them (`GpuModel::verify_step_causal`). Lossless: greedy requests accept a draft only when it is the
//! model's own choice, sampling requests by `Sampler::accept_or_resample` (the token is distributed as a plain
//! sample; the random stream differs from an undrafted run). With two or more conversations writing, turns go to
//! `decode_batches` and nothing here runs.
//!
//! A pass commits nothing by itself. Its tokens are reported one per engine step (`spec_step`), exactly as plain
//! decode reports them, so the worker's stop-token, budget, send and disconnect checks see each one, and the pass is
//! settled (`spec_settle`) with what was reported: the current token and the drafts reported before the last reported
//! token enter the conversation, that last token stays pending. A request that ends inside a run therefore leaves
//! what plain decode would have left: no token that was not handed to its client first, in the KV state, the Engram
//! history, the lineage's tokens, the logits or a saved state.
use super::*;
use crate::spec_suffix::{accept_greedy, armed, clip_run, cut_at_bad_row, DraftRun, SuffixCfg, SuffixDrafter};

/// Passes run, their rows, drafts offered, drafts that entered a conversation (cumulative).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct SpecStats {
    pub passes: u64,
    pub rows: u64,
    pub drafted: u64,
    pub kept: u64,
}

/// A verified pass whose tokens are on their way out (the pass waits in the model for its commit).
struct SpecRun {
    id: u64,
    slot: usize,
    /// the token the pass started from (pending, not in the conversation until the settle)
    tok: u32,
    run: DraftRun,
    /// every row's logits (sampling); empty when the rows' choices were taken on the GPU
    logits: Vec<Vec<f32>>,
    on_gpu: bool,
}

pub(super) struct SpecTurns {
    pub cfg: SuffixCfg,
    /// one per slot, made at its first drafted turn
    drafters: Vec<SuffixDrafter>,
    /// per slot: `GpuModel::state_gen` when its drafter was last in step with the slot's tokens
    synced: Vec<u64>,
    run: Option<SpecRun>,
    pub stats: SpecStats,
    logged: SpecStats,
    /// `GpuModel::evprof_spec` at the last log
    ev_logged: std::collections::BTreeMap<usize, std::collections::BTreeMap<&'static str, f64>>,
}

impl SpecTurns {
    /// The settings from the environment; drafting is refused (and says so) under `DSX_TAIL_SKIP`, and under a
    /// `DSX_DEFER` that one-row steps and multi-row passes do not share (`PassEnv::refusal`).
    pub(super) fn from_env() -> Self {
        let (cfg, refused) = SuffixCfg::from_env().gated(crate::spec_suffix::PassEnv::live());
        if let Some(why) = refused {
            eprintln!("{why}");
            tracing::warn!(event = "turns", action = "spec-suffix-refused", "{why}");
        }
        SpecTurns { cfg, drafters: vec![], synced: vec![], run: None, stats: Default::default(), logged: Default::default(), ev_logged: Default::default() }
    }

    /// Slot `j`'s drafter. `state_gen` is the model's state generation now: when it moved since the drafter was last
    /// in step (the slot's state may have been replaced, also by one of the same length), its tokens are compared
    /// again at the next `sync`.
    fn drafter(&mut self, j: usize, vocab: usize, state_gen: u64) -> &mut SuffixDrafter {
        if self.drafters.len() <= j {
            self.drafters.resize_with(j + 1, || SuffixDrafter::with_vocab(vocab));
            self.synced.resize(j + 1, u64::MAX);
        }
        if self.synced[j] != state_gen {
            self.drafters[j].invalidate();
            self.synced[j] = state_gen;
        }
        &mut self.drafters[j]
    }
}

/// Drafts a pass may carry: within the tokens the request may still emit (the token after the drafts counts), the
/// positions left before the context ends (one stays free, as a plain step requires), and the verifier's rows.
pub(super) fn draft_room(left: usize, pos: usize, max_ctx: usize, limit: usize) -> usize {
    left.saturating_sub(1).min(max_ctx.saturating_sub(pos + 2)).min(limit.saturating_sub(1))
}

/// The drafts worth verifying: up to the first stop token. The model's own choice after the row before it supplies
/// that token, so nothing is lost, and no draft row is spent on a token that would end the request.
pub(super) fn before_stop(drafts: &[u32], stops: &[u32]) -> usize {
    drafts.iter().position(|t| stops.contains(t)).unwrap_or(drafts.len())
}

impl Turns {
    /// A drafted turn for conversation `id` in slot `j` (bound, its next row has memory), whose chosen token `tok` is
    /// not in the state yet. `None`: no pass ran and nothing changed, the caller takes its plain step. Otherwise the
    /// first token of the run to report; the rest follow one per step (`spec_step`) and nothing is committed yet.
    pub(super) fn spec_turn(&mut self, id: u64, j: usize, tok: u32, decoding: usize) -> Result<Option<(u64, u32)>> {
        if !armed(&self.spec.cfg, decoding) || self.spec.run.is_some() {
            return Ok(None);
        }
        let limit = self.gm.spec_causal_limit();
        let vocab = self.gm.spec_vocab();
        let (left, greedy, plain_logits) = {
            let s = &self.seqs[&id];
            let greedy = s.sampler.temperature <= 0.0 || !s.sampler.temperature.is_finite();
            // Per-token controls must see every sampled token, including mid-turn thinking markers.
            (s.params.max_new.saturating_sub(s.emitted), greedy, s.hes.is_some() || s.params.thinking_budget.is_some())
        };
        let room = draft_room(left, self.gm.pos, self.gm.max_ctx(), limit);
        // (a chosen token outside the vocabulary cannot be: the sampler picks among the logits; checked all the same)
        if room == 0 || plain_logits || tok as usize >= vocab {
            return Ok(None);
        }
        let cfg = self.spec.cfg;
        let state_gen = self.gm.state_gen;
        let mut drafts: Vec<u32> = {
            let cached = &self.lineages[j].cached;
            let d = self.spec.drafter(j, vocab, state_gen);
            d.sync(id, cached);
            d.push(tok);
            d.draft(&cfg, room).to_vec()
        };
        drafts.truncate(before_stop(&drafts, &self.seqs[&id].params.stop_token_ids));
        // image keys and other ids past the vocabulary never draft (`SuffixDrafter::with_vocab`); a pass refuses them
        if drafts.is_empty() || !crate::spec_suffix::all_in_vocab(&drafts, vocab) {
            return Ok(None);
        }
        let k = drafts.len();
        if !self.grow_seat(j, self.gm.pos + 1 + k, &[])? {
            self.bind(j);
            return Ok(None);
        }
        self.bind(j);
        if self.gpu_logits.is_some_and(|(gj, _)| gj != j) {
            self.materialize_gpu_logits()?;
        }
        let on_gpu = greedy && self.gm.gpu_argmax();
        let mut pass = Vec::with_capacity(1 + k);
        pass.push(tok);
        pass.extend_from_slice(&drafts);
        let rows = self.gm.verify_step_causal(&pass, !on_gpu)?;
        let (accepted, next) = if on_gpu {
            accept_greedy(&rows.argmax, &drafts)
        } else {
            let s = self.seqs.get_mut(&id).unwrap();
            let mut run = None;
            for (i, &d) in drafts.iter().enumerate() {
                let (ok, t) = s.sampler.accept_or_resample(&rows.logits[i], d);
                if !ok {
                    run = Some((i, t));
                    break;
                }
            }
            run.unwrap_or_else(|| (k, s.sampler.sample(&rows.logits[k])))
        };
        let (kept, next) = {
            let stops = &self.seqs[&id].params.stop_token_ids;
            let (kept, _) = clip_run(&drafts, accepted, left, |t| stops.contains(&t));
            // a row with invalid numbers ends the run (it is the last kept row, as after a plain step); rows of
            // rejected drafts do not count
            let kept = cut_at_bad_row(kept, &rows.nonfinite);
            // a run cut short (the budget, a stop token, a bad row) ends on the next accepted draft
            (kept, if kept < accepted { drafts[kept] } else { next })
        };
        let st = &mut self.spec.stats;
        st.passes += 1;
        st.rows += 1 + k as u64;
        st.drafted += k as u64;
        let mut run = DraftRun::new(&drafts[..kept], next);
        let first = run.release().expect("a run has its next token");
        self.spec.run = Some(SpecRun { id, slot: j, tok, run, logits: rows.logits, on_gpu });
        Ok(Some((id, first)))
    }

    /// At the start of an engine step, while a run is on its way out: its next token (the step does nothing else,
    /// so nothing touches the model between a pass and its commit). Once every token is out and the request still
    /// runs, the run is settled and the step goes on as usual.
    pub(super) fn spec_step(&mut self) -> Result<Option<(u64, u32)>> {
        let Some(r) = self.spec.run.as_mut() else { return Ok(None) };
        if let Some(t) = r.run.release() {
            return Ok(Some((r.id, t)));
        }
        self.spec_settle()?;
        Ok(None)
    }

    /// Settle the run on its way out, if any, with what was reported of it: nothing reported drops the pass (the
    /// conversation is where it was, its token still pending); otherwise the current token and the drafts reported
    /// before the last reported token are committed, and that last token is the pending one. Called before anything
    /// else may use the model: the next turn, a request starting or finishing, idle and stop work.
    pub(super) fn spec_settle(&mut self) -> Result<()> {
        let Some(r) = self.spec.run.take() else { return Ok(()) };
        let rows = r.run.commit_rows();
        let (id, j) = (r.id, r.slot);
        if rows == 0 || !self.seqs.contains_key(&id) {
            // nothing of it left the engine (or nobody is left to go on from it): the pass is dropped
            self.gm.spec_abort();
            return Ok(());
        }
        // Tokens of the run went out, so the conversation has to move with them. Nothing may have used the model in
        // between (every entry point settles first); if something did, the request fails rather than repeat tokens.
        anyhow::ensure!(self.bound == j && self.gm.spec_pending(), "the model was used between a verify pass and its commit");
        self.gm.spec_commit(rows)?;
        self.check_numbers(j);
        let committed = r.run.committed();
        self.lineages[j].cached.push(r.tok);
        self.lineages[j].cached.extend_from_slice(committed);
        let (vocab, state_gen) = (self.gm.spec_vocab(), self.gm.state_gen);
        let d = self.spec.drafter(j, vocab, state_gen);
        for &t in committed {
            d.push(t);
        }
        if r.on_gpu {
            // the last kept row's logits are the model's current ones (`spec_commit`)
            self.gpu_logits = Some((j, id));
            self.lineages[j].logits = None;
            self.seqs.get_mut(&id).unwrap().logits = None;
        } else {
            let mut logits = r.logits;
            let l = logits.swap_remove(rows - 1);
            self.lineages[j].logits = Some(l.clone());
            self.seqs.get_mut(&id).unwrap().logits = Some(l);
        }
        self.seqs.get_mut(&id).unwrap().phase = Phase::Decode { pending: r.run.pending() };
        self.spec.stats.kept += committed.len() as u64;
        Ok(())
    }

    /// `spec_settle` where an error cannot be returned (a request starting or finishing, idle and stop work): the
    /// slot's tokens are forgotten, as after a failed step (its device state and tokens may disagree).
    pub(super) fn spec_settle_or_forget(&mut self) {
        let run = self.spec.run.as_ref().map(|r| (r.id, r.slot));
        if let Err(e) = self.spec_settle() {
            tracing::error!(event = "turns", action = "spec-settle-failed", error = %e, "committing a verify pass failed; its conversation's saved tokens are dropped and its request fails");
            self.gm.spec_abort();
            if let Some((id, j)) = run {
                self.forget(j);
                if self.seqs.contains_key(&id) {
                    self.failed.push((id, format!("{e:#}")));
                }
            }
        }
    }

    /// After a failed engine step: no run survives it.
    pub(super) fn spec_drop(&mut self) {
        self.spec.run = None;
        self.gm.spec_abort();
    }

    /// At a quiet boundary: what the drafted turns did since the last line, and (DSX_EVPROF=1) their passes' stage
    /// times per row count.
    pub(super) fn flush_spec_log(&mut self) {
        let (now, was) = (self.spec.stats, self.spec.logged);
        if now != was {
            let (passes, rows, drafted, kept) = (now.passes - was.passes, now.rows - was.rows, now.drafted - was.drafted, now.kept - was.kept);
            eprintln!(
                "DSX_SPEC_SUFFIX passes={passes} rows={rows} drafted={drafted} kept={kept} tokens_per_pass={:.3} accept={:.3}",
                (passes + kept) as f64 / passes.max(1) as f64,
                kept as f64 / drafted.max(1) as f64
            );
            self.spec.logged = now;
        }
        let Some(evs) = self.gm.evprof_spec.as_ref() else { return };
        for (&t, ev) in evs {
            let prev = self.spec.ev_logged.get(&t);
            let steps = |m: Option<&std::collections::BTreeMap<&'static str, f64>>| m.and_then(|m| m.get("steps")).copied().unwrap_or(0.0);
            let passes = steps(Some(ev)) - steps(prev);
            if passes <= 0.0 {
                continue;
            }
            eprintln!("DSX_PROFILE_SPEC_EVENT_STEPS rows={t} passes={passes}");
            for (stage, &ms) in ev.iter().filter(|(k, _)| **k != "steps") {
                let before = prev.and_then(|m| m.get(stage)).copied().unwrap_or(0.0);
                eprintln!("DSX_PROFILE_SPEC_EVENT rows={t} {stage:?} ms_per_pass={:.6}", (ms - before) / passes);
            }
        }
        self.spec.ev_logged = evs.clone();
    }
}

#[test]
fn draft_room_respects_budget_context_and_rows() {
    // left counts the token after the drafts
    assert_eq!(draft_room(1, 10, 1000, 4), 0);
    assert_eq!(draft_room(2, 10, 1000, 4), 1);
    assert_eq!(draft_room(100, 10, 1000, 4), 3);
    // a plain step needs pos + 1 < max_ctx; k drafts need pos + 1 + k < max_ctx
    assert_eq!(draft_room(100, 996, 1000, 4), 2);
    assert_eq!(draft_room(100, 997, 1000, 4), 1);
    assert_eq!(draft_room(100, 998, 1000, 4), 0);
    assert_eq!(draft_room(100, 2000, 1000, 4), 0);
    // no verifier
    assert_eq!(draft_room(100, 10, 1000, 1), 0);
    assert_eq!(draft_room(100, 10, 1000, 0), 0);
}

#[test]
fn drafts_end_before_a_stop_token() {
    assert_eq!(before_stop(&[5, 6, 7], &[9]), 3);
    assert_eq!(before_stop(&[5, 9, 7], &[9]), 1);
    assert_eq!(before_stop(&[9, 6, 7], &[1, 9]), 0);
    assert_eq!(before_stop(&[], &[9]), 0);
}

/// The run a drafted turn reports and the state it leaves, against decoding the same tokens one at a time: the model
/// is a fixed next-token table, the pass returns its choice per row.
#[test]
fn a_drafted_turn_reports_what_plain_greedy_turns_would() {
    let model = |prev: u32| (prev * 7 + 3) % 23;
    let stops = [11u32];
    for start in 0..23u32 {
        for max_new in 1..9usize {
            for wrong_at in 0..5usize {
                // plain: one token per turn until a stop token or the budget
                let (mut plain, mut state_plain, mut pending) = (vec![], vec![], start);
                loop {
                    state_plain.push(pending);
                    pending = model(pending);
                    plain.push(pending);
                    if stops.contains(&pending) || plain.len() >= max_new {
                        break;
                    }
                }
                // drafted: every turn offers up to 3 drafts, wrong from `wrong_at` on
                let (mut out, mut state, mut pending, mut emitted) = (vec![], vec![], start, 0usize);
                'turns: loop {
                    let left = max_new - emitted;
                    let mut drafts = vec![];
                    let mut p = pending;
                    for i in 0..draft_room(left, state.len(), 1 << 20, 4) {
                        p = model(p);
                        drafts.push(if i >= wrong_at { p + 100 } else { p });
                    }
                    drafts.truncate(before_stop(&drafts, &stops));
                    let rows: Vec<u32> = std::iter::once(pending).chain(drafts.iter().copied()).map(model).collect();
                    let (accepted, next) = accept_greedy(&rows, &drafts);
                    let (kept, next) = match clip_run(&drafts, accepted, left, |t| stops.contains(&t)) {
                        (kept, Some(stop)) => (kept, stop),
                        (kept, None) if kept < accepted => (kept, drafts[kept]),
                        (kept, None) => (kept, next),
                    };
                    state.push(pending);
                    state.extend_from_slice(&drafts[..kept]);
                    for &t in drafts[..kept].iter().chain([&next]) {
                        out.push(t);
                        emitted += 1;
                        if stops.contains(&t) || emitted >= max_new {
                            break 'turns;
                        }
                    }
                    pending = next;
                }
                assert_eq!(out, plain, "start {start} max_new {max_new} wrong_at {wrong_at}");
                assert_eq!(state, state_plain, "start {start} max_new {max_new} wrong_at {wrong_at}");
            }
        }
    }
}
