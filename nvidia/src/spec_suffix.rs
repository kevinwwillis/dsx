//! Zero-VRAM suffix drafter for speculative decoding: drafts are copied from the conversation's
//! own tokens, looked up in a compressed reverse radix trie (`ExactRecencyTrie`, ported from the S0 replay harness
//! `bench_sam_rust.rs`). Host memory only (about 12 MB per 128K tokens), nothing on a GPU.
//!
//! A draft of `k` tokens is verified by one causal `T = 1 + k` pass (`GpuModel::verify_step_causal`); acceptance is
//! exact (greedy: argmax agreement; sampling: `Sampler::accept_or_resample`, a point-mass draft accepted with its own
//! probability and resampled from the rest otherwise), so the reply is distributed as without drafting.

/// longest suffix the trie matches
pub const TRIE_DEPTH: usize = 32;
/// rows of one verify pass: the current token and up to `SPEC_MAX_K` drafts. The single-seat verifier shares the
/// batched-chat scratch (4 rows) and its per-row indexer state, so 4 is the clean upper bound here (T = 5..6 would
/// need wider scratch than `ChatBatchBufs` and the compact indexer hold).
pub const SPEC_MAX_T: usize = 4;
pub const SPEC_MAX_K: usize = SPEC_MAX_T - 1;
/// Ids from here up are not vocabulary tokens: a conversation's tokens key its image spans with them. Together with
/// every id at or past the vocabulary they are barriers for the drafter: never drafted, and no match crosses one.
pub const SYNTHETIC_BASE: u32 = 0xf000_0000;
/// a token copies when its trigram was seen before (the copy-run gate counts consecutive ones)
const RUN_NGRAM: usize = 3;

/// `DSX_SPEC_SUFFIX`, `DSX_SPEC_K`, `DSX_SPEC_MIN_MATCH`, `DSX_SPEC_COPY_RUN`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixCfg {
    /// off unless `DSX_SPEC_SUFFIX=1` (stays off until the S1 / S2 / S3 gates pass)
    pub enabled: bool,
    /// drafts per pass (1..=SPEC_MAX_K; T = 1 + k)
    pub k: usize,
    /// shortest suffix match that drafts
    pub min_match: usize,
    /// consecutive copying tokens before drafting starts (0 = no gate)
    pub copy_run: usize,
}

impl Default for SuffixCfg {
    fn default() -> Self {
        SuffixCfg { enabled: false, k: 3, min_match: 3, copy_run: 2 }
    }
}

impl SuffixCfg {
    /// From a lookup of the environment (a closure, so tests need not touch the process environment). Values out of
    /// range are clamped; anything unparsable keeps the default.
    pub fn parse(get: impl Fn(&str) -> Option<String>) -> SuffixCfg {
        let d = SuffixCfg::default();
        let num = |name: &str, default: usize| get(name).and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default);
        SuffixCfg {
            enabled: get("DSX_SPEC_SUFFIX").is_some_and(|v| v.trim() == "1"),
            k: num("DSX_SPEC_K", d.k).clamp(1, SPEC_MAX_K),
            min_match: num("DSX_SPEC_MIN_MATCH", d.min_match).clamp(1, TRIE_DEPTH),
            copy_run: num("DSX_SPEC_COPY_RUN", d.copy_run),
        }
    }

    pub fn from_env() -> SuffixCfg {
        SuffixCfg::parse(|k| std::env::var(k).ok())
    }

    /// The settings this process may run with: drafting is switched off when verify passes cannot run with the
    /// expert-handoff settings (`PassEnv::refusal`). Returns the refusal to log, if any.
    pub fn gated(mut self, env: PassEnv) -> (SuffixCfg, Option<String>) {
        match env.refusal().filter(|_| self.enabled) {
            Some(why) => {
                self.enabled = false;
                (self, Some(format!("DSX_SPEC_SUFFIX=1 is refused with {why}; decoding stays plain")))
            }
            None => (self, None),
        }
    }
}

/// The expert-handoff settings a verify pass depends on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassEnv {
    /// `DSX_TAIL_SKIP=R` (`handoff::tail_skip`)
    pub tail_skip: Option<usize>,
    /// the `DSX_DEFER` rank a one-row step runs with (`handoff::defer_for(1)`)
    pub defer_one: Option<usize>,
    /// the rank passes of two or more rows run with (`handoff::defer_for(2)`; none with `DSX_DEFER_MULTI=0`)
    pub defer_multi: Option<usize>,
}

impl PassEnv {
    /// This process's settings.
    #[cfg(feature = "cuda")]
    pub fn live() -> PassEnv {
        PassEnv { tail_skip: crate::handoff::tail_skip(), defer_one: crate::handoff::defer_for(1), defer_multi: crate::handoff::defer_for(2) }
    }

    /// Why verify passes on one conversation cannot run with these settings (None: they can).
    ///
    /// * The lossy CPU tail skip keeps a pick when any row of the pass ranks it high: a draft row would change what a
    ///   kept row computes.
    /// * Expert deferral that differs between one-row steps and multi-row passes (`DSX_DEFER=N` with
    ///   `DSX_DEFER_MULTI=0`): deferral changes outputs, so a pass would compute a lone conversation's tokens by
    ///   another rule than the plain steps around it (and than the steps the request falls back to).
    pub fn refusal(&self) -> Option<String> {
        if let Some(r) = self.tail_skip {
            return Some(format!("DSX_TAIL_SKIP={r}: the tail skip decides per pass, so draft rows would leak into kept rows"));
        }
        if self.defer_one != self.defer_multi {
            let show = |d: Option<usize>| d.map_or("off".to_string(), |r| format!("rank {r}"));
            return Some(format!(
                "DSX_DEFER differing between one-row steps ({}) and multi-row passes ({}; DSX_DEFER_MULTI=0): a verify pass would not compute what a plain step computes",
                show(self.defer_one),
                show(self.defer_multi)
            ));
        }
        None
    }
}

/// Whether verify passes on one conversation may run: requested, and nothing in the handoff settings refuses them.
pub fn causal_allowed(requested: bool, env: PassEnv) -> bool {
    requested && env.refusal().is_none()
}

/// What suffix drafting adds to the numerics fingerprint of saved conversation states: with it on, tokens of a
/// conversation decoding alone are computed by the multi-row kernels (as in batched decode), not the one-row ones.
pub fn ident_tag(cfg: &SuffixCfg, env: PassEnv) -> Option<String> {
    cfg.gated(env).0.enabled.then(|| format!(":spec=suffix{SPEC_MAX_T}"))
}

/// Every token is one the model takes as input (below the vocabulary, hence below `SYNTHETIC_BASE`).
pub fn all_in_vocab(tokens: &[u32], vocab: usize) -> bool {
    tokens.iter().all(|&t| (t as usize) < vocab && t < SYNTHETIC_BASE)
}

/// Accepted drafts once invalid numbers are taken into account: `bad[i]` says row `i` of the pass (row 0 = the
/// current token, row `i` = draft `i - 1`) came out non-finite. Rows `0..=accepted` are the ones a run would keep;
/// the first bad one among them ends the run (it stays the last kept row, as a plain step with such logits stays in
/// the conversation). Rows past `accepted` are rejected drafts and do not count.
pub fn cut_at_bad_row(accepted: usize, bad: &[bool]) -> usize {
    bad.iter().take(accepted + 1).position(|&b| b).unwrap_or(accepted).min(accepted)
}

/// Rows with invalid numbers among the first `kept_rows` of a pass: only these count for the conversation.
pub fn kept_nonfinite(bad: &[bool], kept_rows: usize) -> u64 {
    bad.iter().take(kept_rows).filter(|&&b| b).count() as u64
}

/// The tokens of a verified pass on their way out. They are reported one per engine step, so that a stop token, the
/// token budget, a failed send or a cancelled request ends the run exactly where it ends plain decode, and they
/// enter the conversation only when the run is settled: the current token and the drafts reported before the last
/// reported token (which stays pending, as a plain step's token does).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftRun {
    /// the kept drafts, then the token after them
    toks: Vec<u32>,
    released: usize,
}

impl DraftRun {
    pub fn new(kept_drafts: &[u32], next: u32) -> Self {
        let mut toks = kept_drafts.to_vec();
        toks.push(next);
        DraftRun { toks, released: 0 }
    }

    /// The next token to report, if any is left.
    pub fn release(&mut self) -> Option<u32> {
        let t = self.toks.get(self.released).copied()?;
        self.released += 1;
        Some(t)
    }

    pub fn released(&self) -> usize {
        self.released
    }

    pub fn all_released(&self) -> bool {
        self.released == self.toks.len()
    }

    /// Rows of the pass to commit when the run is settled now; 0 = nothing was reported, the pass is dropped.
    pub fn commit_rows(&self) -> usize {
        self.released
    }

    /// The drafts that enter the conversation at a settle now (after the current token).
    pub fn committed(&self) -> &[u32] {
        &self.toks[..self.released.saturating_sub(1)]
    }

    /// The token pending after a settle now: reported, not in the conversation.
    pub fn pending(&self) -> Option<u32> {
        self.released.checked_sub(1).map(|i| self.toks[i])
    }
}

/// Whether this process asks for causal verify passes at all: the suffix drafter, or the `dsx --spec` harness on the
/// causal verifier (`DSX_SPEC_CAUSAL=1`). Read once at model load (with `causal_allowed`): it sizes the window rings'
/// spill rows.
pub fn causal_verify_requested() -> bool {
    let on = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "1");
    on("DSX_SPEC_SUFFIX") || on("DSX_SPEC_CAUSAL")
}

/// Drafting only while one conversation decodes alone: with two or more writing, their rows already fill the batch
/// and a verify pass would compete with them, so batched decode stays exactly as it is.
pub fn armed(cfg: &SuffixCfg, decoding: usize) -> bool {
    cfg.enabled && decoding == 1
}

struct RevNode {
    /// position of the edge's first token (the edge reads backwards from it)
    ref_pos: u32,
    edge_len: u16,
    /// the most recent position whose suffix passes through this node
    last_pos: u32,
    children: Vec<(u32, u32)>,
}

/// Compressed reverse radix trie over the last `max_depth` tokens before every position: for the current suffix it
/// finds the longest earlier occurrence and, of those, the most recent one. Position `p` enters the trie when token
/// `p + 1` arrives, so a suffix never matches itself.
pub struct ExactRecencyTrie {
    max_depth: usize,
    ctx: Vec<u32>,
    nodes: Vec<RevNode>,
    /// ids from here up are barriers (`SYNTHETIC_BASE`, or the vocabulary size when known)
    limit: u32,
    /// tokens since the last barrier (the longest suffix that may match)
    clean: usize,
}

impl ExactRecencyTrie {
    pub fn new(max_depth: usize) -> Self {
        Self::with_limit(max_depth, SYNTHETIC_BASE)
    }

    /// A trie whose barriers start at `limit` (at most `SYNTHETIC_BASE`): pass the vocabulary size.
    pub fn with_limit(max_depth: usize, limit: u32) -> Self {
        ExactRecencyTrie {
            max_depth: max_depth.max(1),
            ctx: Vec::new(),
            nodes: vec![RevNode { ref_pos: 0, edge_len: 0, last_pos: 0, children: Vec::new() }],
            limit: limit.min(SYNTHETIC_BASE),
            clean: 0,
        }
    }

    /// The first id that is a barrier.
    pub fn limit(&self) -> u32 {
        self.limit
    }

    pub fn len(&self) -> usize {
        self.ctx.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ctx.is_empty()
    }

    pub fn tokens(&self) -> &[u32] {
        &self.ctx
    }

    pub fn clear(&mut self) {
        self.ctx.clear();
        self.clean = 0;
        self.nodes.truncate(1);
        let root = &mut self.nodes[0];
        root.children.clear();
        root.last_pos = 0;
    }

    /// Heap bytes held (context, nodes, edges).
    pub fn heap_bytes(&self) -> usize {
        self.ctx.capacity() * std::mem::size_of::<u32>()
            + self.nodes.capacity() * std::mem::size_of::<RevNode>()
            + self.nodes.iter().map(|n| n.children.capacity() * std::mem::size_of::<(u32, u32)>()).sum::<usize>()
    }

    #[inline]
    fn find_child(&self, node: usize, tok: u32) -> Option<usize> {
        self.nodes[node].children.iter().find(|c| c.0 == tok).map(|c| c.1 as usize)
    }

    fn insert_pos(&mut self, p: usize) {
        let avail = (p + 1).min(self.max_depth);
        let mut node = 0usize;
        self.nodes[0].last_pos = p as u32;
        let mut off = 0usize;
        while off < avail {
            let tok = self.ctx[p - off];
            let Some(child) = self.find_child(node, tok) else {
                let id = self.nodes.len() as u32;
                self.nodes.push(RevNode { ref_pos: (p - off) as u32, edge_len: (avail - off) as u16, last_pos: p as u32, children: Vec::new() });
                self.nodes[node].children.push((tok, id));
                return;
            };
            let c_ref = self.nodes[child].ref_pos as usize;
            let c_len = self.nodes[child].edge_len as usize;
            let max_cmp = c_len.min(avail - off);
            let mut matched = 1usize;
            while matched < max_cmp && self.ctx[p - off - matched] == self.ctx[c_ref - matched] {
                matched += 1;
            }
            if matched == c_len {
                self.nodes[child].last_pos = p as u32;
                node = child;
                off += c_len;
                continue;
            }
            // split the edge after `matched` tokens: a middle node takes the shared part
            let mid = self.nodes.len() as u32;
            let rest_ref = c_ref - matched;
            let rest_tok = self.ctx[rest_ref];
            self.nodes[child].ref_pos = rest_ref as u32;
            self.nodes[child].edge_len = (c_len - matched) as u16;
            let mut kids = Vec::with_capacity(2);
            kids.push((rest_tok, child as u32));
            let rem = avail - (off + matched);
            if rem > 0 {
                let new_ref = p - off - matched;
                kids.push((self.ctx[new_ref], mid + 1));
                self.nodes.push(RevNode { ref_pos: c_ref as u32, edge_len: matched as u16, last_pos: p as u32, children: kids });
                self.nodes.push(RevNode { ref_pos: new_ref as u32, edge_len: rem as u16, last_pos: p as u32, children: Vec::new() });
            } else {
                self.nodes.push(RevNode { ref_pos: c_ref as u32, edge_len: matched as u16, last_pos: p as u32, children: kids });
            }
            if let Some(e) = self.nodes[node].children.iter_mut().find(|c| c.0 == tok) {
                e.1 = mid;
            }
            return;
        }
    }

    pub fn append(&mut self, tok: u32) {
        let n = self.ctx.len();
        assert!(n < u32::MAX as usize, "suffix trie holds at most 2^32 - 1 tokens");
        self.ctx.push(tok);
        self.clean = if tok >= self.limit { 0 } else { self.clean + 1 };
        if n >= 1 {
            self.insert_pos(n - 1);
        }
    }

    /// Longest earlier occurrence of the current suffix, up to `limit` tokens: (match length, end position of its
    /// most recent occurrence).
    fn longest(&self, limit: usize) -> (usize, usize) {
        let n = self.ctx.len();
        if n < 2 {
            return (0, 0);
        }
        let cur = n - 1;
        // the suffix stops at the last barrier: a match is token for token, so the earlier occurrence has none either
        let avail = n.min(self.max_depth).min(limit).min(self.clean);
        let (mut node, mut off, mut best) = (0usize, 0usize, (0usize, 0usize));
        while off < avail {
            let Some(child) = self.find_child(node, self.ctx[cur - off]) else { break };
            let c_ref = self.nodes[child].ref_pos as usize;
            let c_len = self.nodes[child].edge_len as usize;
            let max_cmp = c_len.min(avail - off);
            let mut matched = 1usize;
            while matched < max_cmp && self.ctx[cur - off - matched] == self.ctx[c_ref - matched] {
                matched += 1;
            }
            best = (off + matched, self.nodes[child].last_pos as usize);
            if matched < c_len {
                break;
            }
            node = child;
            off += c_len;
        }
        best
    }

    /// Whether the last `n` tokens occurred earlier.
    pub fn seen_suffix(&self, n: usize) -> bool {
        n > 0 && self.longest(n).0 >= n
    }

    /// Up to `k` tokens that followed the most recent earlier occurrence of the longest matching suffix (at least
    /// `min_match` tokens), into `out`; a continuation that runs into the present repeats with the match's period,
    /// and one that reaches a barrier ends before it. Returns the match length (drafts only when it reaches
    /// `min_match`).
    pub fn draft(&self, k: usize, min_match: usize, out: &mut Vec<u32>) -> usize {
        out.clear();
        let n = self.ctx.len();
        let (len, pos) = self.longest(usize::MAX);
        if len < min_match.max(1) || k == 0 {
            return len;
        }
        let period = (n - 1) - pos;
        for j in 0..k {
            let src = pos + 1 + j;
            let t = if src < n { self.ctx[src] } else { out[j - period] };
            if t >= self.limit {
                break;
            }
            out.push(t);
        }
        len
    }
}

/// One conversation's drafter: the trie over its tokens and the copy-run gate (`copy_run` consecutive tokens whose
/// trigram was seen before, as `spec::SpecControl` counts them; it keeps cold prose from paying for verify passes).
pub struct SuffixDrafter {
    trie: ExactRecencyTrie,
    run: usize,
    /// the request this drafter was last synchronized for
    owner: Option<u64>,
    /// its tokens were compared with the conversation's since the last `invalidate`
    checked: bool,
    scratch: Vec<u32>,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixDrafter {
    pub fn new() -> Self {
        Self::with_vocab(SYNTHETIC_BASE as usize)
    }

    /// A drafter for a model with `vocab` tokens: ids at or past it never draft and no match crosses one.
    pub fn with_vocab(vocab: usize) -> Self {
        let limit = vocab.min(SYNTHETIC_BASE as usize) as u32;
        SuffixDrafter { trie: ExactRecencyTrie::with_limit(TRIE_DEPTH, limit), run: 0, owner: None, checked: false, scratch: Vec::with_capacity(SPEC_MAX_K) }
    }

    pub fn len(&self) -> usize {
        self.trie.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trie.is_empty()
    }

    pub fn tokens(&self) -> &[u32] {
        self.trie.tokens()
    }

    pub fn copy_run(&self) -> usize {
        self.run
    }

    pub fn heap_bytes(&self) -> usize {
        self.trie.heap_bytes()
    }

    /// A token the request generated: it extends the trie and the copy run.
    pub fn push(&mut self, tok: u32) {
        self.trie.append(tok);
        self.run = if self.trie.seen_suffix(RUN_NGRAM) { self.run + 1 } else { 0 };
    }

    /// Bring the drafter to `history` (every token in the conversation's model state) for request `owner`.
    ///
    /// * The same request, in step: tokens it decoded without the drafter (batched turns) are appended as generated
    ///   tokens. After `invalidate` the tokens are compared first, whatever the lengths: the same tokens keep the
    ///   copy run, anything else is rebuilt.
    /// * Another request's drafter (or a fresh one): the trie keeps its tokens when `history` extends them and is
    ///   rebuilt otherwise (a rewind, an edit, a different conversation in the slot); what is added counts as prompt,
    ///   so the copy run starts at 0 as at the start of a request.
    ///
    /// Returns the tokens it had to read (0 when already in step).
    pub fn sync(&mut self, owner: u64, history: &[u32]) -> usize {
        let have = self.trie.len();
        let extends = |trie: &ExactRecencyTrie| have <= history.len() && trie.tokens() == &history[..have];
        if self.owner == Some(owner) && have <= history.len() && ((self.checked && have == history.len()) || extends(&self.trie)) {
            self.checked = true;
            for &t in &history[have..] {
                self.push(t);
            }
            return history.len() - have;
        }
        let keeps = extends(&self.trie);
        let from = if keeps { have } else { 0 };
        if !keeps {
            self.trie.clear();
        }
        for &t in &history[from..] {
            self.trie.append(t);
        }
        self.run = 0;
        self.owner = Some(owner);
        self.checked = true;
        history.len() - from
    }

    /// The slot's state may have been replaced under the drafter (a restore, an import, another conversation's
    /// prefix): the next `sync` compares the tokens again, also when the length is the same.
    pub fn invalidate(&mut self) {
        self.checked = false;
    }

    /// Drafts for the tokens after the current one (the last token pushed), at most `room`: empty unless the gate is
    /// open and the suffix match reaches `cfg.min_match`.
    pub fn draft(&mut self, cfg: &SuffixCfg, room: usize) -> &[u32] {
        self.scratch.clear();
        let k = cfg.k.min(room).min(SPEC_MAX_K);
        if k == 0 || self.run < cfg.copy_run {
            return &self.scratch;
        }
        let mut out = std::mem::take(&mut self.scratch);
        self.trie.draft(k, cfg.min_match, &mut out);
        self.scratch = out;
        &self.scratch
    }
}

/// Greedy acceptance: `argmax[i]` is the model's choice after row `i` (row 0 = the current token, row `i` = draft
/// `i - 1`). Returns (accepted drafts `a`, the token after them): drafts are accepted while they are the model's own
/// choice, and the first disagreement (or the row after the last draft) supplies the next token.
pub fn accept_greedy(argmax: &[u32], drafts: &[u32]) -> (usize, u32) {
    assert!(argmax.len() > drafts.len(), "one verified row per draft plus the current token's");
    let a = drafts.iter().zip(argmax).take_while(|(d, m)| d == m).count();
    (a, argmax[a])
}

/// How many of `accepted` drafts a request may take, given the tokens it may still emit (`left`, counting the token
/// after the drafts) and its stop tokens: a stop token ends the run and becomes the token after it (it is emitted
/// and never enters the model state, as in plain decode). Returns (drafts kept, the stop token that cut the run).
pub fn clip_run(drafts: &[u32], accepted: usize, left: usize, is_stop: impl Fn(u32) -> bool) -> (usize, Option<u32>) {
    let mut keep = accepted.min(drafts.len()).min(left.saturating_sub(1));
    let mut stop = None;
    if let Some(i) = drafts[..keep].iter().position(|&t| is_stop(t)) {
        keep = i;
        stop = Some(drafts[i]);
    }
    (keep, stop)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// O(n^2) reference: the longest (<= depth) suffix with an earlier occurrence, the most recent such occurrence.
    fn brute(ctx: &[u32], depth: usize, k: usize, min_match: usize) -> (usize, Vec<u32>) {
        let n = ctx.len();
        if n < 2 {
            return (0, vec![]);
        }
        let (mut best_len, mut best_pos) = (0usize, 0usize);
        for p in 0..n - 1 {
            let mut l = 0;
            while l < depth && l <= p && ctx[p - l] == ctx[n - 1 - l] {
                l += 1;
            }
            if l > best_len || (l == best_len && l > 0) {
                best_len = l;
                best_pos = p;
            }
        }
        if best_len < min_match || k == 0 {
            return (best_len, vec![]);
        }
        let period = (n - 1) - best_pos;
        let mut out = vec![];
        for j in 0..k {
            let src = best_pos + 1 + j;
            out.push(if src < n { ctx[src] } else { out[j - period] });
        }
        (best_len, out)
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[test]
    fn trie_matches_brute_force_on_every_step() {
        let mut seed = 20261217u64;
        let periodic: Vec<u32> = (0..400).map(|i| [5u32, 9, 9, 2, 7][i % 5]).collect();
        let dense: Vec<u32> = (0..600).map(|_| (lcg(&mut seed) % 3) as u32).collect();
        let mut blocks: Vec<u32> = vec![];
        let block: Vec<u32> = (0..48).map(|_| (lcg(&mut seed) % 50) as u32).collect();
        for r in 0..8 {
            blocks.extend(&block);
            blocks.extend((0..(r * 3 + 1)).map(|_| 1000 + (lcg(&mut seed) % 400) as u32));
        }
        let sparse: Vec<u32> = (0..500).map(|_| (lcg(&mut seed) % 100_000) as u32).collect();
        let mut checks = 0;
        for (name, seq) in [("periodic", &periodic), ("dense", &dense), ("blocks", &blocks), ("sparse", &sparse)] {
            for depth in [4usize, 32] {
                for (k, mm) in [(3usize, 3usize), (3, 2), (1, 4), (3, 1)] {
                    let mut t = ExactRecencyTrie::new(depth);
                    let mut out = vec![];
                    for (i, &tok) in seq.iter().enumerate() {
                        t.append(tok);
                        let len = t.draft(k, mm, &mut out);
                        let (bl, bo) = brute(&seq[..=i], depth, k, mm);
                        assert_eq!((len, &out), (bl, &bo), "{name} depth {depth} k {k} min_match {mm} at token {i}");
                        checks += 1;
                    }
                }
            }
        }
        assert_eq!(checks, 8 * (periodic.len() + dense.len() + blocks.len() + sparse.len()));
        assert!(checks > 15_000);
    }

    #[test]
    fn a_draft_running_into_the_present_repeats_with_the_period() {
        let mut t = ExactRecencyTrie::new(32);
        for &x in &[1u32, 2, 3, 1, 2, 3, 1, 2] {
            t.append(x);
        }
        let mut out = vec![];
        // the suffix [.., 3, 1, 2] last ended at position 4; two tokens follow it, the rest repeat (period 3)
        assert_eq!(t.draft(6, 3, &mut out), 5);
        assert_eq!(out, [3, 1, 2, 3, 1, 2]);
        // a run of one token: period 1
        let mut r = ExactRecencyTrie::new(32);
        for _ in 0..5 {
            r.append(7);
        }
        assert_eq!(r.draft(3, 3, &mut out), 4);
        assert_eq!(out, [7, 7, 7]);
    }

    #[test]
    fn short_matches_and_empty_contexts_draft_nothing() {
        let mut t = ExactRecencyTrie::new(32);
        let mut out = vec![9];
        assert_eq!(t.draft(3, 3, &mut out), 0);
        assert!(out.is_empty());
        for &x in &[1u32, 2, 3, 4, 2, 3] {
            t.append(x);
        }
        assert_eq!(t.draft(3, 3, &mut out), 2);
        assert!(out.is_empty(), "a 2-token match must not draft at min_match 3");
        assert_eq!(t.draft(3, 2, &mut out), 2);
        assert_eq!(out, [4, 2, 3]);
        assert_eq!(t.draft(0, 2, &mut out), 2);
        assert!(out.is_empty());
    }

    #[test]
    fn config_defaults_off_and_clamps() {
        let none = SuffixCfg::parse(|_| None);
        assert_eq!(none, SuffixCfg { enabled: false, k: 3, min_match: 3, copy_run: 2 });
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string());
        let on = SuffixCfg::parse(env(&[("DSX_SPEC_SUFFIX", "1"), ("DSX_SPEC_K", "2"), ("DSX_SPEC_MIN_MATCH", "4"), ("DSX_SPEC_COPY_RUN", "0")]));
        assert_eq!(on, SuffixCfg { enabled: true, k: 2, min_match: 4, copy_run: 0 });
        // T = 5..6 does not fit the verifier's scratch: k is clamped to 3 (T = 4)
        let big = SuffixCfg::parse(env(&[("DSX_SPEC_SUFFIX", "1"), ("DSX_SPEC_K", "5"), ("DSX_SPEC_MIN_MATCH", "0")]));
        assert_eq!((big.k, big.min_match), (SPEC_MAX_K, 1));
        for off in ["0", "", "true", "yes"] {
            assert!(!SuffixCfg::parse(|k| (k == "DSX_SPEC_SUFFIX").then(|| off.to_string())).enabled, "{off:?}");
        }
        let junk = SuffixCfg::parse(env(&[("DSX_SPEC_SUFFIX", "1"), ("DSX_SPEC_K", "x"), ("DSX_SPEC_COPY_RUN", "-1")]));
        assert_eq!((junk.k, junk.copy_run), (3, 2));
    }

    #[test]
    fn drafting_is_armed_for_one_decoding_conversation_only() {
        let on = SuffixCfg { enabled: true, ..Default::default() };
        assert!(armed(&on, 1));
        for b in [0usize, 2, 3, 4, 8] {
            assert!(!armed(&on, b), "B = {b}");
        }
        assert!(!armed(&SuffixCfg::default(), 1));
    }

    #[test]
    fn the_copy_run_gate_opens_after_two_copied_tokens_and_closes_on_new_text() {
        let cfg = SuffixCfg { enabled: true, ..Default::default() };
        let prompt: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        let mut d = SuffixDrafter::new();
        assert_eq!(d.sync(1, &prompt), prompt.len());
        assert_eq!(d.copy_run(), 0, "prompt tokens open no run");
        // new text: no draft
        d.push(99);
        assert!(d.draft(&cfg, 3).is_empty());
        // copying the prompt: 12 after [10, 11] is the first seen trigram, 13 the second
        for t in [10u32, 11] {
            d.push(t);
            assert_eq!(d.copy_run(), 0);
        }
        d.push(12);
        assert_eq!(d.copy_run(), 1);
        assert!(d.draft(&cfg, 3).is_empty(), "one copied token keeps the gate shut");
        d.push(13);
        assert_eq!(d.copy_run(), 2);
        assert_eq!(d.draft(&cfg, 3), [14, 15, 16]);
        assert_eq!(d.draft(&cfg, 2), [14, 15], "room caps the draft");
        assert!(d.draft(&cfg, 0).is_empty());
        // ungated: a first match drafts at once
        let open = SuffixCfg { copy_run: 0, ..cfg };
        let mut u = SuffixDrafter::new();
        u.sync(1, &prompt);
        for t in [10u32, 11, 12] {
            u.push(t);
        }
        assert_eq!(u.draft(&open, 3), [13, 14, 15]);
        // new text closes the gate again
        d.push(500);
        assert_eq!(d.copy_run(), 0);
        assert!(d.draft(&cfg, 3).is_empty());
    }

    #[test]
    fn sync_appends_rebuilds_and_matches_a_fresh_drafter() {
        let mut seed = 7u64;
        let hist: Vec<u32> = (0..3000).map(|_| (lcg(&mut seed) % 40) as u32).collect();
        let cfg = SuffixCfg { enabled: true, copy_run: 0, ..Default::default() };
        let fresh = |h: &[u32]| {
            let mut f = SuffixDrafter::new();
            f.sync(0, h);
            f
        };
        let same = |a: &mut SuffixDrafter, b: &mut SuffixDrafter| {
            assert_eq!(a.tokens(), b.tokens());
            assert_eq!(a.draft(&cfg, 3).to_vec(), b.draft(&cfg, 3).to_vec());
        };
        let mut d = SuffixDrafter::new();
        // a new request extending the cached conversation reads only the new tokens
        assert_eq!(d.sync(1, &hist[..1000]), 1000);
        assert_eq!(d.sync(2, &hist[..1800]), 800);
        same(&mut d, &mut fresh(&hist[..1800]));
        // already in step: nothing to read
        assert_eq!(d.sync(2, &hist[..1800]), 0);
        // tokens the request decoded without the drafter (batched turns) are appended
        assert_eq!(d.sync(2, &hist[..1900]), 100);
        same(&mut d, &mut fresh(&hist[..1900]));
        // a rewind (shorter state) rebuilds, and so does an edit at equal length
        assert_eq!(d.sync(3, &hist[..700]), 700);
        same(&mut d, &mut fresh(&hist[..700]));
        let mut edited = hist[..700].to_vec();
        edited[350] ^= 1;
        assert_eq!(d.sync(4, &edited), 700);
        same(&mut d, &mut fresh(&edited));
        // the same request, drafter ahead of the state (its pass failed): rebuilt to the state
        d.push(1);
        d.push(2);
        assert_eq!(d.sync(4, &edited), 700);
        same(&mut d, &mut fresh(&edited));
        // unpark into a slot another request used: invalidated, the tokens are checked again
        d.invalidate();
        assert_eq!(d.sync(4, &edited), 0);
        assert_eq!(d.copy_run(), 0);
    }

    #[test]
    fn the_copy_run_after_a_resync_counts_only_generated_tokens() {
        let prompt: Vec<u32> = (0..50).collect();
        let mut d = SuffixDrafter::new();
        d.sync(1, &prompt);
        for t in [5u32, 6, 7, 8] {
            d.push(t);
        }
        assert_eq!(d.copy_run(), 2);
        // the same request continues after tokens decoded elsewhere: they count as generated
        let mut hist = d.tokens().to_vec();
        hist.extend([9u32, 10]);
        d.sync(1, &hist);
        assert_eq!(d.copy_run(), 4);
        // another request: its prompt opens no run
        d.sync(2, &hist);
        assert_eq!(d.copy_run(), 0);
    }

    #[test]
    fn greedy_acceptance_covers_none_some_and_all() {
        let drafts = [7u32, 8, 9];
        assert_eq!(accept_greedy(&[1, 2, 3, 4], &drafts), (0, 1), "full rejection: the model's own token");
        assert_eq!(accept_greedy(&[7, 2, 3, 4], &drafts), (1, 2));
        assert_eq!(accept_greedy(&[7, 8, 3, 4], &drafts), (2, 3));
        assert_eq!(accept_greedy(&[7, 8, 9, 4], &drafts), (3, 4), "full acceptance: the bonus token");
        // a later agreement after a miss does not count
        assert_eq!(accept_greedy(&[1, 8, 9, 4], &drafts), (0, 1));
        assert_eq!(accept_greedy(&[5], &[]), (0, 5));
    }

    #[test]
    fn a_run_stops_at_a_stop_token_and_at_the_token_budget() {
        let drafts = [7u32, 8, 9];
        let never = |_: u32| false;
        assert_eq!(clip_run(&drafts, 3, 100, never), (3, None));
        // `left` counts the token after the drafts: 2 left = one draft and the next token
        assert_eq!(clip_run(&drafts, 3, 2, never), (1, None));
        assert_eq!(clip_run(&drafts, 3, 1, never), (0, None));
        assert_eq!(clip_run(&drafts, 3, 0, never), (0, None));
        // a stop token among the accepted drafts is the token after the kept ones, never part of the state
        assert_eq!(clip_run(&drafts, 3, 100, |t| t == 8), (1, Some(8)));
        assert_eq!(clip_run(&drafts, 3, 100, |t| t == 7), (0, Some(7)));
        // a stop token the model did not accept changes nothing
        assert_eq!(clip_run(&drafts, 1, 100, |t| t == 9), (1, None));
        // the budget cuts before a later stop token is reached
        assert_eq!(clip_run(&drafts, 3, 2, |t| t == 9), (1, None));
    }

    #[test]
    fn rust_trie_stays_small_and_fast_on_a_long_context() {
        let mut seed = 99u64;
        // a mix of repeated blocks and noise, 64K tokens
        let block: Vec<u32> = (0..512).map(|_| (lcg(&mut seed) % 20_000) as u32).collect();
        let mut t = ExactRecencyTrie::new(TRIE_DEPTH);
        let mut n = 0usize;
        while n < 64_000 {
            if lcg(&mut seed) % 3 == 0 {
                for &b in &block {
                    t.append(b);
                }
                n += block.len();
            } else {
                for _ in 0..256 {
                    t.append((lcg(&mut seed) % 120_000) as u32);
                }
                n += 256;
            }
        }
        assert!(t.heap_bytes() < 32 << 20, "{} bytes for {n} tokens", t.heap_bytes());
        let mut out = vec![];
        for &b in &block[..40] {
            t.append(b);
        }
        assert_eq!(t.draft(3, 3, &mut out), TRIE_DEPTH);
        assert_eq!(out, block[40..43]);
    }

    // ---- blind-review fixes: B1, B2, B3 / N2, B4, B6, N3 ----

    #[test]
    fn b1_tail_skip_refuses_drafting_and_verify_passes() {
        let on = SuffixCfg { enabled: true, ..Default::default() };
        let plain = PassEnv::default();
        for r in 1..=5 {
            let env = PassEnv { tail_skip: Some(r), ..plain };
            let (cfg, why) = on.gated(env);
            assert!(!cfg.enabled, "DSX_TAIL_SKIP={r} must switch drafting off");
            assert!(why.unwrap().contains(&format!("DSX_TAIL_SKIP={r}")));
            assert!(!armed(&cfg, 1));
            assert!(!causal_allowed(true, env), "no verify pass under DSX_TAIL_SKIP={r}");
        }
        // without the tail skip nothing changes, and a drafter that was off stays quietly off
        assert_eq!(on.gated(plain), (on, None));
        assert_eq!(SuffixCfg::default().gated(PassEnv { tail_skip: Some(5), ..plain }), (SuffixCfg::default(), None));
        assert!(causal_allowed(true, plain));
        assert!(!causal_allowed(false, plain));
    }

    /// `DSX_DEFER=3` with `DSX_DEFER_MULTI=0`: `handoff::defer_for(1)` is `Some(3)`, `defer_for(2)` is `None`. Plain
    /// steps defer experts and multi-row passes do not, so a pass is not what a plain step computes: refused.
    #[test]
    fn b7_deferral_that_differs_between_steps_and_passes_refuses_drafting_and_verify_passes() {
        let on = SuffixCfg { enabled: true, ..Default::default() };
        for rank in 1..=6 {
            let split = PassEnv { tail_skip: None, defer_one: Some(rank), defer_multi: None };
            let why = split.refusal().expect("differing deferral must refuse verify passes");
            assert!(why.contains("DSX_DEFER") && why.contains("DSX_DEFER_MULTI=0") && why.contains(&format!("rank {rank}")), "{why}");
            let (cfg, log) = on.gated(split);
            assert!(!cfg.enabled && !armed(&cfg, 1), "DSX_DEFER={rank} DSX_DEFER_MULTI=0 must switch drafting off");
            let log = log.expect("the refusal is logged");
            assert!(log.contains("DSX_SPEC_SUFFIX=1 is refused") && log.contains("decoding stays plain"), "{log}");
            assert!(!causal_allowed(true, split), "no verify pass (DSX_SPEC_SUFFIX or DSX_SPEC_CAUSAL)");
            // plain decode writes the states: the fingerprint does not name drafting
            assert_eq!(ident_tag(&on, split), None);
            // the same deferral for steps and passes (DSX_DEFER_MULTI unset): passes compute what steps compute
            let same = PassEnv { tail_skip: None, defer_one: Some(rank), defer_multi: Some(rank) };
            assert_eq!(same.refusal(), None);
            assert_eq!(on.gated(same), (on, None));
            assert!(causal_allowed(true, same));
            // any other difference refuses as well (ranks that differ, or deferral in passes only)
            assert!(PassEnv { tail_skip: None, defer_one: Some(rank), defer_multi: Some(rank + 1) }.refusal().is_some());
            assert!(PassEnv { tail_skip: None, defer_one: None, defer_multi: Some(rank) }.refusal().is_some());
        }
        // no deferral at all: allowed; a drafter that was off stays quietly off under a differing deferral
        assert_eq!(PassEnv::default().refusal(), None);
        let split = PassEnv { tail_skip: None, defer_one: Some(3), defer_multi: None };
        assert_eq!(SuffixCfg::default().gated(split), (SuffixCfg::default(), None));
        // the tail skip is named first when both apply
        assert!(PassEnv { tail_skip: Some(2), ..split }.refusal().unwrap().contains("DSX_TAIL_SKIP=2"));
    }

    #[test]
    fn n3_the_numerics_fingerprint_names_drafting_only_when_it_runs() {
        let on = SuffixCfg { enabled: true, ..Default::default() };
        let plain = PassEnv::default();
        assert_eq!(ident_tag(&on, plain).as_deref(), Some(":spec=suffix4"));
        assert_eq!(ident_tag(&SuffixCfg::default(), plain), None);
        // refused under the tail skip: states are written by plain decode, the fingerprint says so
        assert_eq!(ident_tag(&on, PassEnv { tail_skip: Some(5), ..plain }), None);
    }

    #[test]
    fn b3_n2_a_replaced_state_of_the_same_length_is_noticed() {
        let cfg = SuffixCfg { enabled: true, copy_run: 0, ..Default::default() };
        let a: Vec<u32> = (0..200).map(|i| i % 17).collect();
        let mut b = a.clone();
        b[150] = 999;
        let mut d = SuffixDrafter::new();
        d.sync(7, &a);
        // in step and not invalidated: the same request's state is trusted at equal length (the fast path)
        assert_eq!(d.sync(7, &a), 0);
        // the slot's state was replaced (import / adopted prefix / rewind) at the same position, same request
        d.invalidate();
        assert_eq!(d.sync(7, &b), 200, "the replaced state must be read again");
        assert_eq!(d.tokens(), &b[..]);
        let mut fresh = SuffixDrafter::new();
        fresh.sync(7, &b);
        assert_eq!(d.draft(&cfg, 3).to_vec(), fresh.draft(&cfg, 3).to_vec());
        // invalidated but unchanged: nothing is read and the copy run survives
        let mut d = SuffixDrafter::new();
        d.sync(1, &(0..50).collect::<Vec<u32>>());
        for t in [5u32, 6, 7, 8] {
            d.push(t);
        }
        let hist = d.tokens().to_vec();
        assert_eq!(d.copy_run(), 2);
        d.invalidate();
        assert_eq!(d.sync(1, &hist), 0);
        assert_eq!(d.copy_run(), 2);
        // invalidated and shorter (a rewind inside the same request): rebuilt
        d.invalidate();
        assert_eq!(d.sync(1, &hist[..30]), 30);
        assert_eq!(d.copy_run(), 0);
    }

    /// Reference for barriers: the suffix may not reach back past the last id >= `limit`, drafts end before one.
    fn brute_barrier(ctx: &[u32], depth: usize, k: usize, min_match: usize, limit: u32) -> (usize, Vec<u32>) {
        let n = ctx.len();
        let clean = ctx.iter().rev().take_while(|&&t| t < limit).count();
        let depth = depth.min(clean);
        if n < 2 || depth == 0 {
            return (0, vec![]);
        }
        let (len, mut out) = brute(ctx, depth, k, min_match);
        if let Some(i) = out.iter().position(|&t| t >= limit) {
            out.truncate(i);
        }
        (len, out)
    }

    #[test]
    fn b4_multimodal_synthetic_ids_are_barriers_never_drafts() {
        // a conversation with image spans: its tokens key every image position with an id from 0xf000_0000 up, and
        // the same image (the same keys) comes twice, followed by the same text
        let vocab = 129_280usize;
        let image: Vec<u32> = (0..64).map(|i| SYNTHETIC_BASE + 0x1234 + i).collect();
        let text: Vec<u32> = vec![11, 12, 13, 14, 15, 16, 17, 18];
        let mut hist: Vec<u32> = vec![1, 2, 3];
        for _ in 0..2 {
            hist.extend(&image);
            hist.extend(&text);
        }
        let cfg = SuffixCfg { enabled: true, copy_run: 0, min_match: 1, ..Default::default() };
        let mut d = SuffixDrafter::with_vocab(vocab);
        let mut drafted_any = false;
        for (i, &t) in hist.iter().enumerate() {
            if i == 0 {
                d.sync(1, &hist[..1]);
            } else {
                d.push(t);
            }
            let drafts = d.draft(&cfg, 3).to_vec();
            assert!(all_in_vocab(&drafts, vocab), "a synthetic id was drafted after token {i}: {drafts:x?}");
            if t >= SYNTHETIC_BASE {
                // right after an image key there is no match to draft from, although the same key came before
                assert!(drafts.is_empty(), "drafted across an image key at {i}");
            }
            drafted_any |= !drafts.is_empty();
        }
        assert!(drafted_any, "the repeated text after the image must still draft");
        // the text before the second image would be followed by image keys in its earlier occurrence: no draft
        let mut d = SuffixDrafter::with_vocab(vocab);
        let mut h2: Vec<u32> = vec![1, 2, 3];
        h2.extend(&image);
        h2.extend([9u32, 9, 1, 2, 3]);
        d.sync(1, &h2);
        assert!(d.draft(&cfg, 3).is_empty(), "the continuation of [1, 2, 3] is an image key");
        // ids at or past the vocabulary are barriers too, also below 0xf000_0000
        let mut d = SuffixDrafter::with_vocab(100);
        d.sync(1, &[5, 6, 7, 100, 5, 6, 7]);
        assert!(d.draft(&cfg, 3).is_empty(), "token 100 is outside a 100-token vocabulary");
        let mut d = SuffixDrafter::with_vocab(101);
        d.sync(1, &[5, 6, 7, 100, 5, 6, 7]);
        assert_eq!(d.draft(&cfg, 3), &[100, 5, 6]);
        // a drafter that does not know the vocabulary still never drafts a synthetic id
        assert_eq!(ExactRecencyTrie::new(8).limit(), SYNTHETIC_BASE);
        assert!(!all_in_vocab(&[3, SYNTHETIC_BASE], usize::MAX));
        assert!(!all_in_vocab(&[3, 200], 200));
        assert!(all_in_vocab(&[3, 199], 200));
        assert!(all_in_vocab(&[], 0));
    }

    #[test]
    fn b4_the_trie_with_barriers_matches_brute_force_and_never_panics() {
        let mut seed = 4040u64;
        let limit = 50u32;
        // small alphabet with barriers sprinkled in, including the extreme ids
        let seq: Vec<u32> = (0..1500)
            .map(|_| match lcg(&mut seed) % 23 {
                0 => SYNTHETIC_BASE + (lcg(&mut seed) % 3) as u32,
                1 => u32::MAX,
                2 => limit + (lcg(&mut seed) % 2) as u32,
                _ => (lcg(&mut seed) % 4) as u32,
            })
            .collect();
        for depth in [4usize, 32] {
            for (k, mm) in [(3usize, 3usize), (3, 1), (1, 2)] {
                let mut t = ExactRecencyTrie::with_limit(depth, limit);
                let mut out = vec![];
                for (i, &tok) in seq.iter().enumerate() {
                    t.append(tok);
                    let len = t.draft(k, mm, &mut out);
                    let (bl, bo) = brute_barrier(&seq[..=i], depth, k, mm, limit);
                    assert_eq!((len, &out), (bl, &bo), "depth {depth} k {k} min_match {mm} at token {i}");
                    assert!(out.iter().all(|&d| d < limit));
                }
            }
        }
    }

    #[test]
    fn b6_only_kept_rows_count_for_invalid_numbers() {
        // 4 rows, 3 drafts. The rejected draft rows (past the accepted ones) are bad: nothing is cut, nothing counts
        assert_eq!(cut_at_bad_row(1, &[false, false, true, true]), 1);
        assert_eq!(kept_nonfinite(&[false, false, true, true], 2), 0);
        assert_eq!(cut_at_bad_row(0, &[false, true, true, true]), 0);
        assert_eq!(kept_nonfinite(&[false, true, true, true], 1), 0);
        // a bad row among the kept ones ends the run there and counts once, like a plain step with such logits
        assert_eq!(cut_at_bad_row(3, &[false, true, false, true]), 1);
        assert_eq!(kept_nonfinite(&[false, true, false, true], 2), 1);
        // the current token's own row is bad: only it is kept
        assert_eq!(cut_at_bad_row(3, &[true, false, false, false]), 0);
        assert_eq!(kept_nonfinite(&[true, false, false, false], 1), 1);
        // the last accepted row is bad: all accepted drafts stay, it counts
        assert_eq!(cut_at_bad_row(2, &[false, false, true, false]), 2);
        assert_eq!(kept_nonfinite(&[false, false, true, false], 3), 1);
        // clean passes
        assert_eq!(cut_at_bad_row(3, &[false; 4]), 3);
        assert_eq!(kept_nonfinite(&[false; 4], 4), 0);
        // exhaustively: the kept rows never include a row after the first bad one, and rejected rows never count
        for mask in 0u32..16 {
            let bad: Vec<bool> = (0..4).map(|i| mask >> i & 1 == 1).collect();
            for accepted in 0..4usize {
                let a = cut_at_bad_row(accepted, &bad);
                assert!(a <= accepted);
                assert!(bad[..a].iter().all(|&b| !b), "a bad row before the last kept one: mask {mask:04b} accepted {accepted}");
                assert_eq!(kept_nonfinite(&bad, a + 1), u64::from(bad[a]));
                let mut rejected_flipped = bad.clone();
                for b in rejected_flipped.iter_mut().skip(accepted + 1) {
                    *b = !*b;
                }
                assert_eq!(cut_at_bad_row(accepted, &rejected_flipped), a, "a rejected row changed the kept rows");
                assert_eq!(kept_nonfinite(&rejected_flipped, a + 1), kept_nonfinite(&bad, a + 1));
            }
        }
    }

    /// The worker loop of `dsx_core::server::engine::run_batch` for one request, in the order it works: a closed
    /// client ends the request before a step; a step's token ends it when it is a stop token (not sent), when its send
    /// fails, or when the budget is reached after sending it. Returns (tokens sent, tokens in the conversation state).
    fn worker(model: impl Fn(u32) -> u32, drafts_per_turn: usize, wrong_at: usize, start: u32, max_new: usize, stops: &[u32], gone_after: usize, send_fails_at: usize) -> (Vec<u32>, Vec<u32>) {
        let (mut sent, mut state, mut pending, mut generated) = (vec![], vec![], start, 0usize);
        let mut run: Option<DraftRun> = None;
        // settle: what `Turns::spec_settle` does with the run
        let settle = |run: &mut Option<DraftRun>, state: &mut Vec<u32>, pending: &mut u32| {
            if let Some(r) = run.take() {
                if r.commit_rows() > 0 {
                    state.push(*pending);
                    state.extend_from_slice(r.committed());
                    *pending = r.pending().unwrap();
                }
            }
        };
        loop {
            if sent.len() >= gone_after {
                break; // disconnects are looked at before every step
            }
            // one engine step: a token of the run in flight, or a new turn
            let tok = match run.as_mut().and_then(|r| r.release()) {
                Some(t) => t,
                None => {
                    settle(&mut run, &mut state, &mut pending);
                    if drafts_per_turn == 0 {
                        state.push(pending);
                        pending = model(pending);
                        pending
                    } else {
                        let mut drafts = vec![];
                        let mut p = pending;
                        for i in 0..drafts_per_turn.min((max_new - generated).saturating_sub(1)) {
                            p = model(p);
                            drafts.push(if i >= wrong_at { p + 1000 } else { p });
                        }
                        if let Some(i) = drafts.iter().position(|t| stops.contains(t)) {
                            drafts.truncate(i);
                        }
                        let rows: Vec<u32> = std::iter::once(pending).chain(drafts.iter().copied()).map(&model).collect();
                        let (accepted, next) = accept_greedy(&rows, &drafts);
                        let mut r = DraftRun::new(&drafts[..accepted], next);
                        let t = r.release().unwrap();
                        run = Some(r);
                        t
                    }
                }
            };
            if stops.contains(&tok) {
                break;
            }
            if sent.len() >= send_fails_at {
                break;
            }
            sent.push(tok);
            generated += 1;
            if generated >= max_new {
                break;
            }
        }
        // `finish`: the run in flight is settled with what was reported
        settle(&mut run, &mut state, &mut pending);
        (sent, state)
    }

    #[test]
    fn b2_a_run_commits_only_what_plain_decode_would_have_in_its_state() {
        let model = |prev: u32| (prev * 7 + 3) % 23;
        let stops = [11u32];
        let mut cut_runs = 0usize;
        for start in 0..23u32 {
            for max_new in 1..8usize {
                for gone_after in 0..9usize {
                    for send_fails_at in [0usize, 1, 2, 3, 5, usize::MAX] {
                        let plain = worker(model, 0, 0, start, max_new, &stops, gone_after, send_fails_at);
                        for wrong_at in 0..4usize {
                            let drafted = worker(model, 3, wrong_at, start, max_new, &stops, gone_after, send_fails_at);
                            let at = format!("start {start} max_new {max_new} gone_after {gone_after} send_fails_at {send_fails_at} wrong_at {wrong_at}");
                            assert_eq!(drafted.0, plain.0, "tokens sent: {at}");
                            assert_eq!(drafted.1, plain.1, "conversation state: {at}");
                            // nothing enters the state that was not sent first (the current token was sent earlier)
                            assert!(drafted.1.len() <= 1 + drafted.0.len(), "undisclosed tokens in the state: {at}");
                            assert!(drafted.1.iter().skip(1).zip(&drafted.0).all(|(s, t)| s == t), "{at}");
                            cut_runs += usize::from(wrong_at > 0 && (gone_after < 9 || send_fails_at < usize::MAX));
                        }
                    }
                }
            }
        }
        assert!(cut_runs > 1000);
    }

    #[test]
    fn b2_a_run_releases_one_token_per_step_and_settles_on_what_was_released() {
        let mut r = DraftRun::new(&[7, 8, 9], 4);
        // nothing reported (the request ended before its first token of the run): the pass is dropped
        assert_eq!((r.commit_rows(), r.pending(), r.committed().len()), (0, None, 0));
        assert_eq!(r.release(), Some(7));
        // one reported: the current token enters the state, the reported draft stays pending
        assert_eq!((r.commit_rows(), r.pending(), r.committed()), (1, Some(7), &[][..]));
        assert_eq!(r.release(), Some(8));
        assert_eq!((r.commit_rows(), r.pending(), r.committed()), (2, Some(8), &[7][..]));
        assert_eq!(r.release(), Some(9));
        assert!(!r.all_released());
        assert_eq!(r.release(), Some(4));
        assert!(r.all_released());
        assert_eq!((r.commit_rows(), r.pending(), r.committed()), (4, Some(4), &[7, 8, 9][..]));
        assert_eq!(r.release(), None);
        assert_eq!(r.released(), 4);
        // no accepted draft: the run is just the model's own next token
        let mut r = DraftRun::new(&[], 5);
        assert_eq!(r.release(), Some(5));
        assert!(r.all_released());
        assert_eq!((r.commit_rows(), r.pending(), r.committed()), (1, Some(5), &[][..]));
    }
}
