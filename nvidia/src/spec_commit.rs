//! Where a speculative verify pass on one conversation puts its rows, and what keeping a prefix of it commits
//! Pure index arithmetic, shared by `GpuModel::verify_step_causal` / `spec_commit` and by
//! the host reference model in this file's tests.
//!
//! A pass feeds `T` tokens at positions `p0 .. p0 + T` (row `i` at `p0 + i`): row 0 is the token already chosen (it is
//! always kept), rows `1..T` are drafts. The rule that makes rejection exact is that **a draft row never overwrites
//! conversation state**:
//!
//! * Window ring: row 0 writes its slot `p0 % W` (as a plain step does; no row of the pass reads the entry it
//!   replaces, position `p0 - W`). Rows `1..T` write spill rows `W + i - 1` behind the ring, and each row's window
//!   table names, oldest first, the ring slot or the spill row of every position it may see (`window_entry`).
//! * Compressor carry (ratio >= 2): every row's kv / score rows go to a journal laid out by position, seeded with the
//!   carry slots of the open group, and a group that closes inside the pass pools from the journal. The carry itself is
//!   not written.
//! * Compressed and index-key rows are appended behind the committed row counts: rows there are not part of the
//!   state (nothing reads at or past a count), and the next token that closes the same group rewrites them.
//! * Position, Engram history and logits move only on commit.
//!
//! Keeping `kept` rows (1..=T) then copies spill rows `1..kept` into their ring slots, the last `min(ratio, kept)` kept
//! positions' journal rows into their carry slots, and sets the row counts to the groups the kept positions closed.
//! Rejected rows need no undo: nothing they wrote is reachable.

/// Ring row (slot or spill row) that row `i` of a pass starting at `p0` writes.
pub fn ring_row(p0: usize, i: usize, w: usize) -> usize {
    if i == 0 { p0 % w } else { w + i - 1 }
}

/// Spill rows a ring needs behind its `W` slots for passes of up to `t` rows.
pub fn spill_rows(t: usize) -> usize {
    t.saturating_sub(1)
}

/// Entry `j` (0 = oldest) of row `i`'s window table: the ring row holding position `p0 + i - (w - 1) + j`, or -1
/// before the start of the conversation. The order is a plain step's (`step_inner_body`), so the attention sums run
/// in the same order.
pub fn window_entry(p0: usize, i: usize, w: usize, j: usize) -> i32 {
    let p = p0 + i;
    if p + j + 1 < w {
        return -1;
    }
    let q = p + j + 1 - w;
    if q > p0 { (w + (q - p0) - 1) as i32 } else { (q % w) as i32 }
}

/// Row `i`'s whole window table (`w` entries).
pub fn window_table(p0: usize, i: usize, w: usize) -> impl Iterator<Item = i32> {
    (0..w).map(move |j| window_entry(p0, i, w, j))
}

/// Journal rows per carry buffer for a pass of `t` rows: `ratio - 1` seed rows, then one per row of the pass.
pub fn journal_rows(ratio: usize, t: usize) -> usize {
    ratio.saturating_sub(1) + t
}

/// Journal row of pass row `i` (position `p0 + i`); journal row `m` holds position `p0 - (ratio - 1) + m`.
pub fn journal_row(ratio: usize, i: usize) -> usize {
    ratio - 1 + i
}

/// A run of rows to copy: `rows` rows from row `src` of one buffer to row `dst` of another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowCopy {
    pub src: usize,
    pub dst: usize,
    pub rows: usize,
}

/// The carry slots a pass starting at `p0` reads before its first row: the positions of the open group
/// (`p0 - p0 % ratio .. p0`, carry slots `0 .. p0 % ratio`) go to the journal rows just before row 0's.
pub fn journal_seed(p0: usize, ratio: usize) -> Option<RowCopy> {
    let open = p0 % ratio;
    (ratio > 1 && open > 0).then(|| RowCopy { src: 0, dst: ratio - 1 - open, rows: open })
}

/// When pass row `i` closes a group of `ratio` positions: the first of the `ratio` journal rows the pooling reads
/// (in slot order, as the carry holds them in a plain step).
pub fn pool_from(p0: usize, i: usize, ratio: usize) -> Option<usize> {
    ((p0 + i + 1) % ratio == 0).then(|| journal_row(ratio, i) + 1 - ratio)
}

/// Positions in `[p0, p0 + n)` that close a group of `ratio`: the compressed (and index-key) rows they append.
pub fn groups_closed(p0: usize, n: usize, ratio: usize) -> usize {
    let ratio = ratio.max(1);
    (p0 + n) / ratio - p0 / ratio
}

fn push_run(runs: &mut Vec<RowCopy>, src: usize, dst: usize) {
    match runs.last_mut() {
        Some(r) if r.src + r.rows == src && r.dst + r.rows == dst => r.rows += 1,
        _ => runs.push(RowCopy { src, dst, rows: 1 }),
    }
}

/// Spill rows -> ring slots for the kept draft rows `1..kept` (row 0 wrote its slot itself).
pub fn ring_commit(p0: usize, kept: usize, w: usize) -> Vec<RowCopy> {
    let mut runs = vec![];
    for i in 1..kept {
        push_run(&mut runs, ring_row(p0, i, w), (p0 + i) % w);
    }
    runs
}

/// Journal rows -> carry slots for the last `min(ratio, kept)` kept positions: afterwards every carry slot holds what
/// a token-by-token decode through position `p0 + kept - 1` left there (slots older positions wrote are untouched).
pub fn carry_commit(p0: usize, kept: usize, ratio: usize) -> Vec<RowCopy> {
    let mut runs = vec![];
    if ratio < 2 || kept == 0 {
        return runs;
    }
    for i in kept.saturating_sub(ratio)..kept {
        push_run(&mut runs, journal_row(ratio, i), (p0 + i) % ratio);
    }
    runs
}

/// Whether a pass verified on a conversation at (`position`, `state generation`) may still be committed on the live
/// one: only when nothing replaced or moved the state in between. The generation counts every replacement (a seat
/// swap, a restore, an imported state or rewind point, an adopted prefix), so a different conversation that happens
/// to stand at the same position is refused too.
pub fn pass_current(pass: (usize, u64), live: (usize, u64)) -> bool {
    pass == live
}

/// A cache's committed row count after keeping `kept` rows: `before` and `after` are its counts before the pass and
/// after all of its rows (a cache the pass did not append to keeps its count).
pub fn rows_kept(before: usize, after: usize, p0: usize, kept: usize, ratio: usize) -> usize {
    if after > before { before + groups_closed(p0, kept, ratio) } else { before }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_rows_and_window_tables_follow_a_plain_step() {
        // row 0's table is exactly a plain step's at p0 (oldest first, -1 before the start)
        for (p0, w) in [(0usize, 4usize), (1, 4), (3, 4), (4, 4), (9, 4), (130, 128)] {
            let plain: Vec<i32> = (1..=w).map(|i| { let s = (p0 + i) % w; if s <= p0 { s as i32 } else { -1 } }).collect();
            assert_eq!(window_table(p0, 0, w).collect::<Vec<_>>(), plain, "p0 {p0} w {w}");
        }
        // later rows see the pass's earlier rows in the spill, never the slot a draft would have overwritten
        assert_eq!(window_table(9, 2, 4).collect::<Vec<_>>(), [0, 1, 4, 5]); // positions 8, 9, 10, 11
        assert_eq!(window_table(1, 3, 4).collect::<Vec<_>>(), [1, 4, 5, 6]); // positions 1, 2, 3, 4
        assert_eq!(window_table(0, 1, 4).collect::<Vec<_>>(), [-1, -1, 0, 4]);
        assert_eq!([ring_row(9, 0, 4), ring_row(9, 1, 4), ring_row(9, 3, 4)], [1, 4, 6]);
        assert_eq!(spill_rows(4), 3);
    }

    #[test]
    fn commits_copy_only_kept_rows_in_wrapping_runs() {
        assert!(ring_commit(9, 1, 4).is_empty(), "a full rejection commits no spill row");
        // positions 10, 11 -> slots 2, 3: one run; position 12 wraps to slot 0
        assert_eq!(ring_commit(9, 3, 4), [RowCopy { src: 4, dst: 2, rows: 2 }]);
        assert_eq!(ring_commit(9, 4, 4), [RowCopy { src: 4, dst: 2, rows: 2 }, RowCopy { src: 6, dst: 0, rows: 1 }]);
        // ratio 2, p0 even: keeping 1 leaves p0 waiting in slot 0; keeping 2 fills slots 0, 1
        assert_eq!(carry_commit(10, 1, 2), [RowCopy { src: 1, dst: 0, rows: 1 }]);
        assert_eq!(carry_commit(10, 2, 2), [RowCopy { src: 1, dst: 0, rows: 2 }]);
        // keeping 3: the last two positions 11, 12 -> slots 1, 0 (two runs)
        assert_eq!(carry_commit(10, 3, 2), [RowCopy { src: 2, dst: 1, rows: 1 }, RowCopy { src: 3, dst: 0, rows: 1 }]);
        assert!(carry_commit(10, 3, 1).is_empty());
        assert_eq!(journal_seed(10, 2), None);
        assert_eq!(journal_seed(11, 2), Some(RowCopy { src: 0, dst: 0, rows: 1 }));
        assert_eq!(journal_seed(7, 4), Some(RowCopy { src: 0, dst: 0, rows: 3 }));
        assert_eq!(journal_seed(5, 4), Some(RowCopy { src: 0, dst: 2, rows: 1 }));
        assert_eq!(pool_from(11, 0, 2), Some(0));
        assert_eq!(pool_from(10, 1, 2), Some(1));
        assert_eq!(pool_from(10, 0, 2), None);
        assert_eq!((groups_closed(10, 4, 2), groups_closed(11, 1, 2), groups_closed(10, 1, 2), groups_closed(3, 4, 1)), (2, 1, 0, 4));
        assert_eq!(rows_kept(5, 7, 10, 2, 2), 6);
        assert_eq!(rows_kept(5, 5, 10, 2, 2), 5);
    }

    // ---- host reference model: the stateful mechanics of the decoder, one value per row ----

    #[derive(Clone, Copy)]
    struct LayerCfg {
        /// 0 = no compression; else positions per compressed row
        ratio: usize,
        /// owns a compressed cache (and, for ratio >= 2, the carry)
        src: bool,
    }

    #[derive(Clone, PartialEq, Debug)]
    struct Layer {
        /// `w` ring slots, then spill rows (scratch)
        ring: Vec<u64>,
        carry_k: Vec<u64>,
        carry_s: Vec<u64>,
        comp: Vec<u64>,
        n_comp: usize,
        n_idx: usize,
    }

    #[derive(Clone)]
    struct Sim {
        cfg: Vec<LayerCfg>,
        w: usize,
        layers: Vec<Layer>,
        pos: usize,
        hist: Vec<u32>,
    }

    fn mix(a: u64, b: u64) -> u64 {
        let mut z = a.rotate_left(17) ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^ (z >> 32)
    }

    const NGRAM: usize = 3;
    const CAP: usize = 4096;

    impl Sim {
        fn new(cfg: &[LayerCfg], w: usize) -> Sim {
            let layers = cfg
                .iter()
                .map(|c| Layer {
                    ring: vec![0; w + spill_rows(8)],
                    carry_k: vec![0; if c.src && c.ratio > 1 { c.ratio } else { 0 }],
                    carry_s: vec![0; if c.src && c.ratio > 1 { c.ratio } else { 0 }],
                    comp: vec![0; if c.src { CAP } else { 0 }],
                    n_comp: 0,
                    n_idx: 0,
                })
                .collect();
            Sim { cfg: cfg.to_vec(), w, layers, pos: 0, hist: vec![] }
        }

        /// what the conversation's state is: everything but scratch (spill rows, rows past the counts)
        fn state(&self) -> (usize, Vec<u32>, Vec<(Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>, usize, usize)>) {
            (self.pos, self.hist.clone(), self.layers.iter().map(|l| (l.ring[..self.w].to_vec(), l.carry_k.clone(), l.carry_s.clone(), l.comp[..l.n_comp].to_vec(), l.n_comp, l.n_idx)).collect())
        }

        fn embed(hist_with_token: &[u32], p: usize) -> u64 {
            let tok = *hist_with_token.last().unwrap();
            let gram = &hist_with_token[hist_with_token.len().saturating_sub(NGRAM)..];
            gram.iter().fold(mix(tok as u64, p as u64), |h, &t| mix(h, t as u64 + 77))
        }

        fn pool(k: &[u64], s: &[u64]) -> u64 {
            k.iter().zip(s).fold(0x51u64, |a, (&k, &s)| mix(mix(a, k), s))
        }

        /// the attention digest of one row: its window entries in table order, then the visible compressed rows of
        /// the layer's source
        fn attend(&self, li: usize, table: impl Iterator<Item = i32>, p: usize, comp_src: Option<usize>) -> u64 {
            let mut a = 0xA5u64;
            for e in table {
                a = mix(a, if e < 0 { 1 } else { self.layers[li].ring[e as usize] });
            }
            let ratio = self.cfg[li].ratio;
            if let (true, Some(s)) = (ratio > 0, comp_src) {
                let end = (p + 1) / ratio;
                assert!(end <= self.layers[s].n_comp, "row at {p} reads {end} rows of layer {s}, {} written", self.layers[s].n_comp);
                for r in 0..end {
                    a = mix(a, self.layers[s].comp[r]);
                }
            }
            a
        }

        /// one token, as a plain decode step: returns the logits digest
        fn step(&mut self, tok: u32) -> u64 {
            let p = self.pos;
            self.hist.push(tok);
            let mut h = Self::embed(&self.hist, p);
            let mut comp_src = None;
            for li in 0..self.cfg.len() {
                let c = self.cfg[li];
                self.layers[li].ring[p % self.w] = mix(h, 0x10 + li as u64);
                if c.ratio > 0 && c.src {
                    let l = &mut self.layers[li];
                    let lat = if c.ratio == 1 {
                        Some(mix(h, 0x20 + li as u64))
                    } else {
                        l.carry_k[p % c.ratio] = mix(h, 0x30 + li as u64);
                        l.carry_s[p % c.ratio] = mix(h, 0x40 + li as u64);
                        ((p + 1) % c.ratio == 0).then(|| Self::pool(&l.carry_k, &l.carry_s))
                    };
                    if let Some(lat) = lat {
                        l.comp[l.n_comp] = lat;
                        l.n_comp += 1;
                        l.n_idx += 1;
                    }
                    comp_src = Some(li);
                }
                let plain = (1..=self.w).map(|i| { let s = (p + i) % self.w; if s <= p { s as i32 } else { -1 } });
                let a = self.attend(li, plain, p, comp_src);
                h = mix(h, mix(a, li as u64));
            }
            self.pos += 1;
            h
        }

        /// a speculative pass over `toks`, layer by layer over all rows as the GPU runs it, with the production index
        /// functions; returns each row's logits digest and what `commit` needs
        fn verify(&mut self, toks: &[u32]) -> (Vec<u64>, Pass) {
            let (p0, t, w) = (self.pos, toks.len(), self.w);
            let before: Vec<(usize, usize)> = self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect();
            let mut ext = self.hist.clone();
            let mut h: Vec<u64> = toks
                .iter()
                .enumerate()
                .map(|(i, &tok)| {
                    ext.push(tok);
                    Self::embed(&ext, p0 + i)
                })
                .collect();
            let mut comp_src = vec![None; t];
            let mut journals = vec![];
            for li in 0..self.cfg.len() {
                let c = self.cfg[li];
                let carries = c.ratio > 1 && c.src;
                // the journal is scratch: garbage until seeded and written
                let mut jk = vec![0xDEAD_0000 + li as u64; if carries { journal_rows(c.ratio, t) } else { 0 }];
                let mut js = jk.clone();
                if carries {
                    if let Some(seed) = journal_seed(p0, c.ratio) {
                        jk[seed.dst..seed.dst + seed.rows].copy_from_slice(&self.layers[li].carry_k[seed.src..seed.src + seed.rows]);
                        js[seed.dst..seed.dst + seed.rows].copy_from_slice(&self.layers[li].carry_s[seed.src..seed.src + seed.rows]);
                    }
                }
                let mut tables = vec![];
                for i in 0..t {
                    self.layers[li].ring[ring_row(p0, i, w)] = mix(h[i], 0x10 + li as u64);
                    if c.ratio > 0 && c.src {
                        let lat = if c.ratio == 1 {
                            Some(mix(h[i], 0x20 + li as u64))
                        } else {
                            let m = journal_row(c.ratio, i);
                            jk[m] = mix(h[i], 0x30 + li as u64);
                            js[m] = mix(h[i], 0x40 + li as u64);
                            pool_from(p0, i, c.ratio).map(|f| Self::pool(&jk[f..f + c.ratio], &js[f..f + c.ratio]))
                        };
                        if let Some(lat) = lat {
                            let l = &mut self.layers[li];
                            l.comp[l.n_comp] = lat;
                            l.n_comp += 1;
                            l.n_idx += 1;
                        }
                        comp_src[i] = Some(li);
                    }
                    tables.push(window_table(p0, i, w).collect::<Vec<_>>());
                }
                // attention for every row after all of the layer's writes: one batched launch on the GPU
                for i in 0..t {
                    let a = self.attend(li, tables[i].iter().copied(), p0 + i, comp_src[i]);
                    h[i] = mix(h[i], mix(a, li as u64));
                }
                journals.push((jk, js));
            }
            let after = self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect();
            (h, Pass { p0, toks: toks.to_vec(), before, after, journals })
        }

        fn commit(&mut self, pass: Pass, kept: usize) {
            assert!(kept >= 1 && kept <= pass.toks.len());
            for li in 0..self.cfg.len() {
                let c = self.cfg[li];
                let l = &mut self.layers[li];
                for r in ring_commit(pass.p0, kept, self.w) {
                    l.ring.copy_within(r.src..r.src + r.rows, r.dst);
                }
                if c.ratio > 1 && c.src {
                    let (jk, js) = &pass.journals[li];
                    for r in carry_commit(pass.p0, kept, c.ratio) {
                        l.carry_k[r.dst..r.dst + r.rows].copy_from_slice(&jk[r.src..r.src + r.rows]);
                        l.carry_s[r.dst..r.dst + r.rows].copy_from_slice(&js[r.src..r.src + r.rows]);
                    }
                }
                l.n_comp = rows_kept(pass.before[li].0, pass.after[li].0, pass.p0, kept, c.ratio);
                l.n_idx = rows_kept(pass.before[li].1, pass.after[li].1, pass.p0, kept, c.ratio);
            }
            self.hist.extend(&pass.toks[..kept]);
            self.pos = pass.p0 + kept;
        }

        /// a pass that failed before any commit: only the row counts moved
        fn abort(&mut self, pass: Pass) {
            for (l, b) in self.layers.iter_mut().zip(&pass.before) {
                (l.n_comp, l.n_idx) = *b;
            }
        }
    }

    struct Pass {
        p0: usize,
        toks: Vec<u32>,
        before: Vec<(usize, usize)>,
        after: Vec<(usize, usize)>,
        journals: Vec<(Vec<u64>, Vec<u64>)>,
    }

    fn cfgs() -> Vec<LayerCfg> {
        vec![
            LayerCfg { ratio: 0, src: false },
            LayerCfg { ratio: 1, src: true },
            LayerCfg { ratio: 1, src: false },
            LayerCfg { ratio: 2, src: true },
            LayerCfg { ratio: 2, src: false },
            LayerCfg { ratio: 4, src: true },
            LayerCfg { ratio: 4, src: false },
            LayerCfg { ratio: 0, src: false },
        ]
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    /// Every prefix length of every pass size, at every start position across ring wraps and group boundaries:
    /// rejecting none, some or all drafts leaves exactly the state of decoding the kept tokens one at a time, each
    /// verified row equals that decode's logits, and N further tokens stay identical.
    #[test]
    fn any_kept_prefix_equals_decoding_one_token_at_a_time() {
        const N_AFTER: usize = 24;
        let mut seed = 0x61_14_04u64;
        let mut cases = 0;
        for w in [4usize, 8, 16] {
            for p0 in 0..(3 * w + 9) {
                for t in 2..=4usize {
                    let prompt: Vec<u32> = (0..p0).map(|_| (lcg(&mut seed) % 50) as u32).collect();
                    let toks: Vec<u32> = (0..t).map(|_| (lcg(&mut seed) % 50) as u32).collect();
                    let tail: Vec<u32> = (0..N_AFTER).map(|_| (lcg(&mut seed) % 50) as u32).collect();
                    let mut base = Sim::new(&cfgs(), w);
                    for &x in &prompt {
                        base.step(x);
                    }
                    // the reference logits of every row: the tokens one at a time
                    let mut seq = base.clone();
                    let ref_logits: Vec<u64> = toks.iter().map(|&x| seq.step(x)).collect();
                    for kept in 1..=t {
                        let mut plain = base.clone();
                        for &x in &toks[..kept] {
                            plain.step(x);
                        }
                        let mut spec = base.clone();
                        // scratch left by an earlier pass must not matter
                        for l in spec.layers.iter_mut() {
                            for r in l.ring[w..].iter_mut() {
                                *r = 0xBAD0_BAD0;
                            }
                        }
                        let (logits, pass) = spec.verify(&toks);
                        assert_eq!(logits, ref_logits, "w {w} p0 {p0} T {t}: verified rows differ from one-at-a-time logits");
                        spec.commit(pass, kept);
                        assert_eq!(spec.state(), plain.state(), "w {w} p0 {p0} T {t} kept {kept}: state after commit");
                        for (n, &x) in tail.iter().enumerate() {
                            assert_eq!(spec.step(x), plain.step(x), "w {w} p0 {p0} T {t} kept {kept}: logits {n} tokens after the pass");
                        }
                        assert_eq!(spec.state(), plain.state(), "w {w} p0 {p0} T {t} kept {kept}: state {N_AFTER} tokens later");
                        cases += 1;
                    }
                }
            }
        }
        assert!(cases > 700, "{cases} cases");
    }

    /// A long conversation of mixed plain steps and passes with random acceptance (reject-then-continue included),
    /// against the same tokens decoded one at a time.
    #[test]
    fn mixed_passes_and_steps_track_plain_decode_for_a_long_run() {
        for w in [8usize, 128] {
            let mut seed = 0xC0FFEE ^ w as u64;
            let mut plain = Sim::new(&cfgs(), w);
            let mut spec = Sim::new(&cfgs(), w);
            let (mut passes, mut rejected, mut full) = (0, 0, 0);
            while plain.pos < 1500 {
                let tok = (lcg(&mut seed) % 40) as u32;
                if lcg(&mut seed) % 3 == 0 {
                    assert_eq!(spec.step(tok), plain.step(tok));
                    continue;
                }
                let t = 2 + (lcg(&mut seed) % 3) as usize;
                let mut toks = vec![tok];
                toks.extend((1..t).map(|_| (lcg(&mut seed) % 40) as u32));
                let kept = 1 + (lcg(&mut seed) % t as u64) as usize;
                let (logits, pass) = spec.verify(&toks);
                spec.commit(pass, kept);
                for (i, &x) in toks[..kept].iter().enumerate() {
                    assert_eq!(logits[i], plain.step(x), "w {w} at {}: row {i}", plain.pos);
                }
                passes += 1;
                rejected += (kept == 1) as usize;
                full += (kept == t) as usize;
                assert_eq!(spec.state(), plain.state(), "w {w} at {}", plain.pos);
            }
            assert!(passes > 200 && rejected > 30 && full > 30, "{passes} passes, {rejected} fully rejected, {full} fully accepted");
        }
    }

    /// A pass that fails before commit leaves the conversation where it was (row counts restored), except row 0's
    /// ring slot, which no later token reads before rewriting it.
    #[test]
    fn an_aborted_pass_changes_nothing_a_later_token_can_see() {
        let mut seed = 5u64;
        for p0 in [0usize, 3, 7, 8, 21] {
            let mut plain = Sim::new(&cfgs(), 8);
            for _ in 0..p0 {
                plain.step((lcg(&mut seed) % 30) as u32);
            }
            let mut spec = plain.clone();
            let (_, pass) = spec.verify(&[1, 2, 3, 4]);
            spec.abort(pass);
            let (a, b) = (spec.state(), plain.state());
            assert_eq!((a.0, &a.1), (b.0, &b.1));
            for (li, (x, y)) in a.2.iter().zip(&b.2).enumerate() {
                assert_eq!((&x.1, &x.2, &x.3, x.4, x.5), (&y.1, &y.2, &y.3, y.4, y.5), "layer {li}: carry and rows");
            }
            for _ in 0..20 {
                let tok = (lcg(&mut seed) % 30) as u32;
                assert_eq!(spec.step(tok), plain.step(tok), "p0 {p0}");
            }
            assert_eq!(spec.state(), plain.state());
        }
    }

    #[test]
    fn b3_a_pass_is_refused_after_any_state_replacement_even_at_the_same_position() {
        assert!(pass_current((1000, 7), (1000, 7)));
        // an imported state / adopted prefix / rewind that lands on the same position
        assert!(!pass_current((1000, 7), (1000, 8)));
        assert!(!pass_current((1000, 7), (999, 7)));
        assert!(!pass_current((1000, 7), (1001, 8)));
    }

    /// Every function that replaces the live conversation state reports it (`state_replaced`: the generation moves
    /// and a pass waiting for its commit is dropped). A compile-time list would be better; this keeps the three the
    /// blind review found, and the older ones, from losing the call again.
    #[test]
    fn b3_every_state_replacement_reports_itself() {
        let body = |src: &str, name: &str| -> String {
            let at = src.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("fn {name} not found"));
            let rest = &src[at..];
            // up to the next method of the impl, whatever its visibility
            let end = ["\n    pub fn ", "\n    fn ", "\n    pub(", "\n}\n"].iter().filter_map(|m| rest[1..].find(m)).min().map_or(rest.len(), |e| e + 1);
            rest[..end].to_string()
        };
        let slots = include_str!("gpumodel/slots.rs");
        for name in ["swap_slot", "adopt_prefix", "import_state", "import_rewind"] {
            assert!(body(slots, name).contains("self.state_replaced();"), "slots.rs: {name} must call state_replaced()");
        }
        let gm = include_str!("gpumodel.rs");
        for name in ["restore", "restore_rewind", "restore_state", "reset"] {
            assert!(body(gm, name).contains("self.state_replaced();"), "gpumodel.rs: {name} must call state_replaced()");
        }
        assert!(body(gm, "state_replaced").contains("self.state_gen += 1;") && body(gm, "state_replaced").contains("self.spec_pass = None;"));
    }
}
