//! Where a new request starts when several conversations take turns: which conversation slot
//! it runs in and which saved state it resumes from. Pure, so it is testable without a GPU (`turns.rs` does the work).
//!
//! Each slot holds one conversation lineage: the tokens behind its state (`cached`) and rewind points along them,
//! sorted by position. A rewind point is either a prompt checkpoint (taken where a prompt ended, with the next-token
//! logits) or a prefix anchor (taken between prompt chunks, no logits). The rules:
//!
//! * Live: the slot's own state continues when the prompt carries all of `cached` and the state is complete (it ended a
//!   prompt or a decoded token, so its logits are known).
//! * A prompt checkpoint at or before the common prefix serves any remaining tail, including none (its logits).
//! * A prefix anchor needs at least `cone` tokens of tail: prompt chunks before the last skip the decoder layers, whose
//!   window rings are stale at an anchor until a final chunk of `cone` tokens recomputes them.
//! * Another slot's rewind points serve too (copied into the new slot); its live state does not.
//! * An idle slot is rewound in place only for its own conversation (its live state or a prompt checkpoint). A match
//!   on a prefix anchor only (a shared system / tools prefix) is a new conversation: it starts from a copy in an empty
//!   free slot, else the one whose loss costs least (cached tokens, discounted by idle time), so the idle conversation
//!   keeps its state for when it comes back. A prompt that carries a slot's whole lineage resumes in that slot.
//! * The best start wins; on a tie, the slot's own conversation.

use super::prefix::longest_common_prefix;

/// Prompt checkpoints kept per slot (the newest), both at capture and on unpark.
pub const CHECKPOINTS_PER_SLOT: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PointView {
    pub pos: usize,
    /// a prompt checkpoint (carries logits); false = a prefix anchor
    pub logits: bool,
}

#[derive(Debug, Clone)]
pub struct SlotView<'a> {
    pub busy: bool,
    pub cached: &'a [u32],
    /// the state behind `cached` is complete and its next-token logits are known
    pub live: bool,
    pub points: Vec<PointView>,
    pub last_used: u64,
    /// seconds since the slot was last used (wall clock)
    pub idle_s: f64,
    /// the slot has GPU memory now (a slot without it takes an expert chunk first)
    pub ready: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// continue the slot's own state
    Live,
    /// restore the slot's own rewind point `points[i]`
    Own(usize),
    /// copy rewind point `point` of slot `slot`
    Donor { slot: usize, point: usize },
    Cold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub slot: usize,
    pub source: Source,
    /// prompt tokens served from saved state; the rest is prefilled
    pub start: usize,
}

/// Can rewind point `p` serve a prompt of `prompt_len` tokens sharing `lcp` tokens with its lineage?
pub fn point_usable(p: PointView, lcp: usize, prompt_len: usize, cone: usize) -> bool {
    if p.pos > lcp {
        return false;
    }
    if p.logits {
        return true;
    }
    p.pos < prompt_len && prompt_len - p.pos >= cone
}

/// What a conversation on disk serves of prompt `key`: (index of the rewind point to use, None = its whole state; tokens).
/// The whole state serves a prompt that carries all of its tokens; one written to disk in the middle of its prompt has no
/// `logits` and serves like a prefix anchor. Otherwise only a checkpoint does (`points`: their positions), the slot rule
/// for an idle conversation's own points; a shared prefix alone leaves it on disk.
pub fn parked_cover(key: &[u32], cone: usize, cached: &[u32], logits: bool, points: impl Iterator<Item = usize>) -> Option<(Option<usize>, usize)> {
    let lcp = longest_common_prefix(key, cached);
    if point_usable(PointView { pos: cached.len(), logits }, lcp, key.len(), cone) {
        return Some((None, lcp));
    }
    points.enumerate().filter(|&(_, pos)| point_usable(PointView { pos, logits: true }, lcp, key.len(), cone)).max_by_key(|&(_, pos)| pos).map(|(k, pos)| (Some(k), pos))
}

/// Does a newer copy of a conversation on disk take the place of an older one (tokens, with next-token logits or not)?
/// When it carries all of it. One written in the middle of its prompt takes no complete one's place: the prompt may come
/// back with another end, which only the older copy serves.
pub fn replaces(new: &[u32], logits: bool, old: &[u32], old_logits: bool) -> bool {
    new.starts_with(old) && (logits || !old_logits)
}

/// The furthest usable rewind point of a slot: (index, position).
fn best_point(s: &SlotView, lcp: usize, prompt_len: usize, cone: usize) -> Option<(usize, usize)> {
    s.points.iter().enumerate().filter(|(_, p)| point_usable(**p, lcp, prompt_len, cone)).map(|(i, p)| (i, p.pos)).max_by_key(|&(i, pos)| (pos, i))
}

/// The plan for prompt `key`, or None when every slot is busy.
pub fn plan(key: &[u32], cone: usize, slots: &[SlotView]) -> Option<Plan> {
    let n = key.len();
    let mut own: Option<Plan> = None;
    let mut donor: Option<Plan> = None;
    for (j, s) in slots.iter().enumerate() {
        let lcp = longest_common_prefix(key, s.cached);
        let point = best_point(s, lcp, n, cone);
        let mut best: Option<(Source, usize)> = None;
        if !s.busy && !s.cached.is_empty() && s.live && lcp == s.cached.len() {
            best = Some((Source::Live, s.cached.len()));
        }
        if let Some((i, pos)) = point {
            let is_cp = s.points[i].logits;
            // the prompt carries the slot's whole lineage (e.g. a retry after a read cancelled part-way)
            let whole = lcp == s.cached.len();
            if !s.busy && (is_cp || whole) {
                // the slot's own conversation: a retry or an edited tail rewinds to one of its own points
                if best.is_none_or(|(_, b)| pos > b) {
                    best = Some((Source::Own(i), pos));
                }
            } else if best.is_none_or(|(_, b)| pos > b) {
                // a running conversation's point, or only a shared prefix (anchor) of an idle one: a new conversation
                // starts from a copy, and the idle one keeps its state. On a tie, an idle slot's point (no copy needed
                // if that slot becomes the target).
                if donor.is_none_or(|d| pos > d.start || (pos == d.start && !s.busy && slots[d.slot].busy)) {
                    donor = Some(Plan { slot: j, source: Source::Donor { slot: j, point: i }, start: pos });
                }
            }
        }
        if let Some((src, start)) = best {
            // ties between two idle slots of the same conversation: the more recently used
            if own.is_none_or(|o| start > o.start || (start == o.start && s.last_used > slots[o.slot].last_used)) {
                own = Some(Plan { slot: j, source: src, start });
            }
        }
    }
    // a new conversation goes to an empty free slot that has memory, else one without memory (it takes an expert chunk),
    // else the one whose loss costs least: the tokens it would have to read again, discounted by how long it has been
    // idle (half after 30 minutes); oldest on a tie
    let target = || {
        slots
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.busy)
            .min_by(|(_, a), (_, b)| {
                let cost = |s: &SlotView| s.cached.len() as f64 / (1.0 + s.idle_s.max(0.0) / 1800.0);
                let class = |s: &SlotView| if s.cached.is_empty() && s.ready { 0 } else if !s.ready { 1 } else { 2 };
                (class(a), cost(a), a.last_used).partial_cmp(&(class(b), cost(b), b.last_used)).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(j, _)| j)
    };
    match (own, donor) {
        (Some(o), d) if o.start > 0 && d.is_none_or(|d| o.start >= d.start) => Some(o),
        (_, Some(d)) if d.start > 0 => {
            let t = target()?;
            let Source::Donor { slot, point } = d.source else { unreachable!() };
            let source = if slot == t { Source::Own(point) } else { d.source };
            Some(Plan { slot: t, source, start: d.start })
        }
        _ => target().map(|t| Plan { slot: t, source: Source::Cold, start: 0 }),
    }
}

/// Where a new prompt should take a reader's state: the furthest anchor the reader is still to take that
/// the new prompt can use, at least one interval past the new prompt's own `start`, or None.
/// `lcp`: tokens the two prompts share; `n`, `reader_len`: the prompts' lengths; the reader stands at `at` and takes its
/// next anchors at `next_anchor`, `next_anchor + iv`, ... (`room` more at most), only between chunks (never inside its
/// final `cone` tokens); an anchor serves the new prompt only with `cone` tokens of it left to read.
#[allow(clippy::too_many_arguments)]
pub fn follow_target(lcp: usize, n: usize, reader_len: usize, cone: usize, at: usize, next_anchor: usize, room: usize, iv: usize, start: usize) -> Option<usize> {
    if iv == 0 || room == 0 || next_anchor <= at {
        return None;
    }
    let reach = lcp.min(n.saturating_sub(cone)).min(reader_len.saturating_sub(cone));
    if reach < next_anchor {
        return None;
    }
    let k = ((reach - next_anchor) / iv).min(room - 1);
    let p = next_anchor + k * iv;
    (p >= start + iv).then_some(p)
}

/// End of the next prompt chunk from `at` (prompt of `total` tokens, chunks of at most `chunk`). Chunks before the
/// last skip the decoder layers, so the last one must hold the decoder cone, or the whole rest of the prompt when
/// less than that is left. A chunk that would leave less than a cone behind stops at `total - cone` instead, and the
/// final chunk is then exactly the cone (at most the load-time chunk, which the runner checks is >= the cone).
/// (Shrinking with `.max(at + 1)` instead made one-token chunks once `at` passed `total - cone`.)
pub fn chunk_end(at: usize, total: usize, chunk: usize, cone: usize) -> usize {
    let e = (at + chunk.max(1)).min(total);
    if e < total && total - e < cone {
        if total.saturating_sub(cone) > at { total - cone } else { total }
    } else {
        e
    }
}

/// `cached` are the key tokens behind the state of a conversation that started with `prompt` (`key`: the same with
/// image spans hashed) and may have written beyond it; `pending` was sent to the client but is not in the state. Make
/// them all part of the prompt, so that reading it ends where the next token is sampled.
pub fn reread_prompt(prompt: &mut Vec<u32>, key: &mut Vec<u32>, cached: &[u32], pending: Option<u32>) {
    let n = key.len();
    if cached.len() > n {
        // written tokens are no images: key and prompt agree on them
        prompt.extend_from_slice(&cached[n..]);
        key.extend_from_slice(&cached[n..]);
    }
    if let Some(t) = pending {
        prompt.push(t);
        key.push(t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v<'a>(busy: bool, cached: &'a [u32], live: bool, points: &[(usize, bool)], last_used: u64) -> SlotView<'a> {
        SlotView { busy, cached, live, points: points.iter().map(|&(pos, logits)| PointView { pos, logits }).collect(), last_used, idle_s: 0.0, ready: true }
    }

    const CONE: usize = 4;

    #[test]
    fn empty_slots_go_cold_in_the_first_free_slot() {
        let s = [v(false, &[], false, &[], 0), v(false, &[], false, &[], 0)];
        assert_eq!(plan(&[1, 2, 3], CONE, &s), Some(Plan { slot: 0, source: Source::Cold, start: 0 }));
    }

    #[test]
    fn every_slot_busy_means_no_plan() {
        let s = [v(true, &[1], true, &[], 0)];
        assert_eq!(plan(&[1, 2], CONE, &s), None);
    }

    #[test]
    fn a_continuation_resumes_its_own_live_state() {
        let a = [1, 2, 3, 4, 5];
        let b = [9, 9, 9];
        let s = [v(false, &b, true, &[(3, true)], 5), v(false, &a, true, &[(3, true)], 1)];
        assert_eq!(plan(&[1, 2, 3, 4, 5, 6, 7], CONE, &s), Some(Plan { slot: 1, source: Source::Live, start: 5 }));
    }

    #[test]
    fn an_incomplete_live_state_is_not_resumed() {
        // cancelled between prompt chunks: decoder rings stale, no logits
        let a = [1, 2, 3, 4, 5];
        let s = [v(false, &a, false, &[(2, true)], 1)];
        assert_eq!(plan(&[1, 2, 3, 4, 5, 6], CONE, &s), Some(Plan { slot: 0, source: Source::Own(0), start: 2 }));
    }

    #[test]
    fn a_conversation_on_disk_serves_by_its_whole_state_or_a_checkpoint() {
        let a: Vec<u32> = (0..20).collect();
        let cover = |n: usize, logits, points: &[usize]| parked_cover(&(0..n as u32).collect::<Vec<_>>(), CONE, &a, logits, points.iter().copied());
        // complete: any prompt that carries all of it, also with no tail
        assert_eq!(cover(20, true, &[8]), Some((None, 20)));
        assert_eq!(cover(21, true, &[8]), Some((None, 20)));
        // sent to disk while its prompt was read: the same prompt again reads on from there, a tail below the cone does not
        assert_eq!(cover(100, false, &[8]), Some((None, 20)));
        assert_eq!(cover(24, false, &[8]), Some((None, 20)));
        assert_eq!(cover(23, false, &[4, 8]), Some((Some(1), 8)));
        assert_eq!(cover(20, false, &[]), None);
        // a prompt that does not carry all of it: the furthest checkpoint inside
        assert_eq!(cover(12, true, &[4, 12, 16]), Some((Some(1), 12)));
        assert_eq!(cover(12, true, &[]), None);
        // another end: back to a checkpoint inside the shared start, whether or not it was complete
        let other = |at: usize, logits| { let mut p: Vec<u32> = (0..100).collect(); p[at] = 999; parked_cover(&p, CONE, &a, logits, [8, 14].into_iter()) };
        for logits in [true, false] {
            assert_eq!([other(19, logits), other(13, logits), other(7, logits)], [Some((Some(1), 14)), Some((Some(0), 8)), None]);
        }
    }

    #[test]
    fn a_newer_copy_replaces_what_it_covers() {
        let (a, b, c) = ([1, 2, 3], [1, 2, 3, 4], [1, 2, 9, 9]);
        // (newer, complete) over (older, complete)
        assert!(replaces(&b, true, &a, true) && replaces(&b, true, &a, false) && replaces(&b, false, &a, false) && replaces(&a, true, &a, true));
        // a prompt only partly read may come back with another end: the finished turn before it stays
        assert!(!replaces(&b, false, &a, true));
        assert!(!replaces(&a, true, &b, true) && !replaces(&c, true, &a, true));
    }

    #[test]
    fn an_exact_retry_restores_its_checkpoint_with_no_tail() {
        let a = [1, 2, 3, 4, 5, 6];
        let s = [v(false, &a, true, &[(4, true)], 1)];
        assert_eq!(plan(&[1, 2, 3, 4], CONE, &s), Some(Plan { slot: 0, source: Source::Own(0), start: 4 }));
    }

    #[test]
    fn an_anchor_needs_a_cone_of_tail() {
        let a: Vec<u32> = (0..20).collect();
        let s = [v(false, &a, true, &[(8, false)], 1)];
        // tail 10 - 8 = 2 < cone: cold
        let short: Vec<u32> = (0..10).chain([99]).take(10).collect();
        assert_eq!(plan(&short, CONE, &s).unwrap().source, Source::Cold);
        // diverges at 9, tail 12 - 8 = 4 >= cone
        let mut long: Vec<u32> = (0..9).collect();
        long.extend([50, 51, 52]);
        assert_eq!(plan(&long, CONE, &s), Some(Plan { slot: 0, source: Source::Own(0), start: 8 }));
    }

    #[test]
    fn a_new_conversation_copies_a_running_ones_shared_prefix_into_a_free_slot() {
        let a: Vec<u32> = (0..30).collect();
        let mut p: Vec<u32> = (0..12).collect();
        p.extend(100..110);
        let s = [v(true, &a, true, &[(8, false), (30, true)], 9), v(false, &[7, 7], true, &[(2, true)], 3), v(false, &[], false, &[], 0)];
        // the empty slot is taken before the used one
        assert_eq!(plan(&p, CONE, &s), Some(Plan { slot: 2, source: Source::Donor { slot: 0, point: 0 }, start: 8 }));
    }

    #[test]
    fn a_running_conversations_live_state_is_never_a_source() {
        let a = [1, 2, 3];
        let s = [v(true, &a, true, &[], 9), v(false, &[], false, &[], 0)];
        assert_eq!(plan(&[1, 2, 3, 4], CONE, &s), Some(Plan { slot: 1, source: Source::Cold, start: 0 }));
    }

    #[test]
    fn own_lineage_wins_a_tie_with_a_donor() {
        let a: Vec<u32> = (0..20).collect();
        let s = [v(true, &a, true, &[(8, false)], 9), v(false, &a, true, &[(8, false)], 1)];
        let mut p: Vec<u32> = (0..10).collect();
        p.extend(200..210);
        assert_eq!(plan(&p, CONE, &s), Some(Plan { slot: 1, source: Source::Own(0), start: 8 }));
    }

    #[test]
    fn new_lineages_take_the_least_recently_used_free_slot() {
        let s = [v(false, &[5], true, &[], 7), v(false, &[6], true, &[], 2), v(true, &[7], true, &[], 1)];
        assert_eq!(plan(&[1], CONE, &s), Some(Plan { slot: 1, source: Source::Cold, start: 0 }));
    }

    #[test]
    fn a_shared_prefix_does_not_wipe_an_idle_conversation() {
        // slot 0 idle with a long conversation; a new one shares only its first anchor
        let a: Vec<u32> = (0..30).collect();
        let mut p: Vec<u32> = (0..12).collect();
        p.extend(100..110);
        let s = [v(false, &a, true, &[(8, false), (30, true)], 9), v(false, &[], false, &[], 0)];
        assert_eq!(plan(&p, CONE, &s), Some(Plan { slot: 1, source: Source::Donor { slot: 0, point: 0 }, start: 8 }));
    }

    #[test]
    fn chunks_never_shrink_to_single_tokens_and_the_last_holds_the_cone() {
        for &(chunk, cone) in &[(1024usize, 2432usize), (4096, 2432), (1, 5), (7, 3), (2432, 2432)] {
            for start in [0usize, 1, 100, 5000, 123_500] {
                for total in [start + 1, start + 10, start + 2431, start + 2433, start + 3000, start + 125_000] {
                    let (mut at, mut chunks) = (start, vec![]);
                    while at < total {
                        let e = chunk_end(at, total, chunk, cone);
                        assert!(e > at && e <= total);
                        chunks.push(e - at);
                        at = e;
                    }
                    let last = *chunks.last().unwrap();
                    assert!(last >= cone.min(total - start), "chunk {chunk} cone {cone} start {start} total {total}: last {last}");
                    assert!(last <= chunk.max(cone), "last chunk {last} longer than both chunk and cone");
                    // before the last chunk: full chunks, and at most one shorter one (the stop at total - cone)
                    let short = chunks[..chunks.len() - 1].iter().filter(|&&c| c != chunk).count();
                    assert!(short <= 1, "chunk {chunk} cone {cone} start {start} total {total}: {short} short chunks");
                    assert!(chunks.len() <= (total - start).div_ceil(chunk.max(1)) + 1, "too many chunks {}", chunks.len());
                }
            }
        }
    }

    #[test]
    fn a_small_request_takes_the_cheapest_slot_not_a_long_conversation() {
        let long: Vec<u32> = (1000..1200).collect();
        let s = [v(false, &long, true, &[], 1), v(false, &long, true, &[], 2), v(false, &[5, 5, 5], true, &[], 8), v(false, &[6, 6, 6], true, &[], 9)];
        assert_eq!(plan(&[1], CONE, &s).unwrap().slot, 2);
    }

    #[test]
    fn a_long_idle_conversation_becomes_cheap() {
        let long: Vec<u32> = (1000..1200).collect();
        let mut s = vec![v(false, &long, true, &[], 1), v(false, &[6, 6, 6], true, &[], 9)];
        s[0].idle_s = 1800.0 * 100.0; // 200 tokens / 101 < 3
        assert_eq!(plan(&[1], CONE, &s).unwrap().slot, 0);
    }

    #[test]
    fn a_retry_after_a_cancelled_read_resumes_in_its_own_slot() {
        // read cancelled at 12 (anchor at 8, no logits); the same prompt comes back with more tokens
        let a: Vec<u32> = (0..12).collect();
        let s = [v(false, &a, false, &[(8, false)], 5), v(false, &[], false, &[], 0)];
        let p: Vec<u32> = (0..20).collect();
        assert_eq!(plan(&p, CONE, &s), Some(Plan { slot: 0, source: Source::Own(0), start: 8 }));
    }

    #[test]
    fn a_slot_with_memory_comes_before_one_without_and_one_without_before_a_cached_one() {
        let long: Vec<u32> = (1000..1200).collect();
        let mut s = vec![v(false, &long, true, &[], 1), v(false, &[], false, &[], 0), v(false, &[], false, &[], 0)];
        s[1].ready = false;
        assert_eq!(plan(&[1], CONE, &s).unwrap().slot, 2);
        s[2].ready = false;
        assert_eq!(plan(&[1], CONE, &s).unwrap().slot, 1);
    }

    #[test]
    fn follow_target_takes_the_furthest_reachable_anchor() {
        // guidance of 24,040 shared tokens, cone 2432, anchors every 4096 from 4096, reader at 0
        assert_eq!(follow_target(24_040, 24_058, 24_063, 2432, 0, 4096, 6, 4096, 0), Some(20_480));
        // reader already past 12288 with room for 3 more: 16384 and 20480 are ahead of it
        assert_eq!(follow_target(24_040, 24_058, 24_063, 2432, 13_312, 16_384, 3, 4096, 12_288), Some(20_480));
        // room for one more anchor only: the next one
        assert_eq!(follow_target(24_040, 24_058, 24_063, 2432, 13_312, 16_384, 1, 4096, 12_288), Some(16_384));
        // anchors drift off multiples of the interval (a reader continuing at 23871): counted from its next anchor
        assert_eq!(follow_target(40_000, 50_000, 50_000, 2432, 23_871, 24_895, 6, 4096, 0), Some(37_183));
    }

    #[test]
    fn follow_target_none_when_not_worth_it() {
        // less than one interval past the new prompt's own start
        assert_eq!(follow_target(24_040, 24_058, 24_063, 2432, 0, 4096, 6, 4096, 18_000), None);
        // the shared part ends before the reader's next anchor
        assert_eq!(follow_target(3_000, 24_058, 24_063, 2432, 0, 4096, 6, 4096, 0), None);
        // no room for anchors, or anchors off
        assert_eq!(follow_target(24_040, 24_058, 24_063, 2432, 0, 4096, 0, 4096, 0), None);
        assert_eq!(follow_target(24_040, 24_058, 24_063, 2432, 0, 4096, 6, 0, 0), None);
        // the reader's own prompt ends too soon for an anchor with a cone after it
        assert_eq!(follow_target(5_000, 24_058, 5_000, 2432, 0, 4096, 6, 4096, 0), None);
    }

    #[test]
    fn a_conversation_read_again_ends_where_its_next_token_is_sampled() {
        // prompt of 4 (an image placeholder 7 whose key is a hash), two tokens written, a third sent but not stepped
        let (mut prompt, mut key) = (vec![1, 7, 2, 3], vec![1, 900, 2, 3]);
        reread_prompt(&mut prompt, &mut key, &[1, 900, 2, 3, 40, 41], Some(42));
        assert_eq!(prompt, [1, 7, 2, 3, 40, 41, 42]);
        assert_eq!(key, [1, 900, 2, 3, 40, 41, 42]);
        // it is parked and read again a second time: only what came since is added
        reread_prompt(&mut prompt, &mut key, &[1, 900, 2, 3, 40, 41, 42, 43], Some(44));
        assert_eq!(prompt, [1, 7, 2, 3, 40, 41, 42, 43, 44]);
        assert_eq!(key.len(), prompt.len());
    }

    #[test]
    fn a_conversation_still_reading_its_prompt_keeps_it_unchanged() {
        let (mut prompt, mut key) = (vec![1, 2, 3, 4], vec![1, 2, 3, 4]);
        reread_prompt(&mut prompt, &mut key, &[1, 2], None);
        assert_eq!((prompt.len(), key.len()), (4, 4));
        // read to its end, nothing sampled yet: the same prompt gives the same logits again
        reread_prompt(&mut prompt, &mut key, &[1, 2, 3, 4], None);
        assert_eq!(prompt, [1, 2, 3, 4]);
    }
}
