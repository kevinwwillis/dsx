//! What leaves the chat pool when: the decision alone, no files.

use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum What {
    Chat,
    /// a prompt start
    Start,
    /// a state without a finished index, or a file whose writing stopped
    Unfinished,
}

/// One thing in the pool as the purge sees it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Item {
    pub what: What,
    /// fingerprint of the model and build that wrote it
    pub build: u64,
    /// this server can read it
    pub own: bool,
    pub bytes: u64,
    /// last use, seconds since 1970
    pub used: u64,
    pub continued: u64,
    /// in use now (a running conversation waits in it, or it is being loaded): never removed
    pub held: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Why {
    Leftover,
    OtherBuild,
    Old,
    StartsLimit,
    Room,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Limits {
    /// everything in the pool together, bytes
    pub budget: u64,
    /// prompt starts of all builds together, bytes
    pub starts: u64,
    /// the newest files of other builds that make no room within `other_build_after`, all other builds together, bytes
    pub other_builds: u64,
    /// free space a write leaves on the disk, bytes
    pub min_free: u64,
    /// ages in seconds
    pub unfinished_after: u64,
    pub other_build_after: u64,
    pub old_after: u64,
    /// a chat never continued after its save counts this many times older
    pub never_continued: u64,
}

impl Limits {
    pub fn new(budget: u64, starts: u64) -> Self {
        Self { budget, starts, other_builds: 8 << 30, min_free: 4 << 30, unfinished_after: 3600, other_build_after: 3 * 86400, old_after: 14 * 86400, never_continued: 3 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Space {
    /// seconds since 1970
    pub now: u64,
    /// free bytes on the disk
    pub free: u64,
    /// bytes about to be written (0 = none)
    pub incoming: u64,
    /// they are a prompt start
    pub start: bool,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Purge {
    /// items to remove, in this order
    pub remove: Vec<(usize, Why)>,
    /// the write fits afterwards
    pub fits: bool,
}

/// Which items go, in the order of the design (part A): unfinished leftovers; chats of other builds; what was not used
/// for long; then, only for room, the least useful.
///
/// Another build's files count from the last use of ANY file of that build: they stay for `other_build_after` after the
/// build was last at work. Of those, the newest (`other_builds` bytes) stay also when room is short, so one start with a
/// wrong build cannot cost the good chats; the rest is the first to go for room, as this build cannot use it. Room is
/// made only if it can be made: a disk something else has filled does not cost the chats for nothing.
pub fn purge_plan(items: &[Item], sp: &Space, lim: &Limits) -> Purge {
    let age = |i: &Item| sp.now.saturating_sub(i.used);
    let mut last_at_work: HashMap<u64, u64> = HashMap::new();
    for i in items.iter().filter(|i| !i.own && i.what != What::Unfinished) {
        let t = last_at_work.entry(i.build).or_default();
        *t = (*t).max(i.used);
    }
    let kept_for_its_build = |i: &Item| !i.own && last_at_work.get(&i.build).is_some_and(|&t| sp.now.saturating_sub(t) < lim.other_build_after);
    let mut remove: Vec<(usize, Why)> = vec![];
    let mut left: Vec<usize> = (0..items.len()).collect();
    let mut rule = |left: &mut Vec<usize>, why: Why, goes: &dyn Fn(&Item) -> bool| {
        left.retain(|&k| {
            let go = !items[k].held && goes(&items[k]);
            if go {
                remove.push((k, why));
            }
            !go
        });
    };
    rule(&mut left, Why::Leftover, &|i| i.what == What::Unfinished && age(i) >= lim.unfinished_after);
    rule(&mut left, Why::OtherBuild, &|i| i.what == What::Chat && !i.own && !kept_for_its_build(i));
    rule(&mut left, Why::Old, &|i| i.what != What::Unfinished && age(i) >= lim.old_after);

    let sum = |left: &[usize], f: &dyn Fn(&Item) -> bool| left.iter().map(|&k| &items[k]).filter(|i| f(i)).map(|i| i.bytes).sum::<u64>();
    // the first in `order` first
    let mut take = |left: &mut Vec<usize>, why: Why, mut need: u64, may: &dyn Fn(usize) -> bool, order: &dyn Fn(usize) -> std::cmp::Reverse<(bool, u64)>| {
        let mut c: Vec<usize> = left.iter().copied().filter(|&k| !items[k].held && may(k)).collect();
        c.sort_by_key(|&k| order(k));
        for k in c {
            if need == 0 {
                break;
            }
            need = need.saturating_sub(items[k].bytes);
            remove.push((k, why));
            left.retain(|&x| x != k);
        }
    };
    let starts_in = if sp.start { sp.incoming } else { 0 };
    let over = (sum(&left, &|i| i.what == What::Start) + starts_in).saturating_sub(lim.starts);
    take(&mut left, Why::StartsLimit, over, &|k| items[k].what == What::Start, &|k| std::cmp::Reverse((false, age(&items[k]))));
    let starts_fit = sum(&left, &|i| i.what == What::Start) + starts_in <= lim.starts;

    // the newest files of other builds within their days, up to the limit: they make no room
    let mut theirs: Vec<usize> = left.iter().copied().filter(|&k| items[k].what != What::Unfinished && kept_for_its_build(&items[k])).collect();
    theirs.sort_by_key(|&k| age(&items[k]));
    let mut bytes = 0;
    let spared: Vec<usize> = theirs
        .into_iter()
        .take_while(|&k| {
            bytes += items[k].bytes;
            bytes <= lim.other_builds
        })
        .collect();
    let for_room = |k: usize| items[k].what != What::Unfinished && !spared.contains(&k);
    let freed: u64 = items.iter().map(|i| i.bytes).sum::<u64>() - sum(&left, &|_| true);
    let can: u64 = left.iter().filter(|&&k| !items[k].held && for_room(k)).map(|&k| items[k].bytes).sum();
    let over_budget = |incoming: u64| (sum(&left, &|_| true) + incoming).saturating_sub(lim.budget);
    // (free space counts only for a write: a disk that something else fills does not cost the chats by itself)
    let short = if sp.incoming > 0 { (sp.incoming + lim.min_free).saturating_sub(sp.free + freed) } else { 0 };
    let mut need = over_budget(sp.incoming).max(short);
    let fits = starts_fit && need <= can;
    if !fits {
        // no room for the write, or the free space cannot be had: what is there still has to be inside the budget
        need = Some(over_budget(0)).filter(|&n| n <= can).unwrap_or(0);
    }
    // what this build cannot use, longest unused first; then its own, the least useful first
    let weighed = |i: &Item| (age(i) + 1) * if i.own && i.what == What::Chat && i.continued == 0 { lim.never_continued } else { 1 };
    take(&mut left, Why::Room, need, &for_room, &|k| std::cmp::Reverse((!items[k].own, weighed(&items[k]))));
    Purge { remove, fits }
}

#[cfg(test)]
#[path = "purge_tests.rs"]
mod tests;
