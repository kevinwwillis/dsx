use super::*;

const HOUR: u64 = 3600;
const DAY: u64 = 86400;

fn it(what: What, own: bool, bytes: u64, age: u64, continued: u64) -> Item {
    Item { what, build: own as u64, own, bytes, used: NOW - age, continued, held: false }
}
const NOW: u64 = 1_800_000_000;
const LIM: Limits = Limits { budget: 100, starts: 20, other_builds: 80, min_free: 10, unfinished_after: HOUR, other_build_after: 3 * DAY, old_after: 14 * DAY, never_continued: 3 };
fn sp(free: u64, incoming: u64) -> Space {
    Space { now: NOW, free, incoming, start: false }
}

#[test]
fn rules_go_in_order() {
    use What::*;
    use Why::*;
    let items = [
        it(Chat, true, 30, 2 * DAY, 1),      // 0 goes for room, after 5
        it(Start, true, 5, 15 * DAY, 0),     // 1 old
        it(Chat, false, 10, 4 * DAY, 0),     // 2 another build
        it(Unfinished, true, 1, 2 * HOUR, 0), // 3 leftover
        it(Chat, true, 10, 15 * DAY, 9),     // 4 old
        it(Chat, true, 30, DAY, 0),          // 5 first for room: never continued
        it(Unfinished, true, 1, HOUR - 1, 0), // 6 perhaps still being written
        it(Start, true, 15, 5 * HOUR, 0),    // 7 over the limit of the starts
        it(Start, true, 15, HOUR, 0),        // 8
        it(Chat, true, 30, 2 * HOUR, 1),     // 9 the next one, 8 stays
    ];
    let p = purge_plan(&items, &sp(1000, 60), &LIM);
    assert_eq!(p, Purge { remove: vec![(3, Leftover), (2, OtherBuild), (1, Old), (4, Old), (7, StartsLimit), (5, Room), (0, Room), (9, Room)], fits: true });
    // nothing written: inside the budget nothing goes for room
    let p = purge_plan(&items, &sp(1000, 0), &LIM);
    assert_eq!(p.remove.iter().filter(|r| r.1 == Room).count(), 1, "106 in the pool, 30 go");
    // everything in order: nothing goes
    let p = purge_plan(&items[8..], &sp(1000, 50), &LIM);
    assert_eq!(p, Purge { remove: vec![], fits: true });
}

#[test]
fn subagent_chats_that_never_came_back_go_before_the_main_chats() {
    // a busy evening: 40 subagent chats of the last 3 hours; two main chats, last used 2 and 8 hours ago
    let mut items = vec![it(What::Chat, true, 20, 2 * HOUR, 5), it(What::Chat, true, 20, 8 * HOUR, 5)];
    items.extend((0..40).map(|k| it(What::Chat, true, 1, 10 + k * 270, 0)));
    let removed = |incoming| purge_plan(&items, &sp(1000, incoming), &LIM).remove.iter().map(|r| r.0).collect::<Vec<_>>();
    // 80 in the pool, budget 100. Three times older: one of 2 h 55 min counts as 8 h 46 min
    assert!(removed(20).is_empty());
    assert_eq!(removed(21), [41]);
    assert_eq!(removed(23), [41, 40, 39]);
    // as many as count for more than 8 hours go first, then the main chat of 8 hours ago, then subagents again
    let r = removed(40);
    assert_eq!(&r[..5], [41, 40, 39, 38, 1]);
    assert!(!r.contains(&0), "the main chat in use stays: {r:?}");
    // a prompt start of the same age does not count as older
    let p = purge_plan(&[it(What::Start, true, 15, 2 * DAY, 0), it(What::Chat, true, 80, DAY, 0)], &sp(1000, 10), &LIM);
    assert_eq!(p.remove, [(1, Why::Room)]);
}

#[test]
fn short_free_space_makes_room_inside_the_budget() {
    let items = [it(What::Chat, true, 10, 5 * HOUR, 1), it(What::Chat, true, 10, 4 * HOUR, 1)];
    // 10 new + 10 that stay free
    assert_eq!(purge_plan(&items, &sp(20, 10), &LIM), Purge { remove: vec![], fits: true });
    assert_eq!(purge_plan(&items, &sp(19, 10), &LIM), Purge { remove: vec![(0, Why::Room)], fits: true });
    assert_eq!(purge_plan(&items, &sp(0, 10), &LIM), Purge { remove: vec![(0, Why::Room), (1, Why::Room)], fits: true });
    // it cannot be had: nothing goes for nothing
    let mut more = items.to_vec();
    more[0].bytes = 5;
    assert_eq!(purge_plan(&more, &sp(0, 10), &LIM), Purge { remove: vec![], fits: false });
    // nor for a conversation larger than the budget, but a pool over its budget shrinks all the same
    assert_eq!(purge_plan(&items, &sp(1000, 101), &LIM), Purge { remove: vec![], fits: false });
    let small = Limits { budget: 15, ..LIM };
    assert_eq!(purge_plan(&items, &sp(1000, 16), &small), Purge { remove: vec![(0, Why::Room)], fits: false });
}

#[test]
fn other_builds_and_held_items_are_not_room() {
    let mut items = [it(What::Chat, false, 60, 10 * DAY, 0), it(What::Chat, false, 10, 2 * DAY, 0), it(What::Chat, true, 30, HOUR, 1), it(What::Start, false, 5, 2 * DAY, 0)];
    // the other build ran two days ago: its chats stay, also the one of ten days ago
    let p = purge_plan(&items, &sp(1000, 25), &LIM);
    assert_eq!(p, Purge { remove: vec![(2, Why::Room)], fits: true });
    assert!(!purge_plan(&items, &sp(1000, 50), &LIM).fits);
    // 14 days are 14 days for everyone; after three days without its build all its chats go
    items[0].used = NOW - 14 * DAY;
    assert_eq!(purge_plan(&items, &sp(1000, 0), &LIM).remove, [(0, Why::Old)]);
    for i in [0, 1, 3] {
        items[i].used = NOW - 3 * DAY;
    }
    assert_eq!(purge_plan(&items, &sp(1000, 0), &LIM).remove, [(0, Why::OtherBuild), (1, Why::OtherBuild)]);
    // a held item survives every rule, and its bytes count
    let mut held = [it(What::Unfinished, true, 95, 30 * DAY, 0), it(What::Chat, true, 5, HOUR, 0)];
    held[0].held = true;
    assert_eq!(purge_plan(&held, &sp(1000, 5), &LIM), Purge { remove: vec![(1, Why::Room)], fits: true });
    assert_eq!(purge_plan(&held, &sp(1000, 6), &LIM), Purge { remove: vec![], fits: false });
    // clocks that went back: a time in the future is now
    assert_eq!(purge_plan(&[Item { used: NOW + DAY, ..it(What::Chat, true, 5, 0, 0) }], &sp(1000, 0), &LIM).remove, []);
}

#[test]
fn other_builds_keep_their_newest_files_up_to_a_limit() {
    let lim = Limits { other_builds: 30, ..LIM };
    let theirs = |age| it(What::Chat, false, 12, age, 0);
    // 60 of another build that ran an hour ago, and two chats of this one, older than all of them
    let items = [theirs(HOUR), theirs(5 * HOUR), theirs(2 * HOUR), theirs(4 * HOUR), theirs(3 * HOUR), it(What::Chat, true, 20, 2 * DAY, 0), it(What::Chat, true, 20, DAY, 1)];
    let room = |incoming| purge_plan(&items, &sp(1000, incoming), &lim);
    // no need, nothing goes: the limit is no reason of its own
    assert_eq!(room(0), Purge { remove: vec![], fits: true });
    // this build cannot use them, so they go first, the one unused longest first
    assert_eq!(room(1), Purge { remove: vec![(1, Why::Room)], fits: true });
    assert_eq!(room(25).remove, [(1, Why::Room), (3, Why::Room), (4, Why::Room)]);
    // two of 12 are inside the 30 (a third is not): from here on this build's own go
    assert_eq!(room(37).remove, [(1, Why::Room), (3, Why::Room), (4, Why::Room), (5, Why::Room)]);
    assert_eq!(room(76), Purge { remove: vec![(1, Why::Room), (3, Why::Room), (4, Why::Room), (5, Why::Room), (6, Why::Room)], fits: true });
    assert_eq!(room(77), Purge { remove: vec![], fits: false }, "the two newest stay");
    // one limit for all other builds, prompt starts included
    let mut two = items;
    (two[0].build, two[2].what) = (7, What::Start);
    assert_eq!(purge_plan(&two, &sp(1000, 76), &lim), room(76));
    assert!(!purge_plan(&two, &sp(1000, 77), &lim).fits);
    // short free space counts like the budget
    assert_eq!(purge_plan(&items, &sp(5, 5), &lim).remove, [(1, Why::Room)]);
}

#[test]
fn short_free_space_alone_removes_nothing() {
    let items = [it(What::Chat, true, 40, 2 * DAY, 0), it(What::Start, true, 10, DAY, 0), it(What::Chat, true, 10, 15 * DAY, 0), it(What::Unfinished, true, 10, DAY, 0)];
    // a crash dump filled the disk: the age rules go on, the rest stays until something is to be written
    for free in [0, 5, 1000] {
        assert_eq!(purge_plan(&items, &sp(free, 0), &LIM).remove, [(3, Why::Leftover), (2, Why::Old)], "{free} free");
    }
    assert_eq!(purge_plan(&items, &sp(0, 11), &LIM).remove, [(3, Why::Leftover), (2, Why::Old), (0, Why::Room)]);
    // (also when removing one would be enough)
    assert_eq!(purge_plan(&items[..2], &sp(0, 0), &LIM), Purge { remove: vec![], fits: true });
    assert_eq!(purge_plan(&items[..2], &sp(0, 1), &LIM).remove, [(0, Why::Room)]);
    // the budget holds at any time
    let lim = Limits { budget: 49, ..LIM };
    assert_eq!(purge_plan(&items[..2], &sp(0, 0), &lim).remove, [(0, Why::Room)]);
}
