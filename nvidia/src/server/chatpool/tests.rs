//! Made-up data in fresh temporary folders only.

use super::*;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const HOUR: u64 = 3600;
const DAY: u64 = 86400;
const CTX: &str = "model:a;exe:b";
const OTHER: &str = "model:a;exe:c";

/// A folder of `mktemp -d`, removed at the end (by its exact path).
struct Tmp(PathBuf);
impl Tmp {
    fn new() -> Self {
        let o = Command::new("mktemp").args(["-d", "-t", "dsx-chatpool-test.XXXXXXXX"]).output().expect("mktemp");
        assert!(o.status.success());
        Self(PathBuf::from(String::from_utf8(o.stdout).unwrap().trim()))
    }
    fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| n != LOCK_FILE).collect();
        v.sort();
        v
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        assert!(self.0.file_name().unwrap().to_str().unwrap().starts_with("dsx-chatpool-test."));
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cfg(dir: &Path) -> PoolCfg {
    PoolCfg { dir: dir.to_path_buf(), limits: Limits { min_free: 0, ..Limits::new(GIB, GIB) }, start_tokens: 1000, idle_save: None }
}

fn open_at(dir: &Path, ctx: &str, nonce: u64, limits: Limits, free: u64) -> Result<ChatPool> {
    // (a moment's wait for the lock: a process another test just started still holds a copy of the closed file until it
    // has replaced itself)
    ChatPool::open_with(&PoolCfg { limits, ..cfg(dir) }, ctx, nonce, Box::new(move |_| Some(free)), Duration::from_secs(5))
}

fn open(dir: &Path, ctx: &str) -> ChatPool {
    open_at(dir, ctx, random(), cfg(dir).limits, u64::MAX / 2).unwrap()
}

fn toks(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| i.wrapping_mul(7) ^ salt).collect()
}

/// Save a conversation of `tokens` with one rewind point in the middle.
fn save(p: &mut ChatPool, tokens: &[u32], size: usize) -> Result<ConvId> {
    let (state, point) = (vec![tokens.len() as u8; size], vec![9u8; 10]);
    let (a, b) = ([1.5f32, -2.0, tokens.len() as f32], [0.25f32, f32::MIN_POSITIVE]);
    let w = p.write(&[Image { pos: tokens.len(), payload: &state, logits: Some(&a) }, Image { pos: tokens.len() / 2, payload: &point, logits: Some(&b) }], &|| false)?.unwrap();
    let id = w.id;
    p.publish(w, tokens.to_vec())?;
    Ok(id)
}

/// Give every file whose name contains `part` a last use `ago` seconds back (an index says so inside too).
fn age(dir: &Path, part: &str, ago: u64) {
    let t = SystemTime::now() - Duration::from_secs(ago);
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let name = e.file_name().into_string().unwrap();
        if !name.contains(part) || name == LOCK_FILE {
            continue;
        }
        if name.ends_with(".idx") {
            let b = std::fs::read(e.path()).unwrap();
            for ctx in [CTX, OTHER] {
                if let Ok(mut x) = Entry::decode(&b, ctx) {
                    x.used = secs(t);
                    std::fs::write(e.path(), x.encode(ctx)).unwrap();
                }
            }
        }
        File::options().write(true).open(e.path()).unwrap().set_modified(t).unwrap();
        n += 1;
    }
    assert!(n > 0, "no file with {part} in its name");
}

// --- formats

#[test]
fn checksum_is_xxh64() {
    // published values of the algorithm
    assert_eq!(xxh64(b"", 0), 0xef46_db37_51d8_e999);
    assert_eq!(xxh64(b"a", 0), 0xd24e_c4f1_a98c_6e5b);
    assert_eq!(xxh64(b"abc", 0), 0x44bc_2cf5_ad77_0999);
    // values of libxxhash 0.8 for the bytes 11, 48, 85, ... (+37 each), without and with a seed: below, at and above the
    // 32 bytes it works in, and several of them with a rest
    for (n, plain, seeded) in [
        (31, 0xe4a0_e629_e519_a4ae, 0xa348_b910_bc65_b7bd),
        (32, 0xcc6b_8aaa_da79_0b2d, 0x41c2_eada_450d_18f0),
        (33, 0x35ec_4985_0475_a832, 0xb6f8_c0b7_6af8_f9da),
        (64, 0x155c_cce4_bf32_befc, 0x4779_d2a2_6a50_85a9),
        (100, 0x4826_e367_566e_a023, 0xe384_91a6_daeb_0e8a),
    ] {
        let b: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
        assert_eq!((xxh64(&b, 0), xxh64(&b, 0x9e37_79b9_7f4a_7c15)), (plain, seeded), "{n} bytes");
    }
    // one changed bit anywhere changes it, for every length around the block sizes
    for n in [1usize, 3, 4, 7, 8, 31, 32, 33, 63, 64, 100] {
        let a: Vec<u8> = (0..n as u8).collect();
        let h = xxh64(&a, 1);
        for i in 0..n {
            let mut b = a.clone();
            b[i] ^= 0x10;
            assert_ne!(xxh64(&b, 1), h, "{n} bytes, byte {i}");
        }
    }
}

#[test]
fn names_are_recognised_exactly_or_not_at_all() {
    let c = ConvId { build: 0xab, nonce: 0xcd, id: 12 };
    assert_eq!(parse_name(&c.index()), Some(Name::Index(c)));
    assert_eq!(parse_name(&c.part(3)), Some(Name::Part(c, 3)));
    assert_eq!(parse_name(&start_name(1, 4096, 2)), Some(Name::Start { build: 1, tokens: 4096, hash: 2 }));
    assert_eq!(parse_name(&format!(".{}.{:016x}.tmp", c.index(), 5)), Some(Name::Temp));
    for n in [
        LOCK_FILE,
        "dsx-conv-00000000000000ab-00000000000000cd-12",
        "dsx-conv-00000000000000AB-00000000000000cd-12.idx",
        "dsx-conv-ab-00000000000000cd-12.idx",
        "dsx-conv-00000000000000ab-00000000000000cd-+12.idx",
        "dsx-conv-00000000000000ab-00000000000000cd-012.idx",
        "dsx-conv-00000000000000ab-00000000000000cd-12.bin",
        "dsx-conv-00000000000000ab-00000000000000cd-12-3.idx",
        "dsx-conv-00000000000000ab-00000000000000cd-12.idx.tmp",
        "dsx-start-0000000000000001-4096.bin",
        "strata-conv-00000000000000ab-12.idx",
        "strata-room.lock",
        ".notes.tmp",
        "notes.idx",
        "",
    ] {
        assert_eq!(parse_name(n), None, "{n}");
    }
}

#[test]
fn state_file_round_trip_and_every_damage_is_found() {
    let t = Tmp::new();
    let p = t.0.join("x");
    let (payload, logits): (Vec<u8>, Vec<f32>) = ((0..200u8).collect(), vec![1.0, f32::MIN_POSITIVE, -0.0, 3.5e30]);
    let (bytes, _) = write_state(&p, [1, 2, 3], &payload, Some(&logits), &|| false).unwrap().unwrap();
    let f = read_state(&p, [1, 2, 3]).unwrap();
    assert_eq!(f.payload(), payload);
    assert_eq!(f.logits.as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let good = std::fs::read(&p).unwrap();
    assert_eq!(good.len() as u64, bytes);
    // another conversation's file, a changed byte anywhere, a cut or longer file
    assert!(matches!(read_state(&p, [1, 2, 4]), Err(ReadFail::Bad(_))));
    for i in 0..good.len() {
        let mut b = good.clone();
        b[i] ^= 1;
        std::fs::write(&p, &b).unwrap();
        assert!(matches!(read_state(&p, [1, 2, 3]), Err(ReadFail::Bad(_))), "byte {i}");
    }
    for n in [0, 8, HEADER - 1, HEADER, good.len() - 1] {
        std::fs::write(&p, &good[..n]).unwrap();
        assert!(matches!(read_state(&p, [1, 2, 3]), Err(ReadFail::Bad(_))), "{n} bytes");
    }
    std::fs::write(&p, [&good[..], &[0]].concat()).unwrap();
    assert!(matches!(read_state(&p, [1, 2, 3]), Err(ReadFail::Bad(_))));
    // the older format (no checksum) is refused, not misread
    std::fs::write(&p, [b"DSXSTAT1".as_slice(), &[0; 100]].concat()).unwrap();
    assert!(matches!(read_state(&p, [1, 2, 3]), Err(ReadFail::Bad(_))));
    // a missing file says nothing about its contents
    std::fs::remove_file(&p).unwrap();
    assert!(matches!(read_state(&p, [1, 2, 3]), Err(ReadFail::Io(_))));
    // without next-token values; never over an existing file
    write_state(&p, [1, 2, 3], &payload, None, &|| false).unwrap();
    assert!(read_state(&p, [1, 2, 3]).unwrap().logits.is_none());
    assert_eq!(write_state(&p, [1, 2, 3], b"x", None, &|| false).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(read_state(&p, [1, 2, 3]).unwrap().payload(), payload);
}

#[test]
fn index_round_trip_and_every_damage_is_found() {
    let part = |part, pos| Part { part, pos, bytes: 100 + part, sum: 77 * part, logits: true };
    let e = Entry { id: ConvId { build: 1, nonce: 2, id: 3 }, tokens: toks(50, 1), points: vec![part(1, 20), part(3, 40)], state: part(0, 50), used: 1_700_000_000, continued: 4, unreadable: 0, refused: 0 };
    let b = e.encode(CTX);
    assert_eq!(Entry::decode(&b, CTX).unwrap(), e);
    assert!(Entry::decode(&b, OTHER).is_err(), "another build's index");
    for i in 0..b.len() {
        let mut d = b.clone();
        d[i] ^= 4;
        assert!(Entry::decode(&d, CTX).is_err(), "byte {i}");
        assert!(Entry::decode(&b[..i], CTX).is_err(), "cut at {i}");
    }
}

// --- across runs

#[test]
fn a_conversation_comes_back_in_the_next_run_with_its_points_and_values() {
    let t = Tmp::new();
    let id = {
        let mut p = open(&t.0, CTX);
        assert!(p.entries().is_empty());
        save(&mut p, &toks(100, 1), 500).unwrap()
    };
    let mut p = open(&t.0, CTX);
    assert_eq!(p.entries().len(), 1);
    let e = p.entries()[0].clone();
    assert_eq!((e.id, &e.tokens, e.points.iter().map(|q| q.pos).collect::<Vec<_>>(), e.continued), (id, &toks(100, 1), vec![50], 0));
    let e = p.take(0);
    let s = p.read(&e, None).unwrap();
    assert_eq!((s.payload(), s.logits.as_deref()), (&[100u8; 500][..], Some(&[1.5f32, -2.0, 100.0][..])));
    let s = p.read(&e, Some(0)).unwrap();
    assert_eq!((s.payload(), s.logits.as_deref()), (&[9u8; 10][..], Some(&[0.25f32, f32::MIN_POSITIVE][..])));
    // it stays after it was loaded, also for the run after this one, and counts as continued
    p.loaded(e);
    assert_eq!(p.entries().len(), 1);
    drop(p);
    assert_eq!(open(&t.0, CTX).entries()[0].continued, 1);
}

#[test]
fn a_newer_copy_replaces_the_older_one_only_when_complete() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let a = save(&mut p, &toks(100, 1), 500).unwrap();
    let other = save(&mut p, &toks(80, 2), 500).unwrap();
    // loading it, then writing a longer one: both are there until the index of the longer one is
    let e = p.take(0);
    p.loaded(e);
    let w = p.write(&[Image { pos: 120, payload: &[1; 50], logits: Some(&[1.0]) }], &|| false).unwrap().unwrap();
    assert!(t.names().contains(&a.index()) && t.names().contains(&a.part(0)));
    let b = w.id;
    p.publish(w, toks(120, 1)).unwrap();
    assert!(p.settle(None));
    let names = t.names();
    assert!(!names.iter().any(|n| n.starts_with(&a.stem())), "{names:?}");
    assert!(names.contains(&b.index()) && names.contains(&other.index()));
    assert_eq!(p.entries().iter().map(|e| (e.id, e.continued)).collect::<Vec<_>>(), [(other, 0), (b, 1)]);
    // a copy that grew in its seat after it was saved was continued as well; the same tokens again were not
    let c = save(&mut p, &toks(90, 2), 10).unwrap();
    assert_eq!(p.entries().iter().find(|e| e.id == c).unwrap().continued, 1);
    let d = save(&mut p, &toks(60, 3), 10).unwrap();
    assert!(p.has(&toks(60, 3), true) && p.has(&toks(30, 3), true) && !p.has(&toks(59, 3), true), "30 is its rewind point");
    assert_eq!(p.entries().iter().find(|e| e.id == d).unwrap().continued, 0);
    // saved "already" means all files are there
    std::fs::remove_file(t.0.join(d.part(1))).unwrap();
    assert!(!p.has(&toks(60, 3), true));
}

#[test]
fn a_conversation_being_loaded_is_not_replaced_or_removed() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let a = save(&mut p, &toks(100, 1), 500).unwrap();
    let e = p.take(0);
    // the slot it goes to holds a longer copy of it, which is saved first; and the pool has no room
    p.limits.budget = 1200;
    let b = save(&mut p, &toks(120, 1), 500);
    assert!(b.is_err(), "both do not fit");
    p.limits.budget = GIB;
    save(&mut p, &toks(120, 1), 500).unwrap();
    assert_eq!(p.read(&e, None).unwrap().payload().len(), 500);
    p.loaded(e);
    assert!(p.entries().iter().any(|e| e.id == a));
}

#[test]
fn stopped_between_the_states_and_the_index() {
    let t = Tmp::new();
    let w = {
        let mut p = open(&t.0, CTX);
        save(&mut p, &toks(10, 1), 5).unwrap();
        p.write(&[Image { pos: 4, payload: b"abcd", logits: Some(&[1.0]) }, Image { pos: 2, payload: b"p", logits: Some(&[1.0]) }], &|| false).unwrap().unwrap()
        // the process ends here
    };
    // an index that was being written
    let tmp = format!(".{}.{:016x}.tmp", w.id.index(), 1);
    std::fs::write(t.0.join(&tmp), b"half").unwrap();
    let p = open(&t.0, CTX);
    assert_eq!(p.entries().len(), 1, "only the finished one");
    drop(p);
    assert!(t.names().contains(&w.id.part(0)) && t.names().contains(&tmp), "not older than an hour: left alone");
    age(&t.0, &w.id.stem(), HOUR + 5);
    let p = open(&t.0, CTX);
    assert_eq!(p.entries().len(), 1);
    assert_eq!(t.names().len(), 3, "{:?}", t.names());
}

#[test]
fn two_runs_with_the_same_number_do_not_overwrite_each_other() {
    let t = Tmp::new();
    let lim = cfg(&t.0).limits;
    let a = save(&mut open_at(&t.0, CTX, 7, lim, GIB).unwrap(), &toks(30, 1), 40).unwrap();
    let before = std::fs::read(t.0.join(a.part(0))).unwrap();
    let mut p = open_at(&t.0, CTX, 7, lim, GIB).unwrap();
    let b = save(&mut p, &toks(30, 2), 40).unwrap();
    assert_ne!(a, b);
    assert_eq!(std::fs::read(t.0.join(a.part(0))).unwrap(), before);
    drop(p);
    assert_eq!(open(&t.0, CTX).entries().len(), 2);
}

#[test]
fn damaged_files_go_and_the_rest_stays() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let ids: Vec<ConvId> = (0..4).map(|k| save(&mut p, &toks(40 + k, k as u32), 100).unwrap()).collect();
    drop(p);
    // an index with a changed byte, a missing state, a state cut short
    let path = t.0.join(ids[0].index());
    let mut b = std::fs::read(&path).unwrap();
    b[60] ^= 1;
    std::fs::write(&path, b).unwrap();
    std::fs::remove_file(t.0.join(ids[1].part(0))).unwrap();
    std::fs::write(t.0.join(ids[2].part(0)), b"DSXFILE2").unwrap();
    let mut p = open(&t.0, CTX);
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [ids[3]]);
    assert_eq!(t.names().len(), 3, "{:?}", t.names());
    // right size, wrong contents: found when it is read
    let path = t.0.join(ids[3].part(0));
    let mut b = std::fs::read(&path).unwrap();
    b[HEADER + 50] ^= 1;
    std::fs::write(&path, b).unwrap();
    let e = p.take(0);
    assert!(matches!(p.read(&e, None), Err(ReadFail::Bad(_))));
    p.discard(e);
    assert!(t.names().is_empty() && p.entries().is_empty());
}

#[test]
fn a_conversation_that_does_not_load_has_a_number_of_tries() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    save(&mut p, &toks(40, 1), 100).unwrap();
    // no GPU memory for it, any number of times: that is not its fault
    for _ in 0..20 {
        let e = p.take(0);
        p.not_loaded(e, NotLoaded::NoFault);
        assert_eq!((p.entries().len(), p.held.len()), (1, 0));
    }
    // its file cannot be read: twice
    let e = p.take(0);
    p.not_loaded(e, NotLoaded::Unreadable);
    assert_eq!(p.entries().len(), 1);
    let e = p.take(0);
    p.not_loaded(e, NotLoaded::Unreadable);
    assert!(p.entries().is_empty() && t.names().is_empty());
    // the engine does not take it: five times in a row, then it costs no request a load any more
    save(&mut p, &toks(40, 1), 100).unwrap();
    for k in [1, 2, 3, 4, 0, 1, 2, 3, 4, 5] {
        assert_eq!((p.entries().len(), p.held.len()), (1, 0), "{k}");
        let e = p.take(0);
        if k == 0 { p.loaded(e) } else { p.not_loaded(e, NotLoaded::Refused) }
    }
    p.settle(None);
    assert!(p.entries().is_empty() && t.names().is_empty() && p.held.is_empty());
}

#[test]
fn a_damaged_rewind_point_costs_the_point_only() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let images = [Image { pos: 90, payload: &[1; 50], logits: Some(&[1.0]) }, Image { pos: 30, payload: &[2; 10], logits: Some(&[2.0]) }, Image { pos: 60, payload: &[3; 10], logits: Some(&[3.0]) }];
    let w = p.write(&images, &|| false).unwrap().unwrap();
    let id = w.id;
    p.publish(w, toks(90, 1)).unwrap();
    // found while it is loaded
    std::fs::write(t.0.join(id.part(2)), b"DSXFILE2 damaged").unwrap();
    let mut e = p.take(0);
    assert!(matches!(p.read(&e, Some(1)), Err(ReadFail::Bad(_))));
    p.drop_point(&mut e, 1);
    assert_eq!(p.read(&e, Some(0)).unwrap().payload(), &[2; 10]);
    p.loaded(e);
    drop(p);
    let mut p = open(&t.0, CTX);
    assert_eq!(p.entries()[0].points.iter().map(|q| q.pos).collect::<Vec<_>>(), [30]);
    assert_eq!(t.names(), [id.part(0), id.part(1), id.index()]);
    // found at the start, cut short or gone
    std::fs::write(t.0.join(id.part(1)), b"x").unwrap();
    drop(p);
    p = open(&t.0, CTX);
    assert_eq!((p.entries().len(), p.entries()[0].points.len()), (1, 0));
    assert_eq!(p.read(&p.entries()[0], None).unwrap().payload(), &[1; 50]);
    assert_eq!(t.names(), [id.part(0), id.index()]);
    drop(p);
    assert_eq!(open(&t.0, CTX).entries().len(), 1);
}

// --- a folder or a disk that does not work

#[test]
fn no_pool_no_folder_is_made() {
    let t = Tmp::new();
    let missing = t.0.join("not-mounted");
    let e = |dir: &Path| ChatPool::open_with(&cfg(dir), CTX, 1, Box::new(|_| None), Duration::ZERO).err().expect("no pool").to_string();
    assert!(e(&missing).contains("does not exist"));
    assert!(!missing.exists());
    assert!(e(Path::new("relative/pool")).contains("absolute"));
    std::fs::write(&missing, b"a file").unwrap();
    assert!(e(&missing).contains("does not exist"));
    // not writable, with and without an earlier lock file
    use std::os::unix::fs::PermissionsExt;
    let ro = t.0.join("ro");
    std::fs::create_dir(&ro).unwrap();
    for _ in 0..2 {
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o500)).unwrap();
        assert!(e(&ro).contains("cannot be written"));
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::write(ro.join(LOCK_FILE), b"").unwrap();
    }
    // one server per folder
    let first = open(&ro, CTX);
    assert!(e(&ro).contains("in use by another server"));
    drop(first);
    open(&ro, CTX);
}

#[test]
fn a_pool_that_goes_away_fails_the_save_only() {
    let t = Tmp::new();
    let dir = t.0.join("pool");
    std::fs::create_dir(&dir).unwrap();
    let mut p = open(&dir, CTX);
    save(&mut p, &toks(40, 1), 100).unwrap();
    std::fs::rename(&dir, t.0.join("moved")).unwrap();
    assert!(save(&mut p, &toks(40, 2), 100).is_err());
    assert!(p.save_start(&toks(40, 3), b"x").is_err());
    let e = p.take(0);
    assert!(matches!(p.read(&e, None), Err(ReadFail::Io(_))));
    p.idle();
    assert!(!dir.exists(), "nothing makes the folder again");
}

#[test]
fn a_full_disk_costs_no_saved_conversation() {
    let t = Tmp::new();
    let free = Arc::new(AtomicU64::new(100 * GIB));
    let f = free.clone();
    let limits = Limits::new(GIB, GIB);
    let mut p = ChatPool::open_with(&PoolCfg { limits, ..cfg(&t.0) }, CTX, 1, Box::new(move |_| Some(f.load(Ordering::Relaxed))), Duration::ZERO).unwrap();
    save(&mut p, &toks(40, 1), 100_000).unwrap();
    save(&mut p, &toks(40, 2), 100_000).unwrap();
    // something else filled the disk: emptying the pool would not be enough, so nothing goes
    free.store(GIB, Ordering::Relaxed);
    let n = t.names();
    let e = save(&mut p, &toks(40, 3), 1000).unwrap_err();
    assert!(e.to_string().contains("no room"), "{e}");
    assert_eq!(t.names(), n);
    // one conversation less is enough: the one unused longest goes, then the write fits under the 4 GiB rule
    p.entries[0].used -= 100;
    free.store(4 * GIB - 50_000, Ordering::Relaxed);
    save(&mut p, &toks(40, 3), 1000).unwrap();
    assert_eq!(p.entries().iter().map(|e| e.tokens.clone()).collect::<Vec<_>>(), [toks(40, 2), toks(40, 3)]);
}

/// Runs this test binary again with only the test `name`, with the folder in an environment variable.
fn child(name: &str, dir: &Path, sh: &str) -> Command {
    let mut c = Command::new("sh");
    c.arg("-c").arg(format!("{sh}exec \"$0\" --exact --ignored --nocapture \"$1\"")).arg(std::env::current_exe().unwrap()).arg(format!("server::chatpool::tests::{name}")).env("DSX_POOL_TEST_DIR", dir);
    c
}

/// Not a test of its own: a process that saves conversations until it is killed.
#[test]
#[ignore = "started by killed_while_writing"]
fn child_saves_without_end() {
    let Some(dir) = std::env::var_os("DSX_POOL_TEST_DIR") else { return };
    let mut p = open(Path::new(&dir), CTX);
    for k in 1.. {
        let n = 1 + k % 40;
        save(&mut p, &toks(200 * n, k as u32 % 5), 400_000).unwrap();
    }
}

#[test]
fn killed_while_writing() {
    use std::os::unix::process::ExitStatusExt;
    let t = Tmp::new();
    let mut unfinished = 0;
    // at least 12 kills, and on until some have hit a write
    for round in 0..400u64 {
        if round >= 12 && unfinished >= 3 {
            break;
        }
        let mut c = child("child_saves_without_end", &t.0, "").stdout(std::process::Stdio::null()).spawn().unwrap();
        let began = Instant::now();
        while t.names().len() < 4 && began.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(20 + 13 * (round % 12) + round % 5));
        c.kill().unwrap();
        assert_eq!(c.wait().unwrap().signal(), Some(9), "it was writing when it was killed");
        // every conversation the next run takes is whole; what was half written is not taken
        let mut p = open(&t.0, CTX);
        assert!(!p.entries().is_empty());
        for _ in 0..p.entries().len() {
            let e = p.take(0);
            assert_eq!(p.read(&e, None).unwrap().payload(), &vec![e.tokens.len() as u8; 400_000][..]);
            p.read(&e, Some(0)).unwrap();
            p.loaded(e);
        }
        let whole: HashSet<String> = p.entries().iter().flat_map(|e| [e.id.index(), e.id.part(0), e.id.part(1)]).collect();
        unfinished += t.names().iter().filter(|n| !whole.contains(*n)).count();
    }
    assert!(unfinished >= 3, "no kill hit a write: the test shows nothing");
    // and an hour later the leftovers are gone
    age(&t.0, "dsx-conv-", HOUR + 5);
    let p = open(&t.0, CTX);
    assert_eq!(t.names().len(), 3 * p.entries().len());
}

/// Not a test of its own: a process whose files cannot get larger than 100 KiB.
#[test]
#[ignore = "started by a_write_that_stops_half_way"]
fn child_cannot_write_much() {
    let Some(dir) = std::env::var_os("DSX_POOL_TEST_DIR") else { return };
    let dir = Path::new(&dir);
    let mut p = open(dir, CTX);
    save(&mut p, &toks(40, 1), 1000).unwrap();
    let n = std::mem::ManuallyDrop::new(Tmp(dir.to_path_buf()));
    let before = n.names();
    assert!(save(&mut p, &toks(40, 2), 300_000).is_err());
    assert!(p.save_start(&toks(40, 2), &vec![0; 300_000]).is_err());
    // the index alone too large: its states go with it
    assert!(save(&mut p, &toks(40_000, 3), 1000).is_err());
    assert_eq!(n.names(), before, "nothing half-written stays");
    assert!(p.held.is_empty());
    save(&mut p, &toks(40, 4), 1000).unwrap();
    println!("child done");
}

#[test]
fn a_write_that_stops_half_way() {
    let t = Tmp::new();
    // (blocks of 512 bytes in sh)
    let o = child("child_cannot_write_much", &t.0, "trap '' XFSZ; ulimit -f 200; ").output().unwrap();
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success() && out.contains("child done"), "{out}{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(open(&t.0, CTX).entries().len(), 2);
}

/// Saves a conversation cut off while its prompt was being read: no next-token values, an anchor and a checkpoint.
fn save_partly_read(p: &mut ChatPool, tokens: &[u32]) -> ConvId {
    let n = tokens.len();
    let w = p.write(&[Image { pos: n, payload: &[n as u8; 60], logits: None }, Image { pos: n / 4, payload: &[7; 10], logits: Some(&[4.0]) }, Image { pos: n / 2, payload: &[8; 10], logits: None }], &|| false).unwrap().unwrap();
    let id = w.id;
    p.publish(w, tokens.to_vec()).unwrap();
    id
}

#[test]
fn a_prompt_that_was_being_read_comes_back_as_far_as_it_got() {
    let t = Tmp::new();
    let a = save_partly_read(&mut open(&t.0, CTX), &toks(100, 1));
    let mut p = open(&t.0, CTX);
    let e = p.take(0);
    assert_eq!((e.id, e.tokens.len(), e.complete()), (a, 100, false), "it is told apart from a complete one");
    let s = p.read(&e, None).unwrap();
    assert_eq!((s.payload(), s.logits.is_none()), (&[100u8; 60][..], true));
    // the checkpoint of the request before stays, the anchor goes
    assert_eq!(e.points.iter().map(|q| q.pos).collect::<Vec<_>>(), [25]);
    assert_eq!(p.read(&e, Some(0)).unwrap().logits.as_deref(), Some(&[4.0f32][..]));
    p.loaded(e);
    // it is saved already, unless the same tokens are complete now; the checkpoint is complete
    assert!(p.has(&toks(100, 1), false) && !p.has(&toks(100, 1), true) && p.has(&toks(25, 1), true));
    // read further, it replaces itself; read to the end, too
    let b = save_partly_read(&mut p, &toks(140, 1));
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [b]);
    let c = save(&mut p, &toks(140, 1), 50).unwrap();
    assert_eq!(p.entries().iter().map(|e| (e.id, e.complete())).collect::<Vec<_>>(), [(c, true)]);
    assert!(p.has(&toks(140, 1), false), "the complete one serves it as well");
    // the next message is being read: the finished turn before it stays until that one is finished
    let d = save_partly_read(&mut p, &toks(200, 1));
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [c, d]);
    let f = save(&mut p, &toks(220, 1), 50).unwrap();
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [f]);
    p.settle(None);
    assert_eq!(t.names().len(), 3);
}

#[test]
fn a_save_that_is_told_to_stop_leaves_nothing_behind() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let old = save(&mut p, &toks(50, 1), 100).unwrap();
    let before = t.names();
    let state: Vec<u8> = (0..2 * BLOCK + 5).map(|k| (k % 251) as u8).collect();
    let images = || [Image { pos: 60, payload: &state, logits: Some(&[1.0, 2.0]) }, Image { pos: 50, payload: &[3; 10], logits: Some(&[3.0]) }];
    // asked before every block: three of the state, one of the point
    for at in 0..4 {
        let asked = Cell::new(0);
        let r = p.write(&images(), &|| asked.replace(asked.get() + 1) == at).unwrap();
        assert!(r.is_none() && asked.get() == at + 1, "stops at once");
        assert_eq!(t.names(), before);
        assert!(p.held.is_empty());
    }
    assert_eq!(p.entries()[0].id, old);
    let asked = Cell::new(0);
    let w = p.write(&images(), &|| { asked.set(asked.get() + 1); false }).unwrap().unwrap();
    assert_eq!(asked.get(), 4);
    p.publish(w, toks(60, 1)).unwrap();
    // written in blocks or read at once, the checksum is the same
    assert!(p.read(&p.entries()[0], None).unwrap().payload() == state);
}

#[test]
fn an_older_copy_goes_only_when_the_newer_one_is_on_the_disk() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let a = save(&mut p, &toks(100, 1), 500).unwrap();
    // the flushes wait for a word, and say what was there at each
    let (go, wait) = mpsc::channel::<bool>();
    let seen: Arc<Mutex<Vec<(String, bool)>>> = Default::default();
    let (log, old) = (seen.clone(), t.0.join(a.index()));
    p.disk = Disk::new(t.0.clone(), Box::new(move |f: &Path| {
        let ok = wait.recv().unwrap();
        log.lock().unwrap().push((f.file_name().unwrap().to_str().unwrap().to_string(), old.exists()));
        if ok { Ok(()) } else { Err(io::Error::other("no")) }
    })).unwrap();
    let b = save(&mut p, &toks(120, 1), 500).unwrap();
    // the engine goes on: the newer one is in use at once, the older one only still on the disk
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [b]);
    assert!(!p.settle(Some(Instant::now() + Duration::from_millis(50))), "it does not wait longer than it may");
    assert!(p.flushing());
    assert_eq!(t.names().len(), 6);
    (0..4).for_each(|_| go.send(true).unwrap());
    assert!(p.settle(None));
    let folder = t.0.file_name().unwrap().to_str().unwrap().to_string();
    assert_eq!(*seen.lock().unwrap(), [b.part(0), b.part(1), b.index(), folder].map(|n| (n, true)), "states, index, folder, and only then the older copy");
    assert_eq!(t.names(), [b.part(0), b.part(1), b.index()]);
    // a flush that fails keeps both; after invalid numbers neither may stay
    go.send(false).unwrap();
    let c = save(&mut p, &toks(130, 1), 500).unwrap();
    p.settle(None);
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [c]);
    assert!(t.names().contains(&b.index()) && t.names().contains(&c.index()));
    p.wipe();
    assert!(t.names().is_empty(), "{:?}", t.names());
}

#[test]
fn older_copies_about_to_go_cost_nobody_else_their_place() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let other = save(&mut p, &toks(80, 2), 100_000).unwrap();
    p.entries[0].used -= 9999;
    save(&mut p, &toks(100, 1), 100_000).unwrap();
    p.disk = Disk::new(t.0.clone(), Box::new(|_| {
        std::thread::sleep(Duration::from_millis(60));
        Ok(())
    })).unwrap();
    save(&mut p, &toks(110, 1), 100_000).unwrap();
    // room for three and a bit: the older copy of 110 counts until it is gone
    p.limits.budget = 350_000;
    save(&mut p, &toks(50, 3), 100_000).unwrap();
    assert!(p.entries().iter().any(|e| e.id == other));
    p.settle(None);
    assert_eq!(p.entries().len(), 3);
    assert_eq!(t.names().len(), 9);
}

/// A disk thread whose flushes wait for a word (Err: the word never comes, go on) and that is given up soon.
fn slow_disk(p: &mut ChatPool) -> mpsc::Sender<()> {
    let (go, wait) = mpsc::channel::<()>();
    p.disk = Disk::new(p.dir.clone(), Box::new(move |_| {
        let _ = wait.recv();
        Ok(())
    })).unwrap();
    p.disk.limit = Duration::from_millis(200);
    go
}

#[test]
fn a_flush_that_panics_ends_its_job_and_nothing_else() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let a = save(&mut p, &toks(100, 1), 500).unwrap();
    let first = AtomicU64::new(0);
    p.disk = Disk::new(t.0.clone(), Box::new(move |_| {
        assert!(first.fetch_add(1, Ordering::SeqCst) > 0, "made up");
        Ok(())
    })).unwrap();
    let b = save(&mut p, &toks(120, 1), 500).unwrap();
    let s = Instant::now();
    assert!(p.settle(None) && s.elapsed() < Duration::from_secs(5));
    assert!(!p.flushing() && !p.stuck());
    assert!(t.0.join(a.index()).exists() && t.0.join(b.index()).exists(), "both stay");
    // the thread goes on
    let c = save(&mut p, &toks(130, 1), 500).unwrap();
    assert!(p.settle(None));
    assert!(!t.0.join(b.index()).exists() && t.0.join(c.index()).exists());
}

#[test]
fn a_disk_that_hangs_is_waited_for_once() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let other = save(&mut p, &toks(80, 2), 100_000).unwrap();
    save(&mut p, &toks(100, 1), 100_000).unwrap();
    assert_eq!(p.disk.limit, Duration::from_secs(10), "every request waits that long, once");
    let go = slow_disk(&mut p);
    let b = save(&mut p, &toks(110, 1), 100_000).unwrap();
    let ms = |s: Instant| s.elapsed().as_millis();
    // full, with a copy about to go: the write waits for it, is refused, and costs nobody their place
    p.limits.budget = 350_000;
    let s = Instant::now();
    assert!(save(&mut p, &toks(50, 3), 100_000).unwrap_err().to_string().contains("does not answer"));
    assert!((200..5000).contains(&ms(s)), "{} ms", ms(s));
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [other, b]);
    assert_eq!(t.names().len(), 9);
    // from then on nothing waits: no write (with room, too), no look at what is saved, no rewind point, no wipe, no stop
    let s = Instant::now();
    p.limits.budget = GIB;
    assert!(p.stuck() && p.flushing());
    assert!(save(&mut p, &toks(50, 3), 10).is_err() && p.save_start(&toks(20, 9), &[1; 10]).is_err() && !p.wants_start(&toks(20, 9), true));
    assert!(p.has(&toks(110, 1), true));
    assert!(!p.settle(Some(Instant::now() + Duration::from_secs(9))));
    let mut e = p.take(1);
    p.drop_point(&mut e, 0);
    p.loaded(e);
    assert!(ms(s) < 150, "{} ms", ms(s));
    // it answers again: saved as before, and the older copy went
    drop(go);
    while p.flushing() {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!p.stuck());
    save(&mut p, &toks(50, 3), 10).unwrap();
    assert_eq!(p.entries().len(), 3);
    // invalid numbers while it hangs: waited for once, and nothing of this build is left
    let _go = slow_disk(&mut p);
    save(&mut p, &toks(60, 3), 10).unwrap();
    let s = Instant::now();
    p.wipe();
    p.wipe();
    assert!((200..390).contains(&ms(s)), "{} ms", ms(s));
    assert!(t.names().is_empty(), "{:?}", t.names());
    // the end of the server does not wait for it either
    let s = Instant::now();
    drop(p);
    assert!(ms(s) < 150, "{} ms", ms(s));
}

#[test]
fn what_is_given_up_while_the_disk_hangs_goes_when_it_answers() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    save(&mut p, &toks(100, 1), 500).unwrap();
    let write = |p: &mut ChatPool| p.write(&[Image { pos: 60, payload: &[1; 50], logits: None }], &|| false).unwrap().unwrap();
    // two conversations wait for a seat; then the disk hangs
    let (a, b) = (write(&mut p), write(&mut p));
    let go = slow_disk(&mut p);
    let c = save(&mut p, &toks(120, 1), 500).unwrap();
    assert!(!p.settle(None));
    let before = t.names();
    // one has its seat, the request of the other one ends: neither touches the disk
    let (ida, idb) = (a.id, b.id);
    p.abandon(&a);
    assert!(p.publish(b, toks(60, 5)).unwrap_err().to_string().contains("does not answer"));
    assert_eq!(t.names(), before);
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [c]);
    assert!(p.held.contains(&ida.stem()) && p.held.contains(&idb.stem()));
    // it answers again
    drop(go);
    while p.flushing() {
        std::thread::sleep(Duration::from_millis(1));
    }
    p.make_room(10, false).unwrap();
    assert_eq!(t.names(), [c.part(0), c.part(1), c.index()]);
    assert!(p.held.is_empty() && p.left.is_empty());
}

#[test]
fn an_older_copy_stays_when_the_newer_one_went_before_its_flush() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let a = save(&mut p, &toks(100, 1), 500).unwrap();
    let go = slow_disk(&mut p);
    save(&mut p, &toks(120, 1), 500).unwrap();
    // it does not load
    let e = p.take(0);
    p.discard(e);
    drop(go);
    assert!(p.settle(None));
    assert_eq!(t.names(), [a.part(0), a.part(1), a.index()]);
    drop(p);
    assert_eq!(open(&t.0, CTX).entries().iter().map(|e| e.id).collect::<Vec<_>>(), [a], "the next start finds it");
}

#[test]
fn without_its_disk_thread_the_pool_is_off() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    save(&mut p, &toks(100, 1), 500).unwrap();
    let (tx, _) = mpsc::channel();
    p.disk.tx = Some(tx);
    save(&mut p, &toks(120, 1), 500).unwrap();
    assert!(p.stuck() && !p.flushing() && p.settle(None));
    assert!(save(&mut p, &toks(50, 3), 10).is_err());
}

// --- what is removed when, on files

#[test]
fn unknown_files_and_locks_are_never_touched() {
    let t = Tmp::new();
    let strange = ["strata-conv-00000000000000ab-1.idx", "strata-room.lock", "notes.txt", "dsx-conv-1-2-3.idx", ".dsx-conv.tmp", "dsx-live-1.lock"];
    for n in strange {
        std::fs::write(t.0.join(n), vec![0; 5000]).unwrap();
        File::options().write(true).open(t.0.join(n)).unwrap().set_modified(SystemTime::now() - Duration::from_secs(90 * DAY)).unwrap();
    }
    // a folder and a link with a name of ours
    let c = ConvId { build: 1, nonce: 1, id: 1 };
    std::fs::create_dir(t.0.join(c.part(0))).unwrap();
    std::os::unix::fs::symlink(t.0.join("notes.txt"), t.0.join(c.index())).unwrap();
    let mut p = open_at(&t.0, CTX, 1, Limits { min_free: 0, ..Limits::new(1000, 0) }, 0).unwrap();
    assert!(save(&mut p, &toks(10, 1), 5000).is_err());
    p.wipe();
    drop(p);
    let names = t.names();
    for n in strange.iter().map(|n| n.to_string()).chain([c.index(), c.part(0)]) {
        assert!(names.contains(&n), "{n} is gone");
    }
    assert!(t.0.join(LOCK_FILE).exists());
}

#[test]
fn another_builds_files_stay_three_days_even_when_room_is_short() {
    let t = Tmp::new();
    let mut p = open(&t.0, OTHER);
    let old = save(&mut p, &toks(50, 1), 4000).unwrap();
    let new = save(&mut p, &toks(50, 2), 4000).unwrap();
    p.save_start(&toks(64, 9), &[7; 1000]).unwrap();
    drop(p);
    // the build was last at work 2.9 days ago; one of its chats is 10 days old
    age(&t.0, "dsx-", 3 * DAY - HOUR);
    age(&t.0, &old.stem(), 10 * DAY);
    let n = t.names();
    let lim = Limits { min_free: 1000, ..Limits::new(10_000, 5000) };
    let mut p = open_at(&t.0, CTX, 1, lim, 2000).unwrap();
    assert!(p.entries().is_empty(), "not usable for this build");
    assert!(save(&mut p, &toks(50, 1), 4000).is_err(), "no room: this build does without");
    drop(p);
    assert_eq!(t.names(), n, "nothing of the other build is gone");
    // its own start finds everything
    let p = open(&t.0, OTHER);
    assert_eq!(p.entries().iter().map(|e| e.id).collect::<Vec<_>>(), [old, new]);
    drop(p);
    // after three days its chats go; its prompt start waits for the 14 days or for lack of room
    age(&t.0, "dsx-", 3 * DAY + HOUR);
    let mut p = open_at(&t.0, CTX, 2, lim, GIB).unwrap();
    assert_eq!(t.names().len(), 1);
    save(&mut p, &toks(50, 1), 4000).unwrap();
}

#[test]
fn a_conversation_waiting_for_a_seat_is_never_removed() {
    let t = Tmp::new();
    let mut p = open(&t.0, CTX);
    let w = p.write(&[Image { pos: 50, payload: &[1; 4000], logits: Some(&[1.0]) }, Image { pos: 20, payload: &[2; 100], logits: None }, Image { pos: 30, payload: &[3; 100], logits: Some(&[2.0]) }], &|| false).unwrap().unwrap();
    let stem = w.id.stem();
    let files = t.names();
    assert_eq!(files.len(), 3);
    // a month later, far over the budget, no disk space, invalid numbers, every occasion to purge
    age(&t.0, &stem, 30 * DAY);
    p.limits = Limits::new(100, 0);
    p.free = Box::new(|_| Some(0));
    for when in ["start", "idle", "write"] {
        let _ = p.purge(10_000, false, when).unwrap();
    }
    p.wipe();
    assert_eq!(t.names(), files);
    assert_eq!(p.read_part(&w.id, &w.parts[0]).unwrap().payload(), &[1; 4000]);
    assert!(p.read_part(&w.id, &w.parts[1]).unwrap().logits.is_none());
    // its request ends while it waits: it is a saved conversation like any other from now on
    p.limits = cfg(&t.0).limits;
    let id = w.id;
    p.publish(w, toks(50, 1)).unwrap();
    assert_eq!(p.entries()[0].points.iter().map(|q| q.pos).collect::<Vec<_>>(), [30], "a point without next-token values is of no use");
    assert_eq!(t.names(), [id.part(0), id.part(2), id.index()]);
    drop(p);
    let mut p = open(&t.0, CTX);
    assert_eq!(p.entries().len(), 1);
    // one that is not wanted leaves nothing; nor does one that cannot be kept
    let w = p.write(&[Image { pos: 5, payload: &[1; 40], logits: None }], &|| false).unwrap().unwrap();
    p.abandon(&w);
    let w = p.write(&[Image { pos: 5, payload: &[1; 40], logits: None }], &|| false).unwrap().unwrap();
    assert!(p.publish(w, toks(6, 1)).is_err(), "not the state of these tokens");
    assert!(p.held.is_empty());
    assert_eq!(t.names().len(), 3);
}

#[test]
fn prompt_starts_have_one_limit_for_all_builds() {
    let t = Tmp::new();
    let lim = Limits { min_free: 0, ..Limits::new(GIB, 3500) };
    let size = (HEADER + 1000) as u64;
    let mut p = open_at(&t.0, OTHER, 1, lim, GIB).unwrap();
    for k in 0..3 {
        assert_eq!(p.save_start(&toks(100 + k, 1), &[k as u8; 1000]).unwrap(), size);
    }
    drop(p);
    age(&t.0, "-100-", 300);
    age(&t.0, "-101-", 200);
    age(&t.0, "-102-", 100);
    let mut p = open_at(&t.0, CTX, 1, lim, GIB).unwrap();
    assert!(p.find_start(&toks(200, 1), 10).is_none(), "another build's start is never used");
    // written the second time it is seen, or at once when shared; not when too long
    let key = toks(150, 1);
    assert!(!p.wants_start(&key, false) && p.wants_start(&key, false) && p.wants_start(&toks(140, 1), true));
    assert!(!p.wants_start(&toks(1001, 1), true));
    p.save_start(&key, &[5; 1000]).unwrap();
    assert!(!p.wants_start(&key, true), "there already");
    let n = t.names();
    assert!(n.len() == 3 && !n.iter().any(|n| n.contains("-100-")), "the one unused longest went: {n:?}");
    // what was seen once is not remembered without end
    for k in 0..SEEN_MAX as u32 + 10 {
        assert!(!p.wants_start(&[k, 1], false));
        assert!(p.seen.len() <= SEEN_MAX);
    }
    assert!(p.wants_start(&[SEEN_MAX as u32 + 9, 1], false), "the latest are");
    // found by the prompts that open with it and have enough tokens left
    let long = [key.clone(), vec![1; 30]].concat();
    let (pos, path) = p.find_start(&long, 30).unwrap();
    assert_eq!((pos, p.read_start(&path).unwrap().payload()), (150, &[5u8; 1000][..]));
    assert!(p.find_start(&long, 31).is_none() && p.find_start(&toks(200, 2), 1).is_none());
    // also in the next run; one that does not load goes
    drop(p);
    let mut p = open_at(&t.0, CTX, 2, lim, GIB).unwrap();
    assert_eq!(p.find_start(&long, 30).unwrap().0, 150);
    std::fs::write(&path, b"DSXFILE2 damaged").unwrap();
    assert!(p.read_start(&path).is_err());
    p.retire_start(&path);
    assert!(!path.exists() && p.find_start(&long, 30).is_none());
}

#[test]
fn invalid_numbers_wipe_this_builds_states_only() {
    let t = Tmp::new();
    let mut p = open(&t.0, OTHER);
    save(&mut p, &toks(50, 1), 400).unwrap();
    p.save_start(&toks(20, 1), &[0; 10]).unwrap();
    drop(p);
    let theirs = t.names();
    let mut p = open(&t.0, CTX);
    save(&mut p, &toks(50, 1), 400).unwrap();
    p.save_start(&toks(20, 1), &[0; 10]).unwrap();
    assert_eq!(p.wipe(), (1, 1));
    assert_eq!(t.names(), theirs);
    assert!(p.entries().is_empty() && p.find_start(&toks(50, 1), 1).is_none());
    assert_eq!(p.wipe(), (0, 0));
    // a start written again needs two sightings again
    assert!(!p.wants_start(&toks(20, 1), false));
}

#[test]
fn a_seat_waits_a_limited_number_of_times_for_its_save() {
    let t0 = Instant::now();
    let mut s = SaveTries::default();
    assert!(s.due(t0));
    assert!(!s.note(Kept::Failed, t0));
    assert!(!s.due(t0 + Duration::from_secs(59)) && s.due(t0 + SaveTries::PAUSE));
    assert!(!s.note(Kept::Failed, t0));
    assert!(s.note(Kept::Failed, t0), "given up: the seat goes");
    assert!(s.due(t0), "the next conversation starts afresh");
    // saving is off, or nothing to save: the seat goes at once
    assert!(s.note(Kept::Nothing, t0));
    s.note(Kept::Failed, t0);
    assert!(s.note(Kept::Saved, t0));
    // a save broken off for something more urgent is no failure, and the conversation is not saved
    assert!(!s.note(Kept::Stopped, t0) && s.due(t0));
}

#[test]
fn seats_are_saved_once_the_server_is_quiet() {
    let t0 = Instant::now();
    let at = |s| t0 + Duration::from_secs(s);
    let mut s = IdleSaves::new(Some(Duration::from_secs(60)), t0);
    let seats = |v: &'static [(usize, u64)]| v.iter().copied();
    let all = || seats(&[(0, 5), (2, 9), (3, 7)]);
    s.request(at(10));
    assert_eq!(s.next(all(), at(69)), None, "59 s");
    // the one used last first, the model's own first seat like any other
    assert_eq!(s.next(all(), at(70)), Some((2, 9)));
    s.note((2, 9), Kept::Saved);
    assert_eq!(s.next(all(), at(70)), Some((3, 7)));
    // a request came: broken off, so it is still to be done, after the next quiet minute
    s.note((3, 7), Kept::Stopped);
    s.request(at(71));
    assert_eq!(s.next(all(), at(130)), None);
    assert_eq!(s.next(all(), at(131)), Some((3, 7)));
    // a failed one is not tried over and over
    s.note((3, 7), Kept::Failed);
    assert_eq!(s.next(all(), at(131)), Some((0, 5)));
    s.note((0, 5), Kept::Nothing);
    assert_eq!(s.next(all(), at(9999)), None, "each once");
    // all copies were removed: each once more
    let mut again = IdleSaves { done: s.done.clone(), ..IdleSaves::new(Some(Duration::from_secs(60)), t0) };
    again.forget();
    assert_eq!(again.next(all(), at(9999)), Some((2, 9)));
    // used again, or another conversation in the seat
    assert_eq!(s.next(seats(&[(0, 5), (2, 9), (3, 12)]), at(9999)), Some((3, 12)));
    assert_eq!(s.next(seats(&[]), at(9999)), None);
    assert_eq!(IdleSaves::new(None, t0).next(all(), at(9999)), None, "off");
}

#[cfg(feature = "cuda")]
#[test]
fn persisted_state_is_rejected_when_q6_numerics_ident_changes() {
    let t = Tmp::new();
    let cfg = crate::model::Config {
        vocab: 1024,
        dim: 256,
        inter: 512,
        n_layers: 4,
        n_heads: 4,
        head_dim: 64,
        rope_dim: 32,
        q_lora: 0,
        o_lora: 0,
        o_groups: 0,
        n_experts: 8,
        top_k: 2,
        window: 64,
        idx_heads: 2,
        idx_dim: 32,
        idx_topk: 16,
        cand_layer: 1,
        cand_blocks: 4,
        cand_block: 16,
        hc: 4,
        sinkhorn_iters: 2,
        hc_eps: 1e-6,
        eps: 1e-6,
        swiglu_limit: 0.0,
        route_scale: 1.0,
        rope_theta: 10000.0,
        compress_rope_theta: 10000.0,
        rope_factor: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        original_seq_len: 4096,
        compress_ratios: vec![0; 4],
        kv_sources: vec![0, 1, 2, 3],
        index_sources: vec![0, 1, 2, 3],
        engram_layers: vec![1],
        engram_rows: vec![128],
        engram_heads: 2,
        engram_dim: 64,
        engram_ngram: 2,
        engram_pad: 0,
        engram_token_map: vec![0; 1024],
        engram_primes: vec![],
        engram_multipliers: vec![],
        dspark_targets: vec![],
        expert_rot: vec![false; 4],
    };
    let gpus = [(0, false, (2, 1))];
    let ctx_for = |q6_fast, q6_exact, fuse2| {
        let ident = crate::gpumodel::format_numerics_ident(&gpus, q6_fast, q6_exact, fuse2);
        crate::server::session_cache::CacheContextFingerprint::build(
            Path::new("/nonexistent/test-model.gguf"),
            None,
            None,
            &cfg,
            true,
            &ident,
        )
        .describe()
    };

    let ctx_default = ctx_for(true, false, true);
    let ctx_exact = ctx_for(true, true, true);
    let ctx_sep = ctx_for(true, false, false);
    let ctx_legacy = ctx_for(false, false, true);

    {
        let mut p = open(&t.0, &ctx_default);
        save(&mut p, &toks(120, 7), 400).unwrap();
    }

    // Reopening under any other Q6 mode must reject the persisted conversation (different build/numerics hash).
    for (label, other_ctx) in [("DSX_Q6_EXACT=1", &ctx_exact), ("DSX_FUSE2=0", &ctx_sep), ("DSX_Q6_FAST=0", &ctx_legacy)] {
        assert_ne!(&ctx_default, other_ctx, "{label} must change state_ctx");
        let p = open(&t.0, other_ctx);
        assert!(p.entries().is_empty(), "chatpool must reject persisted state when {label} changes");
    }

    // Reopening with the original Q6 mode still loads it cleanly.
    let p = open(&t.0, &ctx_default);
    assert_eq!(p.entries().len(), 1);
}

mod rewind;
