//! Real pool I/O and policy, with deterministic host bytes in place of device snapshots.
use super::*;
use crate::server::turns_policy::parked_cover;

type Checkpoint = (usize, Vec<u8>, Vec<f32>);

fn checkpoint(tokens: &[u32], pos: usize) -> Checkpoint {
    let mut state = (pos as u64).to_le_bytes().to_vec();
    state.extend_from_slice(&token_hash(&tokens[..pos]).to_le_bytes());
    (pos, state, vec![pos as f32, -0.0, f32::MIN_POSITIVE])
}

fn load(bytes: &[u8], snap: &mut Vec<u8>) -> Result<usize> {
    ensure!(bytes.len() == 16, "short snapshot");
    snap.clear();
    snap.extend_from_slice(bytes);
    Ok(u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize)
}

fn park(p: &mut ChatPool, tokens: &[u32], points: &[Checkpoint]) -> ConvId {
    let full = checkpoint(tokens, tokens.len());
    let images: Vec<_> = std::iter::once(&full).chain(points)
        .map(|(pos, state, lg)| Image { pos: *pos, payload: state, logits: Some(lg) }).collect();
    let w = p.write(&images, &|| false).unwrap().unwrap();
    let id = w.id;
    p.publish(w, tokens.to_vec()).unwrap();
    assert!(p.settle(None));
    id
}

fn unpark(p: &mut ChatPool, key: &[u32], want: usize) -> Vec<Checkpoint> {
    let mut e = p.take(0);
    let (point, n) = parked_cover(key, 16, &e.tokens, e.complete(), e.points.iter().map(|q| q.pos)).unwrap();
    assert_eq!(n, want);
    assert_eq!(&e.tokens[..n], &key[..n]);
    let full = p.read(&e, None).unwrap();
    let selected = point.map(|k| p.read_checkpoint(&e, k, 3).unwrap());
    let live = selected.as_ref().unwrap_or(&full);
    let (_, state, logits) = checkpoint(key, n);
    assert_eq!(live.payload(), state);
    assert_eq!(logit_bytes(live.logits.as_deref()), logit_bytes(Some(&logits)));
    let mut free = vec![vec![]; 10];
    let points = p.restore_checkpoints(&mut e, n, selected, 3, &mut free, load);
    assert_eq!(free.len() + points.len(), 10);
    for (pos, state, logits) in &points {
        let (_, expected, values) = checkpoint(key, *pos);
        assert_eq!(state, &expected);
        assert_eq!(logit_bytes(Some(logits)), logit_bytes(Some(&values)));
    }
    p.loaded(e);
    points
}

fn positions(points: &[Checkpoint]) -> Vec<usize> {
    points.iter().map(|q| q.0).collect()
}

#[test]
fn conv5_125k_grow_replace_restart_and_edit_twice() {
    let dir = Tmp::new();
    let mut p = open(&dir.0, CTX);
    let mut key = toks(130_000, 5);
    let initial = [10_022, 80_000, 115_000].map(|n| checkpoint(&key, n));
    park(&mut p, &key[..125_114], &initial);
    let mut seat = unpark(&mut p, &key, 125_114);
    assert_eq!(seat, initial);
    // Another prompt boundary, then decode. Only the seat's points go into the replacement.
    seat.push(checkpoint(&key, 126_000));
    let id = park(&mut p, &key, &seat);
    assert_eq!(p.entries().len(), 1);
    assert_eq!(dir.names(), [id.part(0), id.part(1), id.part(2), id.part(3), id.part(4), id.index()]);
    drop(p);

    let mut p = open(&dir.0, CTX);
    // The soak's 125,154-token prompt diverged after 125,126 shared tokens.
    let mut soak = key[..125_154].to_vec();
    soak[125_126] ^= 1;
    assert_eq!(unpark(&mut p, &soak, 115_000), initial);
    key[120_000] ^= 1;
    let mut branch = unpark(&mut p, &key, 115_000);
    assert_eq!(branch, initial);
    assert_eq!(p.entries()[0].points.len(), 4, "original branch still usable");
    branch.push(checkpoint(&key, 121_000));
    park(&mut p, &key, &branch);
    assert_eq!(p.entries().len(), 2);
    drop(p);

    let p = open(&dir.0, CTX);
    let edited = p.entries().iter().find(|e| e.tokens == key).unwrap();
    assert_eq!(edited.points.iter().map(|q| q.pos).collect::<Vec<_>>(), [10_022, 80_000, 115_000, 121_000]);
    key[122_000] ^= 1;
    assert_eq!(parked_cover(&key, 16, &edited.tokens, true, edited.points.iter().map(|q| q.pos)), Some((Some(3), 121_000)));
}

#[test]
fn partial_restore_keeps_selected_and_older_only_across_growth() {
    let dir = Tmp::new();
    let mut key = toks(130_000, 6);
    let mut seat = vec![];
    for (n, next) in [(10_000, 10_000), (60_000, 60_000), (125_000, 75_000), (130_000, 125_000)] {
        let mut p = open(&dir.0, CTX);
        if !seat.is_empty() {
            let old = p.entries()[0].tokens.len();
            let restored = unpark(&mut p, &key, old);
            assert_eq!(restored, seat);
            seat = restored;
        }
        seat.push(checkpoint(&key, next));
        park(&mut p, &key[..n], &seat);
        assert_eq!(p.entries().len(), 1);
    }
    let mut p = open(&dir.0, CTX);
    key[75_000] ^= 1;
    assert_eq!(positions(&unpark(&mut p, &key, 75_000)), [10_000, 60_000, 75_000]);
}

#[test]
fn damaged_points_and_failed_loads_do_not_leak_or_displace_good_points() {
    let dir = Tmp::new();
    let mut p = open(&dir.0, CTX);
    let key = toks(100, 7);
    let mut points = [10, 20, 30, 40, 50, 60, 70, 80, 90].map(|n| checkpoint(&key, n));
    points[3].1[0] = 41; // valid outer checksum, wrong embedded position
    points[4].2[1] = f32::NAN;
    points[5].2.pop();
    points[6].1.truncate(3); // decoder rejects a short inner payload
    let id = park(&mut p, &key, &points);
    std::fs::remove_file(dir.0.join(id.part(8))).unwrap();
    std::fs::write(dir.0.join(id.part(9)), b"DSX").unwrap();
    assert_eq!(positions(&unpark(&mut p, &key, 100)), [10, 20, 30]);
    assert!(p.settle(None));
    assert_eq!(dir.names(), [id.part(0), id.part(1), id.part(2), id.part(3), id.part(7), id.index()]);
    drop(p);
    let mut p = open(&dir.0, CTX);
    assert_eq!(positions(&unpark(&mut p, &key, 100)), [10, 20, 30]);
}

#[test]
fn newest_first_under_policy_and_buffer_limits() {
    let dir = Tmp::new();
    let mut p = open(&dir.0, CTX);
    let key = toks(100, 8);
    park(&mut p, &key, &[10, 20, 30, 40, 50].map(|n| checkpoint(&key, n)));
    assert_eq!(positions(&unpark(&mut p, &key, 100)), [20, 30, 40, 50]);
    let mut e = p.take(0);
    let mut free = vec![vec![]; 2];
    assert!(matches!(p.read_checkpoint(&e, usize::MAX, 3), Err(ReadFail::Bad(_))));
    let kept = p.restore_checkpoints(&mut e, 45, None, 3, &mut free, load);
    assert_eq!(positions(&kept), [30, 40]);
    assert!(p.restore_checkpoints(&mut e, 45, None, 3, &mut free, load).is_empty());
    for (pos, part) in [(0, 2), (10, 2), (9, 2), (20, 1), (101, 2)] {
        let mut invalid = e.clone();
        invalid.points[1].pos = pos;
        invalid.points[1].part = part;
        assert!(Entry::decode(&invalid.encode(CTX), CTX).is_err());
    }
    p.loaded(e);
}

#[test]
fn original_v2_files_only_load_in_fallback() {
    // Frozen output of 1aa7cbd write_state + Entry::encode, with one-byte stand-in states.
    let dir = Tmp::new();
    let id = ConvId { build: 0x76c2b23e5d2a2cc8, nonce: 7, id: 1 };
    let put = |name: String, hex: &str| {
        let bytes: Vec<_> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
        std::fs::write(dir.0.join(name), bytes).unwrap();
    };
    put(id.part(0), "44535846494c4532070000000000000001000000000000000000000000000000010000000000000001000000000000003c119739\
        0f48cf610300004040");
    put(id.part(1), "44535846494c453207000000000000000100000000000000010000000000000001000000000000000100000000000000bd356b2c\
        5fe1066b0200000040");
    put(id.index(), "44535843494458320d000000000000006d6f64656c3a613b6578653a62c82c2a5d3eb2c276070000000000000001000000000000\
        00010000000000000000000000000000000200000000000000000000000000000003000000000000003d000000000000003c1197\
        390f48cf610100000000000000010000000000000002000000000000003d00000000000000bd356b2c5fe1066b01000000000000\
        00030000000000000001000000020000000300000032613257a8acd07a");
    if layout().packed() {
        assert!(matches!(read_state(&dir.0.join(id.part(0)), [7, 1, 0]), Err(ReadFail::Bad(m)) if m.contains("version")));
        assert!(open(&dir.0, CTX).entries().is_empty());
        return;
    }
    let mut p = open(&dir.0, CTX);
    let mut e = p.take(0);
    assert_eq!(e.tokens, [1, 2, 3]);
    assert_eq!(p.read(&e, None).unwrap().payload(), &[3]);
    let kept = p.restore_checkpoints(&mut e, 3, None, 1, &mut vec![0u8], |b, s| {
        *s = b[0];
        Ok(*s as usize)
    });
    assert_eq!(kept, [(2, 2, vec![2.0])]);
    p.loaded(e);
}

#[test]
fn cache_rows_and_incompatible_magic() {
    let dir = Tmp::new();
    let mut p = open(&dir.0, CTX);
    let key = toks(125_114, 9);
    let stride = layout().stride(512, 16) + layout().stride(128, 32);
    // Full append-only cache for all four sources. Checkpoints keep only
    // counters and fixed state, including after an edit and a restart.
    let rows = key.len() + 3 * (key.len() / 2);
    let payload: Vec<u8> = (0..rows * stride).map(|i| (i ^ (i >> 13)) as u8).collect();
    let (pos, snap, lg) = checkpoint(&key, 10_022);
    let images = [
        Image { pos: key.len(), payload: &payload, logits: Some(&lg) },
        Image { pos, payload: &snap, logits: Some(&lg) },
    ];
    let w = p.write(&images, &|| false).unwrap().unwrap();
    let id = w.id;
    p.publish(w, key.clone()).unwrap();
    assert!(p.settle(None));
    drop(p);
    let mut p = open(&dir.0, CTX);
    let e = &p.entries()[0];
    assert_eq!(p.read(e, None).unwrap().payload(), payload);
    let mut edit = key;
    edit[pos] ^= 1;
    assert_eq!(positions(&unpark(&mut p, &edit, pos)), [pos]);
    let mut index = std::fs::read(dir.0.join(id.index())).unwrap();
    assert_eq!(&index[..8], layout().index_magic());
    index[7] ^= 1;
    assert!(Entry::decode(&index, CTX).err().unwrap().to_string().contains("version"));
    let path = dir.0.join(id.part(1));
    let mut file = std::fs::read(&path).unwrap();
    assert_eq!(&file[..8], layout().file_magic());
    file[7] ^= 1;
    std::fs::write(&path, file).unwrap();
    assert!(matches!(read_state(&path, [id.nonce, id.id, 1]), Err(ReadFail::Bad(m)) if m.contains("version")));
}
