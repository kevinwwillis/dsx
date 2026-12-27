#!/bin/bash
# GPU tests of growing conversation seats (--turn-grow). Needs both GPUs and the RAM of a
# full load to itself: stop the live server yourself first. This script never stops, starts or asks any other server; it
# refuses to run when the GPUs or the RAM are taken. It starts its own server on its own port, with its own cache and
# state folders inside the results folder, and stops only that process, also when it fails or is interrupted.
#
#   bench/growing-seats-gpu-tests.sh --server BIN --model GGUF --rank JSON --out NEW_FOLDER \
#       --main-gb GB --aux-gb GB --arena-gb GB [--port 8199] [--ctx 262144] [--tests "same grow resume eight return timing"] \
#       [-- more server options, e.g. --defer-rank 3]
#
# BIN is a release build of this branch (dsx-server). CPU pinning and other DSX_* settings are taken from the caller's
# environment, except DSX_STATE_DIR, DSX_TIER (on only in "eight") and (in "same") DSX_ADAPT. Results: RESULT.txt (one PASS / FAIL / NOTE a
# line), <run>/server.out, server.err, gpu.csv (memory once a second), <run>/<request>.json (text, usage, time of every
# token). Exit code: 0 all passed, 1 to 100 the number of FAIL lines, 120 refused to start (nothing was run), 121 stopped
# half-way because the GPUs, the RAM or the settings no longer allow a load, 130 interrupted.
#
# A test that did not reach what it is for FAILS: no silent pass. One --main-gb serves all of them (7.5 on a 24 GB card
# is fine); "eight" sets --turn-reserve-mib from the memory that is free after a load, so that pieces and waits are certain.
#
#   same    four fixed greedy questions with the option off and on, placement pinned (--main-gb, --aux-gb, --arena-gb,
#           DSX_ADAPT=0, DSX_TIER=0). When are equal answers expected? Only when the same experts sit on each device in
#           both runs: an expert computes slightly differently on a GPU and on the CPU, and a near tie between two tokens
#           then falls the other way. The store's padding depends on its piece size, so "on" uses --turn-piece-mib
#           $PIECE_SAME (984, the chunk size of a 262144-token seat with the option off; for another --ctx take the size
#           from the "expert store in N chunks of" line). The script compares the "experts resident" lines and checks that no
#           piece moved; if either differs the two are not comparable and the test FAILS. Each question gets a fresh load:
#           with the option off a second conversation takes an expert chunk and moves experts. Question 1 runs twice with
#           the option off, to show whether a repeat is equal at all.
#   grow    one conversation read in several prompt chunks and continued over many growth steps (--turn-grow-tokens
#           2048, so writing crosses steps too); a code word from its first lines is asked for at each length: rows written
#           before a seat grew must still be read right after.
#   resume  one conversation parked in the middle of its prompt and again in the middle of writing (DSX_SEAT_TEST_PARK: as
#           if memory had run out, but no expert moves), against the same one undisturbed: the text must be equal.
#   eight   eight conversations at once with --parallel 8, two rounds, with pieces given and taken back. Then "forced": a
#           store that gives the least it may (--turn-store-floor 1) and a reserve as large as what is free, so eight equal
#           conversations cannot all sit and some must wait on disk; one of them is an image; then eight more, of which a
#           waiting one is cancelled.
#   return  a conversation that idles, gives its seat up and comes back; an edited last question (rewind); a second
#           conversation sharing a long prompt start; that start saved by a server without the option, loaded with it.
#   timing  time of the driver's map calls (DSX_SEAT_LOG_ALL=1) while another conversation writes, and the gaps between
#           that conversation's tokens.
#
# After each run with the option, once all conversations have ended and idled, the memory must be back: free GPU memory, the
# server's own ledger (DSX_MEMLEDGER) and nvidia-smi's numbers as they were after a small warm-up request. (Not as after the
# load: what the driver sets up once, at the first prompt, is no leak.) The events of the warm-up count for no test.
# bench/test_growing_seats_gpu_tests.py checks this comparison on made-up logs, without a GPU.
set -u

SERVER='' MODEL='' RANK='' OUT='' MAIN_GB='' AUX_GB='' ARENA_GB='' PORT=8199 CTX=262144 TESTS="same grow resume eight return timing"
PIECE_SAME=${PIECE_SAME:-984}
FREE_GPU_MIB=${FREE_GPU_MIB:-20000}   # each GPU must have this much free before a load
START_S=${START_S:-900}               # longest wait for a load
usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 120; }
while [ $# -gt 0 ]; do
  case $1 in
    --server) SERVER=${2:?}; shift 2;;
    --model) MODEL=${2:?}; shift 2;;
    --rank) RANK=${2:?}; shift 2;;
    --out) OUT=${2:?}; shift 2;;
    --main-gb) MAIN_GB=${2:?}; shift 2;;
    --aux-gb) AUX_GB=${2:?}; shift 2;;
    --arena-gb) ARENA_GB=${2:?}; shift 2;;
    --port) PORT=${2:?}; shift 2;;
    --ctx) CTX=${2:?}; shift 2;;
    --tests) TESTS=${2:?}; shift 2;;
    --) shift; break;;
    *) usage;;
  esac
done
MORE=("$@")
[ -n "$SERVER" ] && [ -n "$MODEL" ] && [ -n "$RANK" ] && [ -n "$OUT" ] && [ -n "$MAIN_GB" ] && [ -n "$AUX_GB" ] && [ -n "$ARENA_GB" ] || usage
die() { echo "growing-seats-gpu-tests: $*" >&2; exit 120; }
for f in "$SERVER" "$MODEL" "$RANK"; do [ -f "$f" ] || die "no such file: $f"; done
case $PORT in 8090|8091) die "port $PORT belongs to the live servers";; esac
[ -z "$(ss -Hltn "sport = :$PORT")" ] || die "port $PORT is in use"
"$SERVER" --help 2>/dev/null | grep -q -- --turn-grow || die "$SERVER has no --turn-grow"
for t in $TESTS; do case $t in same|grow|resume|eight|return|timing) ;; *) die "unknown test $t";; esac; done
[ ! -e "$OUT" ] || die "$OUT exists; give a new folder"
OUT=$(realpath -m "$OUT")
case $OUT/ in "$HOME"/.cache/*|"$HOME"/.local/*|"$HOME"/.config/*|*/models/dsx/*|*/dsx-pc/*) die "$OUT is a live folder";; esac
mkdir -p "$OUT" || die "cannot create $OUT"
RESULT=$OUT/RESULT.txt
say() { echo "$(date '+%-I:%M:%S %p') $*" | tee -a "$RESULT"; }

PID='' SAMPLER='' LOADS=0
stop() { # our own server only
  if [ -n "$SAMPLER" ]; then kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null; SAMPLER=; fi
  [ -n "$PID" ] || return 0
  kill -TERM "$PID" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -KILL "$PID" 2>/dev/null
  wait "$PID" 2>/dev/null
  PID=
}
trap stop EXIT
trap 'exit 130' INT TERM

halt() { say "FAIL $*"; [ "$LOADS" -eq 0 ] && exit 120; exit 121; }
room() { # nothing else may hold the GPUs or the RAM
  local f avail
  for _ in $(seq 30); do # the driver frees a stopped server's memory a little later
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | head -1)
    [ "${f:-0}" -ge "$FREE_GPU_MIB" ] && break
    sleep 1
  done
  [ "${f:-0}" -ge "$FREE_GPU_MIB" ] || halt "a GPU has only ${f:-?} MiB free ($FREE_GPU_MIB wanted): stop what uses it, then run this again"
  avail=$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)
  awk -v a="$avail" -v n="$ARENA_GB" 'BEGIN{exit !(a >= n*0.932 + 8)}' || halt "only $avail GiB of RAM available for an arena of $ARENA_GB GB plus 8"
}

# load NAME CACHE ENV... -- SERVER_OPTIONS...
load() {
  local name=$1 cache=$2; shift 2
  local -a envs=()
  while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  room
  R=$OUT/$name; mkdir -p "$R" "$OUT/cache/$cache" "$OUT/state/$name"
  say "load $name: ${envs[*]} $*"
  # the server goes first if RAM runs short
  choom -n 900 -- env NO_COLOR=1 RUST_LOG=info DSX_TIER=0 DSX_STATE_DIR="$OUT/state/$name" DSX_MEMLEDGER="$R/ledger" XDG_CACHE_HOME="$OUT/cache/$cache" XDG_STATE_HOME="$OUT/state/$name" "${envs[@]}" \
    "$SERVER" --model "$MODEL" --rank "$RANK" --ctx "$CTX" --main-gb "$MAIN_GB" --aux-gb "$AUX_GB" --arena-gb "$ARENA_GB" \
    --prefix-anchor-tokens 4096 --host 127.0.0.1 --port "$PORT" ${MORE[@]+"${MORE[@]}"} "$@" > "$R/server.out" 2> "$R/server.err" &
  PID=$!
  nvidia-smi --query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu --format=csv -l 1 > "$R/gpu.csv" 2>/dev/null &
  SAMPLER=$!
  for _ in $(seq "$START_S"); do
    curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" > /dev/null && { LOADS=$((LOADS + 1)); return 0; }
    kill -0 "$PID" 2>/dev/null || { say "FAIL $name: the server exited while loading: $(tail -n 2 "$R/server.err" | tr '\n' ' ')"; PID=; stop; return 1; }
    sleep 1
  done
  say "FAIL $name: not ready after $START_S s"; stop; return 1
}
# unload NAME: the server must still be alive, without row faults, failed requests or GPU faults
unload() {
  local bad
  if kill -0 "$PID" 2>/dev/null; then say "PASS $1: the server is still up"; else say "FAIL $1: the server died"; fi
  bad=$(cat "$R/server.out" "$R/server.err" | grep -E "row-check-failed|engine step failed|start failed|request failed|panicked|gpu-memory-exhausted|seat-memory-error|seat-memory-gave-up|read-again|unpark-failed|park-failed|CUDA_ERROR|[Ii]llegal (memory access|instruction|address)|ILLEGAL_ADDRESS|unspecified launch failure|[Mm]isaligned address|invalid program counter|GPU context is lost" | head -5)
  if [ -z "$bad" ]; then say "PASS $1: no row fault, no GPU fault, no failed request, no state lost"; else say "FAIL $1: $bad"; fi
  grep -hE "growing-seats|expert store in|experts resident" "$R/server.out" "$R/server.err" | while IFS= read -r l; do say "NOTE $1: $l"; done
  stop
}
# (GPU errors the kernel saw; needs no rights where the journal is readable)
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
xid() { journalctl -k --since "$SINCE" 2>/dev/null | grep -i "NVRM: Xid" | head -3; }
# free GPU memory after a load with growing seats and the standard pieces, MiB, from a run of this script (a load of its
# own when there was none)
free_after_load() {
  local n b
  for n in grow resume-plain return timing probe; do
    b=$(grep -h 'action="growing-seats"' "$OUT/$n/server.out" 2>/dev/null | grep -oE ' free_bytes=[0-9]+' | head -1 | cut -d= -f2)
    [ -n "$b" ] && { echo $((b / 1048576)); return; }
  done
}
client() { python3 -I "$OUT/client.py" "$PORT" "$R" "$RESULT" "$@" || say "FAIL $1: the test client ended with exit code $?"; }  # a crash is no pass

cat > "$OUT/client.py" <<'EOF'
import base64, http.client, json, re, socket, statistics, struct, sys, threading, time, zlib

PORT, RUN, RESULT = int(sys.argv[1]), sys.argv[2], sys.argv[3]
lock = threading.Lock()
socks = {}  # of the requests in flight, to cut one off


def say(kind, text):
    line = time.strftime("%I:%M:%S %p ").lstrip("0") + kind + " " + text
    with lock, open(RESULT, "a") as f:
        f.write(line + "\n")
        print(line, flush=True)


def check(ok, text):
    say("PASS" if ok else "FAIL", text)
    return ok


def ask(name, messages, max_tokens=200):
    """One streamed greedy request. Returns and stores text, usage, error and the time of every token."""
    r = {"name": name, "text": "", "usage": {}, "error": None, "finish": None, "start": time.time(), "times": []}
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
        c.connect()
        socks[name] = c.sock
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
        a = c.getresponse()
        if a.status != 200:
            raise RuntimeError(f"HTTP {a.status}: {a.read(400)!r}")
        for raw in a:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("error"):
                raise RuntimeError(str(d["error"]))
            r["usage"] = d.get("usage") or r["usage"]
            for ch in d.get("choices", []):
                t = (ch.get("delta") or {}).get("content") or ""
                if t:
                    r["text"] += t
                    r["times"].append(time.time())
                r["finish"] = ch.get("finish_reason") or r["finish"]
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"
    r["cached"] = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    json.dump(r, open(f"{RUN}/{name}.json", "w"), indent=1)
    return r


def fine(r):
    return check(r["error"] is None and r["finish"] in ("stop", "length"), f"{r['name']}: answered ({r['usage'].get('prompt_tokens')} prompt tokens, {r['cached']} cached, {r['usage'].get('completion_tokens')} written, finish {r['finish']}, error {r['error']})")


THINGS = ["lamps", "ropes", "bolts", "maps", "jars", "gears", "tiles", "flasks"]


def records(tag, first, n):
    """n made-up lines of roughly 15 tokens, different for every tag."""
    return "\n".join(f"Record {tag}-{i}: crate {(i * 7919 + len(tag) * 31) % 9973} holds {(i * 37) % 89} {THINGS[(i * 5 + ord(tag[0])) % 8]}." for i in range(first, first + n))


def opening(tag, code, n):
    return [{"role": "user", "content": f"The code word of store {tag} is {code}. Keep it in mind.\n" + records(tag, 0, n) + f"\nWhat is the code word of store {tag}? Answer with the word only."}]


SKIP = 0  # events up to the end of the warm-up
WARM = None  # the memory after it


def logs():
    """The server's own events after the warm-up: [{action, field: value}]"""
    return events()[SKIP:]


def events():
    out = []
    for line in open(f"{RUN}/server.out", errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        m = re.search(r'action="([^"]+)"', line)
        if m:
            e = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)(?=\s|$)", line)}
            e["action"], e["line"] = m.group(1), line
            out.append(e)
    return out


def count(action):
    return sum(e["action"] == action for e in logs())


def at_rest():
    """All conversations ended: wait until the seats are empty. The memory then, None when they do not get there."""
    for _ in range(180):
        ev = [e for e in logs() if e["action"] != "parked-dropped"]
        if ev and ev[-1]["action"] == "seats-at-rest":
            break
        time.sleep(1)
    else:
        check(False, f"the seats did not come to rest within 180 s; last event: {ev[-1]['line'][:200] if ev else None}")
        return None
    time.sleep(8)  # nvidia-smi's last samples are all from now on
    rows = [r.split(", ") for r in open(f"{RUN}/gpu.csv").read().splitlines()][1:][-13:-1]  # (the last may be half written)
    gpus = {g: statistics.median(int(r[2].split()[0]) for r in rows if len(r) == 5 and r[1] == g) for g in sorted({r[1] for r in rows if len(r) == 5})}
    e = ev[-1]
    return {"free": e["free_bytes"], "ledger": e["ledger_bytes"], "out": e["store_pieces_total"] - e["store_pieces"], "gpus": gpus}


def warm(image=False):
    """One small request, so that everything set up once is there (with `image` the picture encoder's too); then the memory
    at rest, for `rest` to compare with."""
    global SKIP, WARM
    text = records("warm", 0, 100) + "\nAnswer with the word yes."  # roughly 1,500 tokens
    r = ask("warm-up", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture()}}, {"type": "text", "text": text}] if image else text}], 10)
    fine(r)
    WARM = at_rest()
    SKIP = len(events())


def rest():
    """All conversations ended: compare the memory with the one after the warm-up."""
    a, b = WARM, at_rest()
    if a is None or b is None:
        return check(False, "the memory before and after cannot be compared")
    piece = next(e for e in events() if e["action"] == "growing-seats")["piece_bytes"]
    out = (b["out"] - a["out"]) * piece  # pieces given up since then are free memory
    check(a["free"] + out - b["free"] <= 64 << 20, f"free GPU memory is back: {a['free'] / 1e6:.0f} MB after the warm-up, {b['free'] / 1e6:.0f} MB at rest with {out / 1e6:.0f} MB more of store pieces out")
    check(a["ledger"] > 0 and abs(a["ledger"] - out - b["ledger"]) <= 1 << 20, f"the server's ledger is back: {a['ledger'] / 1e6:.1f} MB after the warm-up, {b['ledger'] / 1e6:.1f} MB at rest")
    check(len(a["gpus"]) > 0 and a["gpus"].keys() == b["gpus"].keys(), f"nvidia-smi was read for the same GPUs ({len(a['gpus'])}, {len(b['gpus'])})")
    for g in a["gpus"].keys() & b["gpus"].keys():
        # (pieces the store took back since the warm-up are used memory)
        check(b["gpus"][g] - a["gpus"][g] <= 100 + max(0, -out) / (1 << 20), f"nvidia-smi, GPU {g}: {a['gpus'][g]:.0f} MiB used after the warm-up, {b['gpus'][g]:.0f} MiB at rest")


def seats():
    ev = logs()
    pieces = [e["store_pieces"] for e in ev if "store_pieces" in e and e["action"].startswith("store-")]
    n = {a: sum(e["action"] == a for e in ev) for a in ("seat-opened", "seat-grew", "store-gave-piece", "store-took-piece", "idle-parked-for-room", "parked-for-memory", "waits-for-seat", "seated-again", "seated", "slot-released", "turn-over", "still-waiting", "map-refused", "seat-refused", "reserve-used")}
    free = [e["free_bytes"] for e in ev if "free_bytes" in e]
    say("NOTE", "events " + ", ".join(f"{k} {v}" for k, v in n.items()) + (f"; store pieces {min(pieces)} to {max(pieces)}" if pieces else "") + (f"; least free GPU memory seen {min(free) / 1e6:.0f} MB" if free else ""))
    return n


QUESTIONS = ["Explain in four sentences what a git rebase does and when to avoid it.",
             "Write a Python function that returns the median of a list of numbers, with one test.",
             "Give three checks to run before deleting a folder on a shared server.",
             "A train leaves at 2:40 PM and arrives at 5:15 PM. How long is the trip? Show the steps."]


def t_question():
    k = int(sys.argv[5])
    fine(ask(f"q{k}", [{"role": "user", "content": records("same", 0, 300) + "\n\n" + QUESTIONS[k - 1]}], 300))


def t_grow():
    warm()
    code = "marigold"
    talk = opening("grow", code, 600)  # roughly 9,000 tokens: several prompt chunks
    at, last = 600, 0
    for turn, n in enumerate([600, 1200, 2400, 0], 1):
        r = ask(f"turn{turn}", talk, 60)
        fine(r)
        check(code in r["text"].lower(), f"turn{turn}: the code word from the first line comes back: {r['text'][:60]!r}")
        if turn > 1:
            check(r["cached"] > 0.9 * last, f"turn{turn}: goes on from the conversation's own state ({r['cached']} of {r['usage'].get('prompt_tokens')} tokens cached)")
        last = r["usage"].get("prompt_tokens", 0)
        talk.append({"role": "assistant", "content": r["text"]})
        if n:
            talk.append({"role": "user", "content": records("grow", at, n) + "\nWhat is the code word of store grow? Answer with the word only."})
            at += n
    grown = [e["tokens"] for e in logs() if e["action"] == "seat-grew"]
    talk.append({"role": "user", "content": "Write a story of at least 2500 words about a lighthouse, then end with the code word of store grow."})
    r = ask("write", talk, 4500)
    fine(r)
    grown2 = [e["tokens"] for e in logs() if e["action"] == "seat-grew"][len(grown):]
    check(len(grown) >= 5, f"the seat grew {len(grown)} times while reading (to {max(grown, default=0)} tokens)")
    written = r["usage"].get("completion_tokens", 0)
    check(len(grown2) >= written // 2048 and len(grown2) > 0 and written > 2048, f"the seat grew {len(grown2)} times around {written} written tokens")
    seats()
    rest()


def together(asks, stagger=0.0):
    """[(name, messages, max_tokens)] at once, in this order; their results."""
    res = [None] * len(asks)

    def one(i):
        res[i] = ask(*asks[i])

    th = [threading.Thread(target=one, args=(i,)) for i in range(len(asks))]
    for t in th:
        t.start()
        time.sleep(stagger)
    return th, res


CODES = ["amber", "birch", "cobalt", "dahlia", "ember", "fennel", "garnet", "hazel"]


def t_eight():
    warm()
    sizes = [300, 2000, 900, 2600, 1500, 600, 3200, 1200]  # roughly 5,000 to 50,000 tokens
    talks = [opening(c, c.upper(), n) for c, n in zip(CODES, sizes)]
    for rnd in (1, 2):
        t0 = time.time()
        th, res = together([(f"round{rnd}-{c}", t, 700) for c, t in zip(CODES, talks)])
        for t in th:
            t.join()
        for i, r in enumerate(res):
            fine(r)
            check(CODES[i] in r["text"].lower(), f"{r['name']}: its own code word comes back: {r['text'][:60]!r}")
            talks[i] += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": records(CODES[i], 5000, 700) + f"\nRepeat the code word of store {CODES[i]}, then write 400 words about it."}]
        say("NOTE", f"round {rnd}: {time.time() - t0:.0f} s for {sum(r['usage'].get('prompt_tokens', 0) for r in res)} prompt and {sum(r['usage'].get('completion_tokens', 0) for r in res)} written tokens")
    n = seats()
    check(n["store-gave-piece"] > 0, f"the store gave pieces to the conversations ({n['store-gave-piece']})")
    rest()
    ev = [e for e in logs() if e["action"].startswith("store-")]
    # (with the reserve this test sets, what the driver set up at the first prompt can cost a piece for good)
    want = ev[-1]["store_pieces_total"] - (WARM or {"out": 0})["out"] if ev else None
    check(count("store-took-piece") > 0 and ev[-1]["store_pieces"] >= want, f"the expert store has its pieces back ({ev[-1]['store_pieces'] if ev else None}; {want} after the warm-up)")


def picture():
    """A 1024 x 1024 PNG, its left half red and its right half blue."""
    row = b"\0" + b"\xe0\x10\x10" * 512 + b"\x10\x10\xe0" * 512
    part = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    png = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 1024, 1024, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(row * 1024)) + part(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def t_forced():
    warm(image=True)
    # equal sizes (roughly 30,000 tokens): they grow side by side, so none is done before memory runs out
    asks = [(f"forced-{c}", opening(c, c.upper(), 2000), 300) for c in CODES[:7]]
    th, res = together(asks, 0.3)
    while th[0].is_alive() and count("parked-for-memory") + count("waits-for-seat") == 0:
        time.sleep(0.5)
    check(th[0].is_alive() or count("parked-for-memory") > 0, "the seats were full while the others still ran")
    img = ask("forced-image", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture()}}, {"type": "text", "text": "Which color is the left half of this picture? Answer with the color only."}]}], 30)
    for t in th:
        t.join()
    fine(img)
    check("red" in img["text"].lower(), f"the image sent while the seats were full was seen right: {img['text'][:60]!r}")
    for c, r in zip(CODES, res):
        fine(r)
        check(c in r["text"].lower(), f"{r['name']}: its own code word comes back: {r['text'][:60]!r}")
    n = seats()
    check(n["parked-for-memory"] > 0, f"running conversations had to wait on disk ({n['parked-for-memory']})")
    check(n["seated-again"] > 0, f"and went on from there ({n['seated-again']})")
    # cancel: eight new ones; the first that has to wait is cut off
    before = logs()
    base = max(e["seq"] for e in before if "seq" in e)
    names = [f"cancel-{k}" for k in range(8)]
    th, res = together([(nm, opening(f"{nm}x", c.upper(), 2000), 300) for nm, c in zip(names, CODES)], 0.5)
    cut = None
    while cut is None and any(t.is_alive() for t in th):
        time.sleep(0.2)
        cut = next((e["seq"] for e in logs()[len(before):] if e["action"] in ("parked-for-memory", "waits-for-seat") and e.get("seq", 0) > base), None)
    if not check(cut is not None, "one of eight more conversations had to wait"):
        return
    k = cut - base - 1  # sequence numbers follow the order of the requests
    at = len(logs())
    socks[names[k]].shutdown(socket.SHUT_RDWR)
    for t in th:
        t.join()
    for i, (c, r) in enumerate(zip(CODES, res)):
        if i == k:
            check(r["finish"] is None, f"{r['name']} was cut off while it waited")
        else:
            fine(r)
            check(c in r["text"].lower(), f"{r['name']}: its own code word comes back: {r['text'][:60]!r}")
    late = [e["line"] for e in logs()[at:] if e.get("seq") == cut and e["action"] == "prompt-read"]
    check(not late, f"the cancelled conversation read no more of its prompt to the end {late[:1]}")
    check("Cancelled" in open(f"{RUN}/server.out").read(), "the server noticed the cancellation")
    seats()
    rest()


def t_resume():
    warm()  # (shorter than the 4,096 tokens and 150 written ones at which DSX_SEAT_TEST_PARK acts)
    talk = [{"role": "user", "content": records("resume", 0, 600) + "\nWrite 500 words about how a lighthouse keeper spends a winter day."}]
    r = ask("resume", talk, 450)
    fine(r)
    check(r["usage"].get("completion_tokens", 0) > 200 and r["usage"].get("prompt_tokens", 0) > 5000, "long enough to be parked in its prompt and while writing")
    if sys.argv[5] == "plain":
        again = ask("resume-again", talk, 450)
        fine(again)
        say("NOTE", f"the same question again on this server: {'equal' if again['text'] == r['text'] else 'DIFFERENT text'}")
    rest()


def shared(tail):
    return [{"role": "system", "content": "You answer briefly.\n" + records("shared", 0, 900)}, {"role": "user", "content": tail}]


def t_return():
    warm()
    a = opening("back", "juniper", 1200)
    r1 = ask("a1", a, 40)
    fine(r1)
    a += [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": "Name the crate number of record back-3."}]
    r2 = ask("a2", a, 40)
    fine(r2)
    edited = a[:-1] + [{"role": "user", "content": "Repeat the code word of store back twice."}]
    r3 = ask("a3-edited", edited, 40)
    fine(r3)
    n1 = r1["usage"].get("prompt_tokens", 0)
    check(r3["cached"] >= 0.9 * n1, f"an edited last question rewinds ({r3['cached']} tokens cached)")
    check("juniper" in r3["text"].lower(), f"and reads the old rows right: {r3['text'][:60]!r}")
    s1 = ask("s1", shared("What is 12 times 12?"), 30)
    s2 = ask("s2", shared("Name two colors of the rainbow."), 30)
    fine(s1), fine(s2)
    check(s2["cached"] >= 4096, f"a shared prompt start is copied, not read again ({s2['cached']} tokens cached)")
    say("NOTE", "idle for 45 s (--turn-idle-release-s 15)")
    time.sleep(45)
    check(count("slot-released") > 0, "an idle conversation gave its seat up")
    edited += [{"role": "assistant", "content": r3["text"]}, {"role": "user", "content": "And the code word of store back once more?"}]
    r4 = ask("a4-returned", edited, 40)
    fine(r4)
    check(r4["cached"] >= 0.9 * n1, f"it came back from disk ({r4['cached']} tokens cached)")
    check("juniper" in r4["text"].lower(), f"with its rows intact: {r4['text'][:60]!r}")
    seats()
    rest()


def t_prefix():
    # a different question each time: the same one would be answered from its own checkpoint, and nothing be shared
    month = {"off": "March", "again": "April", "on": "May"}[sys.argv[5]]
    r = ask(f"prefix-{sys.argv[5]}", shared(f"How many days are in {month}?"), 30)
    fine(r)
    if sys.argv[5] == "on":
        check(r["cached"] >= 4096, f"a prompt start saved without --turn-grow loads into a growing seat ({r['cached']} tokens cached)")


def t_timing():
    warm()
    w = {}
    th = threading.Thread(target=lambda: w.update(ask("writer", [{"role": "user", "content": "Write a story of at least 3000 words about a harbor town."}], 4000)))
    th.start()
    time.sleep(20)
    t0 = time.time()
    r = ask("reader", opening("time", "saffron", 5000), 200)  # roughly 75,000 tokens: a step every few chunks
    t1 = time.time()
    th.join()
    fine(r), fine(w)
    us = sorted(e["map_us"] / max(e.get("steps", 1), 1) for e in logs() if e["action"] == "seat-grew")
    longest = max((e["map_us_longest"] for e in logs() if e["action"] == "seat-grew"), default=0)
    if check(bool(us), "the log has the time of the map calls"):
        say("NOTE", f"map calls of {len(us)} growth steps: median {statistics.median(us):.0f} us, 90% under {us[int(len(us) * 0.9) - 1]:.0f} us, longest {longest} us (they run between tokens: each adds to one token's wait)")
    give = [e["ms"] for e in logs() if e["action"] == "store-gave-piece"]
    if give:
        say("NOTE", f"{len(give)} store pieces given, {statistics.median(give):.0f} ms each (median), longest {max(give)} ms")
    for label, inside in (("while the other prompt was read", True), ("alone", False)):
        g = sorted(b - a for a, b in zip(w["times"], w["times"][1:]) if (t0 <= a <= t1) == inside)
        if g:
            say("NOTE", f"writer's gap between tokens {label}: median {statistics.median(g) * 1e3:.0f} ms, 99% {g[int(len(g) * 0.99) - 1] * 1e3:.0f} ms, longest {g[-1] * 1e3:.0f} ms ({len(g)} gaps)")
    seats()
    rest()


{"question": t_question, "grow": t_grow, "eight": t_eight, "forced": t_forced, "resume": t_resume, "return": t_return, "prefix": t_prefix, "timing": t_timing}[sys.argv[4]]()
EOF

same() { python3 -I -c 'import json,sys
a,b=(json.load(open(p))["text"] for p in sys.argv[1:3])
print("equal" if a==b and a else "different from character %d of %d" % (next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b))), len(a)))' "$1" "$2" 2>&1 | tail -1; }
placement() { grep -h "experts resident" "$OUT/$1/server.err" | head -1; }
moved() { grep -hcE 'action="(slot-acquired|slot-released|store-gave-piece|store-took-piece)"' "$OUT/$1/server.out"; }
# pieces that moved before the conversation had ended and idled
pieces() { grep -hcE 'action="store-gave-piece"' "$OUT/$1/server.out"; }

for t in $TESTS; do
  say "== $t"
  case $t in
    same)
      for k in 1 2 3 4; do
        load "same-off-$k" "same-off-$k" DSX_ADAPT=0 -- --parallel 2 && { client question "$k"; unload "same-off-$k"; }
        load "same-on-$k" "same-on-$k" DSX_ADAPT=0 -- --parallel 2 --turn-grow --turn-piece-mib "$PIECE_SAME" --turn-reserve-mib 256 && { client question "$k"; unload "same-on-$k"; }
      done
      load same-off-again same-off-again DSX_ADAPT=0 -- --parallel 2 && { client question 1; unload same-off-again; }
      say "NOTE question 1 twice with the option off: $(same "$OUT/same-off-1/q1.json" "$OUT/same-off-again/q1.json")"
      for k in 1 2 3 4; do
        s=$(same "$OUT/same-off-$k/q$k.json" "$OUT/same-on-$k/q$k.json")
        if [ -z "$(placement "same-off-$k")" ] || [ "$(placement "same-off-$k")" != "$(placement "same-on-$k")" ] || [ "$(moved "same-off-$k")$(moved "same-on-$k")" != 00 ]; then
          say "FAIL question $k, off and on, is NOT comparable (texts: $s): off '$(placement "same-off-$k")', on '$(placement "same-on-$k")', chunks moved $(moved "same-off-$k") and $(moved "same-on-$k")"
        elif [ "$s" = equal ]; then say "PASS question $k: the same answer with the option off and on, same placement"
        else say "FAIL question $k: $s, on the same placement"; fi
      done;;
    grow)
      load grow grow DSX_SEAT_LOG_ALL=1 -- --parallel 2 --turn-grow --turn-grow-tokens 2048 --turn-idle-release-s 30 && { client grow; unload grow; };;
    resume)
      load resume-plain resume-plain DSX_ADAPT=0 DSX_SEAT_LOG_ALL=1 -- --parallel 2 --turn-grow --turn-idle-release-s 30 && { client resume plain; unload resume-plain; }
      load resume-parked resume-parked DSX_ADAPT=0 DSX_SEAT_LOG_ALL=1 DSX_SEAT_TEST_PARK=4096,+150 -- --parallel 2 --turn-grow --turn-idle-release-s 30 && { client resume parked; unload resume-parked; }
      P=$(grep -c 'action="parked-for-memory".* saved=true' "$OUT/resume-parked/server.out") B=$(grep -c 'action="seated-again"' "$OUT/resume-parked/server.out")
      s=$(same "$OUT/resume-plain/resume.json" "$OUT/resume-parked/resume.json")
      if [ "$P $B" != "2 2" ]; then say "FAIL resume: parked $P times and back $B times; 2 and 2 wanted (once in the prompt, once while writing)"
      elif [ -z "$(placement resume-plain)" ] || [ "$(placement resume-plain)" != "$(placement resume-parked)" ] || [ "$(pieces resume-plain)$(pieces resume-parked)" != 00 ]; then say "FAIL resume is NOT comparable (texts: $s): '$(placement resume-plain)', '$(placement resume-parked)', pieces moved $(pieces resume-plain) and $(pieces resume-parked)"
      elif [ "$s" = equal ]; then say "PASS resume: parked in its prompt and while writing, the text is the same"
      else say "FAIL resume: parked and undisturbed texts are $s, on the same placement"; fi;;
    eight)
      F=$(free_after_load)
      if [ -z "$F" ]; then load probe probe -- --parallel 2 --turn-grow && unload probe; F=$(free_after_load); fi
      if [ "${F:-0}" -lt 400 ]; then say "FAIL eight: only ${F:-?} MiB of GPU memory free after a load; use a smaller --main-gb"; continue; fi
      say "NOTE eight: $F MiB free after a load"
      # 100 MiB of it for the seats, the rest must come from the store
      load eight eight DSX_SEAT_LOG_ALL=1 DSX_TIER=1 -- --parallel 8 --turn-grow --turn-idle-release-s 30 --turn-reserve-mib $((F - 100)) && { client eight; unload eight; }
      case " ${MORE[*]-} " in *" --vision "*|*" --vision="*) ;; *) say "FAIL eight: no --vision among the server options, the image request cannot work";; esac
      load eight-forced eight-forced DSX_SEAT_LOG_ALL=1 DSX_TIER=1 -- --parallel 8 --turn-grow --turn-idle-release-s 30 --turn-store-floor 1 --turn-reserve-mib "$F" && { client forced; unload eight-forced; };;
    return)
      load return return DSX_SEAT_LOG_ALL=1 -- --parallel 4 --turn-grow --turn-idle-release-s 15 && { client return; unload return; }
      # the same cache folder for both: the second server finds what the first one saved
      load prefix-off prefix -- --parallel 2 && { client prefix off; client prefix again; unload prefix-off; }
      load prefix-on prefix DSX_SEAT_LOG_ALL=1 -- --parallel 2 --turn-grow && { client prefix on; unload prefix-on; };;
    timing)
      load timing timing DSX_SEAT_LOG_ALL=1 -- --parallel 4 --turn-grow --turn-idle-release-s 30 && { client timing; unload timing; };;
  esac
done
stop
X=$(xid); if [ -n "$X" ]; then say "FAIL the kernel reports GPU errors: $X"; fi
# test conversations and prompt starts this run saved (created above, inside the new results folder)
rm -rf -- "${OUT:?}/cache"
FAILS=$(grep -c " FAIL " "$RESULT")
say "done: $(grep -c " PASS " "$RESULT") passed, $FAILS failed; results in $OUT"
exit $((FAILS > 100 ? 100 : FAILS))
