#!/bin/bash
# GPU tests of conversations kept across a restart (--chat-pool-dir). Needs both GPUs and the RAM
# of a full load to itself: stop the live server yourself first. This script never stops, starts or asks any other server;
# it refuses to run when the GPUs or the RAM are taken. It starts its own server on its own port, with its own cache, state
# and pool folders, and stops (or kills, that is one of the tests) only that process, also when it fails or is interrupted.
#
#   bench/chat-pool-gpu-tests.sh --server BIN --model GGUF --rank JSON --out NEW_FOLDER \
#       --main-gb GB --aux-gb GB --arena-gb GB [--port 8199] [--ctx 131072] [--tests "restart wait"] \
#       [--pool-parent FOLDER] [-- more server options, e.g. --tokenizer JSON --defer-rank 3]
#
# --tokenizer is needed when the GGUF does not carry its tokenizer (the server then exits while loading and says so).
#
# FIVE LOADS of the model: 3 for "restart" (plain, stopped, resumed), 2 for "wait" (killed, waiting).
#
# BIN is a release build of this branch (dsx-server). Arguments and exit codes are those of growing-seats-gpu-tests.sh: 0 all
# passed, 1 to 100 the number of FAIL lines, 120 refused to start (nothing was run), 121 stopped half-way because the GPUs,
# the RAM or the settings no longer allow a load, 130 interrupted. Results: RESULT.txt (one PASS / FAIL / NOTE a line),
# <run>/server.out, server.err, gpu.csv, pool.txt (the pool's files and sizes), <run>/<request>.json.
#
# --pool-parent: an existing folder, e.g. inside the encrypted container, so that the times are those of that disk. The
# pool is a fresh folder made in there (mktemp -d) and removed at the end, also after a failure or an interruption; nothing
# else in it is touched. A folder that holds saved conversations itself is refused. Default: inside the results folder. The conversations are made up by this script.
#
# A test that did not reach what it is for FAILS: no silent pass.
#
#   restart  plain    the answers of one server that is never stopped, for comparison. Then eight more conversations with a
#                     pool of 0.15 GiB: the ones used longest ago make room, and one too large for it is refused.
#            stopped  the same first questions; SIGTERM while four idle conversations have a slot and a fifth is in the
#                     middle of a long prompt: exit 0, all five saved.
#            resumed  the next questions read only their new tokens, one of them from a rewind point, the long prompt goes
#                     on where it was cut off; every answer equal to "plain". Then an idle save (--idle-save-s 5) that a
#                     request breaks off, with that request's wait; then SIGKILL after the idle saves.
#            When are equal answers expected? Only with the same experts on each device: these three loads pin them (every
#            slot's memory taken at load with --turn-static, DSX_ADAPT=0, DSX_TIER=0). The script compares the "experts
#            resident" lines and the first answers; if they differ the runs are not comparable and the test FAILS. The four
#            extra slots need about 2 GB at --ctx 131072 beside the experts: they are taken off a positive --main-gb.
#   wait     killed   after the SIGKILL: the next questions read only their new tokens. (With --turn-grow, so the answers are
#                     checked for their code word, not for equality.) Then eight long prompts at once for which there is no
#                     room, and SIGTERM while one of them waits for a seat.
#            waiting  that one goes on where it was. Then eight more, with DSX_POOL_TEST_BAD=1: one token counts as one with
#                     invalid numbers while another conversation waits. That one is read again, all answers are right.
#            Alone (without "restart" in the same run) the check after the SIGKILL has nothing to look at and is left out.
#
# Not covered: that nothing is copied off the GPU for a conversation the pool refuses (the time it took is a NOTE), and a
# flush that holds a write up (the longest flush is a NOTE). bench/test_chat_pool_gpu_tests.py runs this script against a
# made-up server, without a GPU.
set -u

SERVER='' MODEL='' RANK='' OUT='' MAIN_GB='' AUX_GB='' ARENA_GB='' PORT=8199 CTX=131072 TESTS="restart wait" PARENT=''
FREE_GPU_MIB=${FREE_GPU_MIB:-20000}   # each GPU must have this much free before a load
START_S=${START_S:-900}               # longest wait for a load
usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 120; }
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
    --pool-parent) PARENT=${2:?}; shift 2;;
    --) shift; break;;
    *) usage;;
  esac
done
MORE=("$@")
[ -n "$SERVER" ] && [ -n "$MODEL" ] && [ -n "$RANK" ] && [ -n "$OUT" ] && [ -n "$MAIN_GB" ] && [ -n "$AUX_GB" ] && [ -n "$ARENA_GB" ] || usage
die() { echo "chat-pool-gpu-tests: $*" >&2; exit 120; }
for f in "$SERVER" "$MODEL" "$RANK"; do [ -f "$f" ] || die "no such file: $f"; done
case $PORT in 8090|8091) die "port $PORT belongs to the live servers";; esac
[ -z "$(ss -Hltn "sport = :$PORT")" ] || die "port $PORT is in use"
HELP=$("$SERVER" --help 2>/dev/null)
for o in --chat-pool-dir --turn-grow; do case $HELP in *"$o"*) ;; *) die "$SERVER has no $o";; esac; done
for t in $TESTS; do case $t in restart|wait) ;; *) die "unknown test $t";; esac; done
[ "$CTX" -ge 98304 ] || die "--ctx $CTX is too small for the long prompt (98304 or more)"
# the slots "restart" takes at load: four more than the model's own, 3.2 KB a token and 68 MB each
MAIN_STATIC=$(awk -v m="$MAIN_GB" -v c="$CTX" 'BEGIN{print (m > 0 ? m - 4 * (c * 3200 + 68e6) / 1e9 : m)}')
awk -v m="$MAIN_GB" -v s="$MAIN_STATIC" 'BEGIN{exit !(m > 0 && s <= 0)}' && die "--main-gb $MAIN_GB leaves no room for four more slots of $CTX tokens"
[ ! -e "$OUT" ] || die "$OUT exists; give a new folder"
OUT=$(realpath -m "$OUT")
live() { case $1/ in "$HOME"/.cache/*|"$HOME"/.local/*|"$HOME"/.config/*|*/models/dsx/*|*/dsx-pc/*) return 0;; esac; return 1; }
! live "$OUT" || die "$OUT is a live folder"
if [ -n "$PARENT" ]; then
  [ -d "$PARENT" ] && [ -w "$PARENT" ] || die "no folder to write in: $PARENT"
  PARENT=$(realpath "$PARENT")
  ! live "$PARENT" || die "$PARENT is a live folder"
  if [ -e "$PARENT/dsx-pool.lock" ] || compgen -G "$PARENT/dsx-conv-*" > /dev/null || compgen -G "$PARENT/strata-conv-*" > /dev/null; then
    die "$PARENT holds saved conversations: it is a server's pool itself; give another folder on that disk"
  fi
fi
mkdir -p "$OUT" || die "cannot create $OUT"
RESULT=$OUT/RESULT.txt
say() { echo "$(date '+%-I:%M:%S %p') $*" | tee -a "$RESULT"; }

PID='' SAMPLER='' LOADS=0 POOL=''
sampler_off() { if [ -n "$SAMPLER" ]; then kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null; SAMPLER=; fi; }
stop() { # our own server only
  sampler_off
  [ -n "$PID" ] || return 0
  kill -TERM "$PID" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -KILL "$PID" 2>/dev/null
  wait "$PID" 2>/dev/null
  PID=
}
# the pool folder this run made, and only that
clean() { if [ -n "$POOL" ]; then rm -rf -- "${POOL:?}"; POOL=; fi; }
trap 'stop; clean' EXIT
trap 'exit 130' INT TERM
NEW=$(mktemp -d "${PARENT:-$OUT}/dsx-pool-test.XXXXXXXX") && POOL=$NEW || die "cannot create a pool folder in ${PARENT:-$OUT}"
[ "$(df -BG --output=avail "$POOL" | tail -1 | tr -dc 0-9)" -ge 10 ] || die "less than 10 GiB free for the pool in ${PARENT:-$OUT}"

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

# load NAME POOL_FOLDER MAIN_GB ENV... -- SERVER_OPTIONS...
load() {
  local name=$1 pool=$POOL/$2 main=$3; shift 3
  local -a envs=()
  while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  room
  R=$OUT/$name; mkdir -p "$R" "$OUT/cache" "$OUT/state/$name" "$pool"
  say "load $name: --main-gb $main ${envs[*]-} $*"
  # what an earlier server wrote is read from the disk, not from memory
  python3 -I -c 'import os,sys
for e in os.scandir(sys.argv[1]):
    f=os.open(e.path,os.O_RDONLY); os.fsync(f); os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED); os.close(f)' "$pool"
  # the server goes first if RAM runs short
  choom -n 900 -- env NO_COLOR=1 RUST_LOG=info DSX_TIER=0 DSX_ADAPT=0 DSX_STATE_DIR="$OUT/state/$name" XDG_CACHE_HOME="$OUT/cache" XDG_STATE_HOME="$OUT/state/$name" ${envs[@]+"${envs[@]}"} \
    "$SERVER" --model "$MODEL" --rank "$RANK" --ctx "$CTX" --main-gb "$main" --aux-gb "$AUX_GB" --arena-gb "$ARENA_GB" \
    --prefix-anchor-tokens 4096 --prefix-disk-gb 1 --chat-pool-dir "$pool" --host 127.0.0.1 --port "$PORT" ${MORE[@]+"${MORE[@]}"} "$@" > "$R/server.out" 2> "$R/server.err" &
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
# ended NAME CODE ALLOWED: the client told the server to end: it did, with this exit code, and its log has no error but
# those ALLOWED (a pattern)
ended() {
  local code bad
  for _ in $(seq 900); do kill -0 "$PID" 2>/dev/null || break; sleep 0.1; done
  if kill -0 "$PID" 2>/dev/null; then
    say "FAIL $1: the server still runs 90 s after it was told to end"; stop
  else
    wait "$PID" 2>/dev/null; code=$?; PID=; sampler_off
    if [ "$code" = "$2" ]; then say "PASS $1: the server ended with exit code $code"; else say "FAIL $1: the server ended with exit code $code, not $2"; fi
  fi
  bad=$(cat "$R/server.out" "$R/server.err" | grep -E "row-check-failed|engine step failed|start failed|request failed|panicked|gpu-memory-exhausted|seat-memory-error|seat-memory-gave-up|read-again|unpark-failed|park-failed|point-dropped|save-given-up|chat-pool-(stuck|off|full|wiped|given-up)|could not be flushed|CUDA_ERROR|[Ii]llegal (memory access|instruction|address)|ILLEGAL_ADDRESS|unspecified launch failure|[Mm]isaligned address|invalid program counter|GPU context is lost" | grep -vE "$3" | head -5)
  if [ -z "$bad" ]; then say "PASS $1: no GPU fault, no failed request, no state lost"; else say "FAIL $1: $bad"; fi
  ls -ln --time-style=full-iso "$POOL/$4" > "$R/pool.txt"
}
# (GPU errors the kernel saw; needs no rights where the journal is readable)
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
xid() { journalctl -k --since "$SINCE" 2>/dev/null | grep -i "NVRM: Xid" | head -3; }
client() { python3 -I "$OUT/client.py" "$PORT" "$OUT" "$RESULT" "${PID:-0}" "$@" || say "FAIL $1: the test client ended with exit code $?"; }  # a crash is no pass

cat > "$OUT/client.py" <<'EOF'
import http.client, json, os, re, signal, sys, threading, time

PORT, OUT, RESULT, SERVER, NAME = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
RUN = f"{OUT}/{NAME}"
lock = threading.Lock()


def say(kind, text):
    line = time.strftime("%I:%M:%S %p ").lstrip("0") + kind + " " + text
    with lock, open(RESULT, "a") as f:
        f.write(line + "\n")
        print(line, flush=True)


def check(ok, text):
    say("PASS" if ok else "FAIL", f"{NAME}: {text}")
    return bool(ok)


def ask(name, messages, max_tokens=200):
    """One streamed greedy request. Returns and stores its messages, text, usage, error and the time of every token."""
    r = {"name": name, "messages": messages, "text": "", "usage": {}, "error": None, "finish": None, "start": time.time(), "times": []}
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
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
    r["prompt"] = r["usage"].get("prompt_tokens", 0)
    r["cached"] = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    json.dump(r, open(f"{RUN}/{name}.json", "w"), indent=1)
    return r


def fine(r):
    return check(r["error"] is None and r["finish"] in ("stop", "length"), f"{r['name']}: answered ({r['prompt']} prompt tokens, {r['cached']} cached, {r['usage'].get('completion_tokens')} written, finish {r['finish']}, error {r['error']})")


def stored(run, name):
    return json.load(open(f"{OUT}/{run}/{name}.json"))


THINGS = ["lamps", "ropes", "bolts", "maps", "jars", "gears", "tiles", "flasks"]
CODES = {"c1": "amber", "c2": "birch", "c3": "cobalt", "c4": "dahlia", "long": "ember"}


def records(tag, n):
    """n made-up lines of roughly 15 tokens, different for every tag."""
    return "\n".join(f"Record {tag}-{i}: crate {(i * 7919 + len(tag) * 31) % 9973} holds {(i * 37) % 89} {THINGS[(i * 5 + ord(tag[0])) % 8]}." for i in range(n))


def opening(tag, code, n, then="Answer with the word only."):
    return [{"role": "user", "content": f"The code word of store {tag} is {code}. Keep it in mind.\n" + records(tag, n) + f"\nWhat is the code word of store {tag}? {then}"}]


def more(r, question):
    """The conversation of request `r`, with the next question."""
    return r["messages"] + [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": question}]


SMALL, LONG = 400, 4000  # records: roughly 6,000 and 60,000 tokens
TELL = "Begin with that word, then write 120 words about what such a store keeps."
NEXT = "Repeat the code word of the store, then explain in 120 words how its crates could be sorted."
EDIT = "Repeat the code word of the store, then write 120 words about a fire drill in it."


def first(c):
    return opening(c, CODES[c], LONG if c == "long" else SMALL, TELL)


def events():
    """The server's own events: [{action, at: byte offset, line, field: value}]"""
    out, at = [], 0
    for raw in open(f"{RUN}/server.out", "rb"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw.decode(errors="replace"))
        m = re.search(r'action="([^"]+)"', line)
        if m:
            e = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)(?=\s|$)", line)}
            e.update({k: v == "true" for k, v in re.findall(r"(\w+)=(true|false)(?=\s|$)", line)})
            e["action"], e["line"], e["at"] = m.group(1), line.strip(), at
            out.append(e)
        at += len(raw)
    return out


def some(action, since=0):
    return [e for e in events() if e["action"] == action and e["at"] >= since]


def size():
    return os.path.getsize(f"{RUN}/server.out")


def wait_for(what, seconds, pause=0.05):
    """The first true value of `what()` within that time, else None."""
    end = time.time() + seconds
    while time.time() < end:
        v = what()
        if v:
            return v
        time.sleep(pause)
    return None


def terminate():
    """The planned stop of our own server; its last words."""
    assert SERVER > 1
    at = size()
    os.kill(SERVER, signal.SIGTERM)
    check(wait_for(lambda: some("stopped", at), 80), "a planned stop on SIGTERM")
    s, e = some("stop-saved", at), some("stopped", at)
    if check(s, "the conversations were saved at the stop"):
        check(s[0].get("failed", 0) + s[0].get("no_time", 0) == 0, f"none was left out: {s[0]['line'][-230:]}")
        say("NOTE", f"{NAME}: {s[0].get('saved')} conversations saved at the stop in {s[0].get('ms')} ms; signal to end {e[0].get('ms') if e else None} ms")
    return at


def kept(n):
    e = some("chat-pool")
    check(e and e[0].get("kept", 0) >= n and e[0].get("not_usable", 1) == 0, f"the start found at least {n} conversations: {e[0]['line'][-200:] if e else None}")


def equal(r, ref):
    """The same greedy answer as the uninterrupted server's, from at least as much that was not read again."""
    a = stored("plain", ref)
    i = next((i for i, (x, y) in enumerate(zip(a["text"], r["text"])) if x != y), min(len(a["text"]), len(r["text"])))
    return check(a["text"] and a["text"] == r["text"], f"{r['name']}: the answer of {len(a['text'])} characters is the one of the uninterrupted server" + ("" if a["text"] == r["text"] else f"; NOT equal from character {i} on: {a['text'][i:i + 40]!r}, {r['text'][i:i + 40]!r}"))


def t_plain():
    for c in ("c1", "c2", "c3", "c4", "long"):
        fine(ask(c, first(c)))
    for c in ("c1", "c2", "c3", "c4"):
        fine(ask(f"{c}-next", more(stored("plain", c), NEXT)))
    r = ask("c2-edited", more(stored("plain", "c2"), EDIT))
    fine(r)
    check(r["cached"] >= 0.9 * stored("plain", "c2")["prompt"], f"an edited last question rewinds ({r['cached']} tokens cached)")
    # the pool is full after these: each takes the slot of the one used longest ago, which has to be saved
    at = size()
    for k in range(8):
        fine(ask(f"more{k}", opening(f"m{k}", "fennel", SMALL), 20))
    saved, no = some("parked", at), [e for e in some("park-failed", at) if e.get("tokens", 0) > 30000]
    check(len(saved) >= 5, f"small conversations that lost their slot were saved ({len(saved)})")
    check(sum(e.get("for_room", 0) for e in some("chat-pool-purge", at)) > 0, "others made room for them")
    if check(some("chat-pool-full", at) and no, "the long one did not fit, and was refused"):
        say("NOTE", f"plain: the refusal of {no[0]['tokens']} tokens took {no[0].get('ms')} ms; a save of {saved[0]['tokens'] if saved else None} tokens {saved[0].get('ms') if saved else None} ms")
    pool = some("chat-pool")[0]["line"]
    folder = re.search(r" dir=(\S+)", pool).group(1)
    used = wait_for(lambda: (lambda b: b if b <= 0.15 * 2**30 else None)(sum(e.stat().st_size for e in os.scandir(folder))), 30, 1)
    check(used, f"the folder is within its limit ({(used or 0) / 1e6:.0f} MB of 161)")
    terminate()


def t_stopped():
    for c in ("c1", "c2", "c3", "c4"):
        r = ask(c, first(c))
        fine(r)
        equal(r, c)
    r = ask("c2-next", more(stored("plain", "c2"), NEXT))
    fine(r)
    equal(r, "c2-next")
    a = stored("plain", "long")
    half = 0.45 * (a["times"][0] - a["start"])
    got = {}
    th = threading.Thread(target=lambda: got.update(ask("long", first("long"))))
    th.start()
    time.sleep(half)
    check(th.is_alive(), f"the long prompt was being read when the stop came, after {half:.0f} s")
    at = terminate()
    th.join()
    check("server_stopping" in str(got["error"]) and not got["text"] and got["finish"] is None, f"its client was told to send it again: {got['error']}")
    p = [e for e in some("parked", at) if e.get("partly_read")]
    check(p and 4096 <= p[0]["tokens"] < a["prompt"], f"it was saved in the middle of its prompt ({p[0]['tokens'] if p else None} of {a['prompt']} tokens)")
    n = some("stop-saved", at)
    check(n and n[0].get("saved") == 5, f"all five conversations were saved ({n[0].get('saved') if n else None})")


LAST = {"c1": "c1-next", "c3": "c3-next", "c4": "c4-next", "long": "long"}  # the last request of each in "resumed"


def idle_saved():
    """(slot, tokens) of the conversations written by idle saves, not for any other reason."""
    out, now = [], None
    for e in events():
        if e["action"] == "idle-save":
            now = e
        elif now and e["action"] == "parked" and (e["slot"], e["tokens"]) == (now["slot"], now["tokens"]):
            out.append((e["slot"], e["tokens"]))
        if e["action"] in ("parked", "park-failed", "idle-save-broken-off"):
            now = None
    return out


def t_resumed():
    kept(5)
    slots = {}  # where each conversation was loaded
    for c in ("c1", "c3", "c4"):
        r = ask(f"{c}-next", more(stored("plain", c), NEXT))
        slots[c] = (some("unparked") or [{}])[-1].get("slot")
        fine(r)
        a = stored("plain", f"{c}-next")
        check(r["cached"] >= a["cached"] > 0, f"{c}: only the new tokens were read ({r['prompt'] - r['cached']}; {a['prompt'] - a['cached']} without the restart)")
        equal(r, f"{c}-next")
    r = ask("c2-edited", more(stored("plain", "c2"), EDIT))
    fine(r)
    a = stored("plain", "c2-edited")
    check(r["cached"] >= a["cached"] > 0 and any(e.get("from_point") for e in some("unparked")), f"an edited question went on from a saved rewind point ({r['prompt'] - r['cached']} tokens read; {a['prompt'] - a['cached']} without the restart)")
    equal(r, "c2-edited")
    cut = [re.search(r" tokens=(\d+)", l) for l in open(f"{OUT}/stopped/server.out") if 'action="parked"' in l and "partly_read=true" in l]
    cut = int(cut[-1].group(1)) if cut else 0
    r = ask("long", first("long"))
    slots["long"] = (some("unparked") or [{}])[-1].get("slot")
    fine(r)
    check(cut and cut <= r["cached"] < r["prompt"], f"the long prompt went on where the stop cut it off ({r['cached']} of {r['prompt']} tokens cached, {cut} saved)")
    equal(r, "long")

    # an idle save that a request breaks off
    for k in range(4):
        at = size()
        hit = wait_for(lambda: [e for e in some("idle-save", at) if e.get("tokens", 0) > 30000], 60, 0.004)
        if not hit:
            break
        s = ask(f"small{k}", [{"role": "user", "content": f"How much is {k} plus 4? Answer with the number only."}], 10)
        fine(s)
        if some("idle-save-broken-off", at):
            q = [int(m) for m in re.findall(r" queue_ms=(\d+)", open(f"{RUN}/server.out", "rb").read()[at:].decode(errors="replace"))]
            check(q and q[0] <= 500, f"a request during an idle save waited {q[0] if q else None} ms for it")
            break
        fine(ask("long-more", more(r, f"And what is the code word once more? ({k})"), 20))  # it changed: saved again
    check(some("idle-save-broken-off"), "a request arrived during an idle save and broke it off")

    # then quiet: everything is saved, and the process is killed
    def quiet():
        t = [time.time() - os.path.getmtime(f"{RUN}/server.out")]
        return t[0] > 12 and some("idle-save")
    check(wait_for(quiet, 180, 1), "the idle saves came to an end")
    # (a save because another conversation took the slot does not count: each small request above cost one its slot)
    size_of = {c: stored("resumed", n)["prompt"] for c, n in LAST.items()}
    done = sorted(c for c in LAST if any(j == slots[c] and 0 <= n - size_of[c] < 1000 for j, n in idle_saved()))
    check("long" in done and len(done) > 1, f"conversations were saved while the server was idle: {done} of {sorted(LAST)}")
    json.dump(done, open(f"{RUN}/idle-saved.json", "w"))
    assert SERVER > 1
    os.kill(SERVER, signal.SIGKILL)


def after_kill():
    kept(5)
    names = json.load(open(f"{OUT}/resumed/idle-saved.json"))
    check(names, "there are conversations only an idle save kept")
    for c in names:
        a = stored("resumed", LAST[c])
        r = ask(f"{c}-killed", more(a, "Repeat the code word of the store once more. Answer with the word only."), 20)
        fine(r)
        check(r["cached"] >= a["prompt"] - 64, f"{c}: only the new tokens were read after the SIGKILL ({r['prompt'] - r['cached']} of {r['prompt']})")
        check(CODES[c] in r["text"].lower(), f"{c}: its code word comes back: {r['text'][:60]!r}")
    return len(names)


WORDS = ["garnet", "hazel", "indigo", "juniper", "kelp", "linden", "maple", "nettle"]


def crowd(tag):
    """Eight prompts of roughly 24,000 tokens at once: more than there is GPU memory for."""
    res = {}
    th = [threading.Thread(target=lambda k=k: res.update({k: ask(f"{tag}{k}", opening(f"{tag}{k}", WORDS[k], 1600), 60)})) for k in range(8)]
    for t in th:
        t.start()
        time.sleep(0.3)
    return th, res


def on_disk(since, until=None):
    """Conversations that wait for a seat with their state on disk, now or at `until` in the log: {seq: tokens}"""
    w = {}
    for e in events():
        if e["at"] < since or (until is not None and e["at"] >= until):
            continue
        if e["action"] == "parked-for-memory" and e.get("saved"):
            w[e["seq"]] = e["tokens"]
        elif e["action"] in ("seated-again", "read-again"):
            w.pop(e["seq"], None)
    return w


def t_killed():
    asked = 0
    if sys.argv[6] == "yes":
        asked = after_kill()
    else:
        say("NOTE", "killed: without the test \"restart\" in this run there is nothing to check after a SIGKILL")
    at = size()
    th, res = crowd("crowd")
    check(wait_for(lambda: on_disk(at) or not any(t.is_alive() for t in th), 600, 0.1) and on_disk(at), "one of eight long conversations had to wait on disk")
    terminate()
    for t in th:
        t.join()
    w = on_disk(at, some("stopping")[0]["at"])
    check(w, "it still waited when the stop came")
    check(all("server_stopping" in str(r["error"]) or r["finish"] for r in res.values()), "every client was told to send its request again, or had its answer")
    # sequence numbers follow the order of the requests
    json.dump({f"crowd{q - asked - 1}": n for q, n in w.items()}, open(f"{RUN}/waiting.json", "w"))


def t_waiting():
    w = json.load(open(f"{OUT}/killed/waiting.json"))
    check(w, "a conversation waited for a seat at the stop before")
    for name, tokens in w.items():
        k = int(name[5:])
        r = ask(name, opening(name, WORDS[k], 1600), 60)
        fine(r)
        check(tokens <= r["cached"] < r["prompt"], f"{name}, which waited for a seat at the stop, went on where it was ({r['cached']} of {r['prompt']} tokens cached, {tokens} saved)")
        check(WORDS[k] in r["text"].lower(), f"{name}: its code word comes back: {r['text'][:60]!r}")
    at = size()
    th, res = crowd("bad")
    for t in th:
        t.join()
    for k, r in sorted(res.items()):
        fine(r)
        check(WORDS[k] in r["text"].lower(), f"bad{k}: its code word comes back: {r['text'][:60]!r}")
    b, x = some("test-bad", at), some("chat-pool-wiped", at)
    check(b and x and x[0].get("read_again", 0) > 0, f"after a token with invalid numbers the pool was emptied and the waiting conversation read again: {x[0]['line'][-200:] if x else None}")
    check(some("read-again", at), "its prompt was read again")
    terminate()


def t_times():
    ms = lambda v: f"{len(v)}, median {sorted(v)[len(v) // 2]} ms, longest {max(v)} ms" if v else "none"
    ev = []
    global RUN
    for n in ("plain", "stopped", "resumed", "killed", "waiting"):
        RUN = f"{OUT}/{n}"
        if os.path.exists(f"{RUN}/server.out"):
            ev += events()
    of = lambda a: [e for e in ev if e["action"] == a]
    say("NOTE", "times: saves " + ms([e["ms"] for e in of("parked") if "ms" in e]) + "; loads " + ms([e["ms"] for e in of("unparked") if "ms" in e]) + "; flushes " + ms([e["ms"] for e in of("chat-pool-flushed")]))
    for what, big in (("save", max((e for e in of("parked") if e.get("bytes")), key=lambda e: e["bytes"], default=None)), ("load", max((e for e in of("unparked") if "ms" in e), key=lambda e: e["tokens"], default=None))):
        if big:
            say("NOTE", f"times: largest {what}: {big['tokens']} tokens in {big['ms']} ms" + (f" ({big['bytes'] / 1e6:.0f} MB)" if big.get("bytes") else ""))


{"plain": t_plain, "stopped": t_stopped, "resumed": t_resumed, "killed": t_killed, "waiting": t_waiting, "times": t_times}[NAME]()
EOF

placement() { grep -h "experts resident" "$OUT/$1/server.err" 2>/dev/null | head -1; }
STATIC=(--parallel 5 --turn-static)
# little room: the store keeps all it can, and more than is free stays free
CROWD=(--parallel 8 --turn-grow --turn-store-floor 1 --turn-reserve-mib 2048 --chat-pool-gib 8 --idle-save-s 0)

case " $TESTS " in *" restart "*)
  say "== restart"
  load plain plain "$MAIN_STATIC" -- "${STATIC[@]}" --chat-pool-gib 0.15 --idle-save-s 0 && { client plain; ended plain 0 "chat-pool-full|park-failed.*no room in the chat pool" plain; }
  load stopped pool "$MAIN_STATIC" -- "${STATIC[@]}" --chat-pool-gib 8 --idle-save-s 0 && { client stopped; ended stopped 0 '^$' pool; }
  load resumed pool "$MAIN_STATIC" -- "${STATIC[@]}" --chat-pool-gib 8 --idle-save-s 5 && { client resumed; ended resumed 137 '^$' pool; }
  P=$(placement plain)
  if [ -n "$P" ] && [ "$P" = "$(placement stopped)" ] && [ "$P" = "$(placement resumed)" ]; then say "PASS the three loads have the same experts on each device"
  else say "FAIL the answers are NOT comparable: '$P', '$(placement stopped)', '$(placement resumed)'"; fi;;
esac
case " $TESTS " in *" wait "*)
  say "== wait"
  case " $TESTS " in *" restart "*) K=yes;; *) K=no;; esac
  load killed pool "$MAIN_GB" DSX_SEAT_LOG_ALL=1 -- "${CROWD[@]}" && { client killed "$K"; ended killed 0 '^$' pool; }
  load waiting pool "$MAIN_GB" DSX_SEAT_LOG_ALL=1 DSX_POOL_TEST_BAD=1 -- "${CROWD[@]}" && { client waiting; ended waiting 0 "read-again|chat-pool-wiped" pool; };;
esac
stop
client times
X=$(xid); if [ -n "$X" ]; then say "FAIL the kernel reports GPU errors: $X"; fi
clean
rm -rf -- "${OUT:?}/cache"
FAILS=$(grep -c " FAIL " "$RESULT")
say "done: $LOADS loads, $(grep -c " PASS " "$RESULT") passed, $FAILS failed; results in $OUT"
exit $((FAILS > 100 ? 100 : FAILS))
