#!/usr/bin/env python3
"""chat-pool-gpu-tests.sh from its first line to its last against a made-up server: no GPU, no model, about 10 minutes.
Run: python3 bench/test_chat_pool_gpu_tests.py

The made-up server (this file, started as the script starts dsx-server) keeps conversations like the real one: slots, a
pool folder, rewind points, a stop on SIGTERM, idle saves, conversations that wait for a seat; and it writes the log lines
the script reads. FAKE_BUG gives it one fault; the script must then fail with the right line."""
import http.server, json, os, re, shutil, signal, socket, subprocess, sys, tempfile, threading, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "chat-pool-gpu-tests.sh")
CHUNK = 4096


class Fake:
    def __init__(self, argv):
        opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
        self.dir, self.idle_s, self.port = opt("--chat-pool-dir"), float(opt("--idle-save-s", "60")), int(opt("--port"))
        self.slots, self.grow, self.budget = int(opt("--parallel")), "--turn-grow" in argv, float(opt("--chat-pool-gib")) * 2**30
        self.bug = os.environ.get("FAKE_BUG", "")
        self.bad = os.environ.get("DSX_POOL_TEST_BAD") == "1"
        self.lock = threading.RLock()
        self.engine = threading.Lock()  # one step at a time
        self.seats, self.pool, self.running, self.waiting = {}, {}, set(), {}
        self.seq, self.clock, self.stopping, self.pending, self.quiet, self.saved = 0, 0, False, 0, time.time(), {}
        for n in os.listdir(self.dir):
            if n.endswith(".idx"):
                c = json.load(open(f"{self.dir}/{n}"))
                self.pool[n] = c
        if self.bug == "forgets":
            self.pool = {}
        self.log("chat-pool", dir=self.dir, kept=len(self.pool), bytes=1, not_usable=0, damaged=0)
        print("experts resident: GPU0 100 (7.5 GB), GPU1 200", file=sys.stderr, flush=True)

    def log(self, action, event="turns", **f):
        f = {k: str(v).lower() if isinstance(v, bool) else v for k, v in f.items()}
        with self.lock:
            print(f'2026-12-15T08:00:00.000000Z  INFO dsx: made up event="{event}" action="{action}" ' + " ".join(f"{k}={v}" for k, v in f.items()), flush=True)

    def bytes(self, c):
        return len(c["tokens"]) * 3400 + 6_000_000 * (1 + len(c["points"]))

    def save(self, j, stop=lambda: False):
        c = self.seats[j]
        key = [c["tokens"], c["points"]]
        if not c["tokens"] or any([p["tokens"], p["points"]] == key for p in self.pool.values()):
            return True
        n, size = len(c["tokens"]), self.bytes(c)
        if size > self.budget:
            self.log("chat-pool-full", incoming=size)
            self.log("park-failed", slot=j, tokens=n, ms=1, error="no room in the chat pool")
            return False
        for _ in range(max(1, size // 8_000_000)):
            if stop():
                return None
            time.sleep(0.005)
        while sum(self.bytes(p) for p in self.pool.values()) + size > self.budget:
            os.remove(f"{self.dir}/{next(iter(self.pool))}")
            del self.pool[next(iter(self.pool))]
            self.log("chat-pool-purge", for_room=1)
        for k in [k for k, p in self.pool.items() if c["tokens"][: len(p["tokens"])] == p["tokens"] and (c["whole"] or not p["whole"])]:
            os.remove(f"{self.dir}/{k}")
            del self.pool[k]
        name = f"{os.getpid()}-{time.time_ns()}.idx"
        json.dump(c, open(f"{self.dir}/{name}", "w"))
        self.pool[name] = dict(c)
        self.log("parked", slot=j, tokens=n, partly_read=not c["whole"], bytes=size, waiting=len(self.pool), ms=3)
        return True

    def best(self, key):
        """The state that serves the most of `key`: (tokens, where)"""
        def cover(c):
            t = c["tokens"]
            whole = len(t) if key[: len(t)] == t and len(t) < len(key) else 0
            return max([whole] + [p for p in c["points"] if p < len(key) and key[:p] == t[:p]])
        a = max(((cover(c), j) for j, c in self.seats.items() if c["tokens"] and j not in self.running), default=(0, None), key=lambda x: x[0])
        b = max(((cover(c), k) for k, c in self.pool.items()), default=(0, None), key=lambda x: x[0])
        return a if a[0] >= b[0] else b

    def sit(self, key, seq):
        n, where = self.best(key)
        if isinstance(where, int) and n:
            j, points = where, self.seats[where]["points"]
        else:
            free = [j for j in range(self.slots) if j not in self.seats]
            j = free[0] if free else min((j for j in self.seats if j not in self.running), key=lambda j: self.seats[j]["used"])
            points = []
            if j in self.seats:
                self.save(j)
            if where in self.pool and n:
                points = self.pool[where]["points"]
                self.log("unparked", slot=j, tokens=n, from_point=n != len(self.pool[where]["tokens"]), waited_s=1, ms=4)
            else:
                n = 0
        self.seats[j] = {"tokens": key[:n], "points": [p for p in points if p <= n], "whole": True, "used": self.tick()}
        self.running.add(j)
        return j, n

    def tick(self):
        self.clock += 1
        return self.clock

    def generate(self, messages, send):
        key = re.findall(r"\w+|[^\w\s]", "\n".join(f"<{m['role']}> {m['content']}" for m in messages) + " <assistant>")
        with self.lock:
            self.seq += 1
            seq, t0 = self.seq, time.time()
            self.pending += 1
        with self.engine:
            queue_ms = int((time.time() - t0) * 1000)
            with self.lock:
                j, cached = self.sit(key, seq)
        at, parked = cached, False
        try:
            while at < len(key):
                with self.engine:
                    if self.stopping:
                        raise InterruptedError
                    # no room for more than three at once: the fourth waits, with what it has
                    if self.grow and not parked and at > cached and len(self.running) > 3:
                        parked = True
                        self.log("parked-for-memory", seq=seq, slot=j, tokens=at, saved=self.bug != "unsaved")
                        self.waiting[seq] = [j, at]
                        self.running.discard(j)
                    if seq not in self.waiting:
                        time.sleep(0.2 if self.grow else 0.04)
                        at = min(at + CHUNK, len(key))
                        self.seats[j].update(tokens=key[:at], whole=at == len(key))
                        continue
                    if len(self.running) < 3:
                        j, at = self.waiting.pop(seq)
                        self.running.add(j)
                        self.log("seated-again", seq=seq, slot=j, tokens=at, waited_ms=5)
                time.sleep(0.01)
            self.seats[j]["points"] = (self.seats[j]["points"] + [at])[-4:]
            text = "\n".join(m["content"] for m in messages)
            code = re.findall(r"code word of store \S+ is (\w+)", text)
            words = [code[0] if code else "7"] + (["and"] + [f"w{(len(key) * 7 + i * i) % 97}" for i in range(118)] if "120 words" in messages[-1]["content"] else [])
            if self.bug == "other-text" and cached and len(words) > 50:
                words[40] = "other"
            for i, w in enumerate(words):
                with self.engine:
                    if self.stopping:
                        raise InterruptedError
                    if self.bad and self.waiting:
                        self.bad = False
                        self.log("test-bad", slot=j)
                        n = len(self.waiting)
                        for q, v in self.waiting.items():
                            self.log("read-again", seq=q, tokens=v[1])
                            v[1] = 0
                        self.log("chat-pool-wiped", slot=j, chats=len(self.pool), prompt_starts=0, read_again=n)
                        for k in list(self.pool):
                            os.remove(f"{self.dir}/{k}")
                        self.pool = {}
                    self.seats[j]["tokens"] = self.seats[j]["tokens"] + [w]
                    time.sleep(0.0005)
                send({"choices": [{"delta": {"content": ("" if i == 0 else " ") + w}}]})
            send({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            send({"choices": [], "usage": {"prompt_tokens": len(key), "completion_tokens": len(words), "prompt_tokens_details": {"cached_tokens": cached}}})
        except InterruptedError:
            send({"error": {"message": "stopping", "code": "" if self.bug == "no-word" else "server_stopping"}})
        finally:
            with self.lock:
                self.running.discard(j)
                self.waiting.pop(seq, None)
                self.seats[j]["used"] = self.tick()
                self.pending -= 1
                self.quiet = time.time()
                print(f"2026-12-15T08:00:00.000000Z  INFO dsx: done id=x prompt_tokens={len(key)} cached_prompt_tokens={cached} queue_ms={queue_ms}", flush=True)

    def idle(self):
        while True:
            time.sleep(0.05)
            if not self.idle_s or self.pending or self.stopping or time.time() - self.quiet < self.idle_s:
                continue
            with self.engine:
                todo = [j for j, c in self.seats.items() if self.saved.get(j) != c["used"]]
                if todo and self.bug != "no-idle-save":
                    j = max(todo, key=lambda j: self.seats[j]["used"])
                    self.log("idle-save", slot=j, tokens=len(self.seats[j]["tokens"]))
                    if self.bug == "idle-writes-nothing":
                        self.saved[j] = self.seats[j]["used"]
                    elif self.save(j, lambda: self.pending > 0 and self.bug != "deaf") is None:
                        self.log("idle-save-broken-off", slot=j, ms=1)
                    else:
                        self.saved[j] = self.seats[j]["used"]

    def stop(self, *_):
        threading.Thread(target=self.stop_now).start()

    def stop_now(self):
        self.log("stopping", event="server", signal=15)
        self.stopping = True
        while self.pending:
            time.sleep(0.01)
        n = sum(self.save(j) is True for j in list(self.seats)) if self.bug != "saves-nothing" else 0
        self.log("stop-saved", saved=n, flushed=True, ms=9)
        self.log("stopped", event="server", ms=12)
        os._exit(1 if self.bug == "exit-1" else 0)


def serve(argv):
    f = Fake(argv)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("content-length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            self.send_response(200)
            self.end_headers()

            def send(d):
                self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
                self.wfile.flush()
            f.generate(body["messages"], send)
            self.close_connection = True

    signal.signal(signal.SIGTERM, f.stop)
    threading.Thread(target=f.idle, daemon=True).start()
    http.server.ThreadingHTTPServer(("127.0.0.1", f.port), H).serve_forever()


class Script(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dsx-gpu-script-test.")
        self.addCleanup(shutil.rmtree, self.tmp)
        os.mkdir(f"{self.tmp}/bin")
        os.mkdir(f"{self.tmp}/disk")
        for name, text in (("nvidia-smi", '#!/bin/sh\ncase "$*" in *" -l "*) exec sleep 1000;; esac\necho ${FAKE_FREE:-24000}; echo 24000\n'),
                           ("dsx-server", f'#!/bin/sh\n[ "$1" = --help ] && {{ echo "--chat-pool-dir --turn-grow"; exit; }}\nexec {sys.executable} {os.path.abspath(__file__)} serve "$@"\n')):
            with open(f"{self.tmp}/bin/{name}", "w") as f:
                f.write(text)
            os.chmod(f"{self.tmp}/bin/{name}", 0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def run_script(self, *more, bug="", free="24000", **kw):
        a = {"--server": f"{self.tmp}/bin/dsx-server", "--model": SCRIPT, "--rank": SCRIPT, "--out": f"{self.tmp}/out", "--main-gb": "7.5",
             "--aux-gb": "10", "--arena-gb": "0.1", "--port": str(self.port), "--pool-parent": f"{self.tmp}/disk", **kw}
        env = {**os.environ, "PATH": f"{self.tmp}/bin:{os.environ['PATH']}", "FAKE_BUG": bug, "FAKE_FREE": free}
        r = subprocess.run(["bash", SCRIPT, *[x for kv in a.items() for x in kv], *more], env=env, capture_output=True, text=True, timeout=900)
        fails = [l for l in r.stdout.splitlines() if " FAIL " in l]
        self.assertEqual(os.listdir(f"{self.tmp}/disk"), [], "the pool folder is gone")
        return r, fails

    def test_a_sound_server_passes_everything(self):
        r, fails = self.run_script()
        print(r.stdout)
        self.assertEqual((r.returncode, fails, r.stderr.replace("Killed", "").count("rror")), (0, [], 0), r.stderr[-2000:])
        self.assertIn("5 loads", r.stdout)

    def test_each_fault_is_found(self):
        for bug, tests, line in (("forgets", "restart", "the start found at least 5"), ("other-text", "restart", "NOT equal from character"),
                                 ("exit-1", "restart", "exit code 1, not 0"), ("saves-nothing", "restart", "all five conversations were saved"),
                                 ("no-word", "restart", "told to send it again"), ("no-idle-save", "restart", "broke it off"), ("deaf", "restart", "broke it off"),
                                 ("idle-writes-nothing", "restart", "were saved while the server was idle"),
                                 ("unsaved", "wait", "had to wait on disk")):
            with self.subTest(bug):
                shutil.rmtree(f"{self.tmp}/out", ignore_errors=True)
                r, fails = self.run_script("--tests", tests, bug=bug)
                self.assertTrue(0 < r.returncode <= 100 and any(line in f for f in fails), f"{bug}: {r.returncode}\n" + "\n".join(fails) + r.stderr[-1500:])

    def test_it_refuses_to_start(self):
        for kw, more, why in (({"--port": "8090"}, [], "live servers"), ({"--ctx": "65536"}, [], "too small"), ({"--main-gb": "1"}, [], "no room for four"),
                              ({"--pool-parent": "/nowhere"}, [], "no folder to write in"), ({"--server": "/bin/true"}, [], "has no --chat-pool-dir"),
                              ({"--out": f"{self.tmp}/disk"}, [], "exists"), ({"--out": os.path.expanduser("~/.cache/dsx-gpu-script-test")}, [], "live folder"),
                              ({}, ["--tests", "what"], "unknown test"), ({}, ["--what"], "FIVE LOADS")):
            r, _ = self.run_script(*more, **kw)
            self.assertEqual((r.returncode, why in r.stdout + r.stderr), (120, True), f"{kw} {more}: {r.stdout}{r.stderr}")
        for name in ("dsx-conv-1-2-3.idx", "strata-conv-1-2.idx"):  # somebody's pool
            pool = tempfile.mkdtemp(dir=self.tmp)
            open(f"{pool}/{name}", "w").close()
            r, _ = self.run_script(**{"--pool-parent": pool})
            self.assertEqual((r.returncode, "holds saved conversations" in r.stderr, os.listdir(pool)), (120, True, [name]), r.stdout + r.stderr)
        r, fails = self.run_script(free="9000")  # another program holds a GPU
        self.assertEqual((r.returncode, len(fails), "MiB free" in r.stdout), (120, 1, True), r.stdout + r.stderr)


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(sys.argv[2:])
    else:
        unittest.main()
