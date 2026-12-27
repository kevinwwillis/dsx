#!/usr/bin/env python3
"""The memory check of growing-seats-gpu-tests.sh (client part: warm, rest) on made-up logs. No GPU, no server.
Run: python3 bench/test_growing_seats_gpu_tests.py"""
import contextlib, io, os, re, sys, tempfile, unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "growing-seats-gpu-tests.sh")
PIECE, GB = 256 << 20, 10**9


class Run:
    """A server's log and nvidia-smi's samples, written as the test goes; `client` is the script's own code."""

    def __init__(self, folder):
        self.dir = folder
        src = re.search(r"<<'EOF'\n(.*?)\nEOF\n", open(SCRIPT).read(), re.S).group(1)
        src = src.rsplit('\n{"question"', 1)[0]
        argv, sys.argv = sys.argv, ["client", "1", folder, folder + "/RESULT.txt"]
        self.client = {}
        exec(compile(src, "client.py", "exec"), self.client)
        sys.argv = argv
        self.client["time"] = type("T", (), {"sleep": staticmethod(lambda s: None), "time": staticmethod(lambda: 0.0), "strftime": staticmethod(lambda f: "1:00:00 PM ")})
        self.write("server.out", f'x event="turns" action="growing-seats" store_pieces=27 piece_bytes={PIECE} free_bytes={2300 * 10**6} ledger_bytes={21 * GB}\n')
        self.write("gpu.csv", "timestamp, index, memory.used [MiB], memory.free [MiB], utilization.gpu [%]\n")
        self.smi(20000)

    def write(self, name, text):
        with open(f"{self.dir}/{name}", "a") as f:
            f.write(text)

    def smi(self, used):
        self.write("gpu.csv", "".join(f"t, {g}, {used + g} MiB, 1 MiB, 0 %\n" for _ in range(8) for g in (0, 1)))

    def settle(self, free, ledger, out, used):
        """A conversation ran and everything came to rest."""
        self.write("server.out", 'x event="turns" action="seat-grew" slot=0\n'
                   f'x event="turns" action="seats-at-rest" free_bytes={free} ledger_bytes={ledger} store_pieces={27 - out} store_pieces_total=27 steps_total=1\n')
        self.smi(used)

    def check(self, warm, end):
        """The script's verdicts when the warm-up leaves `warm` and the test `end`: (free, ledger, pieces out, MiB used)."""
        def ask(name, messages, max_tokens=200):
            self.settle(*warm)
            return {"name": name, "text": "yes", "usage": {}, "error": None, "finish": "stop", "cached": 0}

        self.client["ask"] = ask
        with contextlib.redirect_stdout(io.StringIO()):
            self.client["warm"]()
            assert self.client["count"]("seat-grew") == 0, "the warm-up's events count for no test"
            if end:
                self.settle(*end)
            self.client["rest"]()
        return [line for line in open(self.dir + "/RESULT.txt") if " FAIL " in line]


class MemoryCheck(unittest.TestCase):
    # the driver set up 150 MB at the first prompt: less free than after the load (2,300 MB; 20,000 MiB used)
    WARM = (2150 * 10**6, 21 * GB, 0, 20150)

    def fails(self, warm, end):
        with tempfile.TemporaryDirectory() as d:
            return Run(d).check(warm, end)

    def test_what_the_first_prompt_sets_up_is_no_leak(self):
        self.assertEqual(self.fails(self.WARM, self.WARM), [])

    def test_memory_lost_after_the_warm_up_is_a_leak(self):
        free, ledger, out, used = self.WARM
        f = self.fails(self.WARM, (free - 100 * 10**6, ledger, out, used + 101))
        self.assertEqual(len(f), 3, f)  # free memory, both GPUs
        f = self.fails(self.WARM, (free, ledger + 2 * 10**6, out, used))
        self.assertTrue(len(f) == 1 and "ledger" in f[0], f)

    def test_pieces_of_the_store_are_accounted_for(self):
        free, ledger, _, used = self.WARM
        one_out = (free + PIECE, ledger - PIECE, 1, used - 256)
        self.assertEqual(self.fails(self.WARM, one_out), [])
        self.assertEqual(self.fails(one_out, self.WARM), [])
        # a piece given up whose memory did not become free
        self.assertTrue(self.fails(self.WARM, (free, ledger - PIECE, 1, used)))

    def test_seats_that_never_come_to_rest_fail(self):
        with tempfile.TemporaryDirectory() as d:
            r = Run(d)
            settle = r.settle
            r.settle = lambda *a: (settle(*a), r.write("server.out", 'x event="turns" action="start" seq=1\n'))
            self.assertTrue(r.check(self.WARM, None))


if __name__ == "__main__":
    unittest.main(warnings="ignore")
