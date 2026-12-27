# Engram rows of batched decode steps on the persistent gather threads (2026-12-18 3:05 PM ET)

Host-side change and host-side receipts only. Nothing here ran on a GPU: the effect on decode speed and on the
`DSX_EVPROF` line `engram exposed wait` is **not measured yet**. Branch `wave5-async-engram`, from `e3ae65b`.

## What was slow

DeepSeek-V4.1-Flash-1214 has Engram at layers 1 and 14 (`deepseek41.ple.layers = [1, 14]`, 4-grams, 8 heads:
24 rows of 256 per layer per token). Its lookup table is `per_layer_token_embd.weight`, 768,022,850 rows of
144 bytes (IQ4_NL), 110.6 GB in a memory-mapped file. On the 128 GB reference machine with an 85.8 GB pinned expert
arena, 256 KiB of it was in the page cache when checked: a row is an NVMe read almost every time.

Before this change the three decode paths gathered rows differently:

| Path | Gather | Starts |
|---|---|---|
| one token (`step`), `DSX_ENGRAM_PERSIST=1` | 4 persistent threads on the helper CPUs, both layers published at once, layer 1's rows first | before layer 0 is enqueued |
| batched chat step (`step_batch_chats`, 2-4 conversations) | a new thread per step; per Engram layer, one after the other, up to 32 more new threads over the layer's distinct rows; rows returned in a `Vec`, uploaded from pageable memory with a stream synchronization | see below |
| verify pass (`verify_step_causal`, 2-4 rows) | the same as a batched chat step | see below |

Two things made the batched paths late:

1. The per-step thread is created by the engine thread, which is pinned to one CPU (`DSX_MAIN_CPU`). A new thread
   inherits that mask and the code never widens it, so it shares the engine thread's CPU and first runs when the
   engine thread stops: in a step, when it blocks waiting for the rows at layer 1. The gather does not overlap
   layer 0's host work at all.
2. Each layer then costs the creation and teardown of 24-32 threads around roughly 0.7 ms of reads.

## What changed

With `DSX_ENGRAM_PREFETCH` (on by default) and `DSX_ENGRAM_PERSIST=1`, a batched chat step and a verify pass publish
every row's history to the same persistent threads as soon as the histories are known, before the pass uploads
anything. The threads stage all Engram layers' rows, layer 1's first, in the pinned buffer the one-token step
already used (`[layer][token][24][256]` f32). At each Engram layer the pass waits for that layer only and queues
one asynchronous copy from the pinned buffer. No kernel, launch argument or device buffer changed.

`DSX_ENGRAM_PREFETCH_STEP=0` restores the previous decode behavior call for call and leaves the prompt-chunk
prefetch of 2026-10-26 on; `DSX_ENGRAM_PREFETCH=0` turns both off, as it always turned the prompt one off.

Invariants:

- **One writer at a time.** A publication is its own job (row ids, claim index, per-layer counts). `publish`
  takes `&mut self` and first waits, bounded, for every row of the previous job. A thread still inside an older
  job holds that job, whose rows are all claimed, so it cannot claim or misplace a row of the next one even when
  the next one has another token count.
- **A layer is read only when complete.** The pass reads layer `l`'s bytes after `wait(l)` saw all of its rows
  counted; the later layer may still be written, in bytes that do not overlap.
- **Staging is not rewritten under a queued copy.** Every copy out of the staging buffer is followed by a mark
  on the main stream. Before each publication the engine waits, bounded, until the stream has passed the last
  mark (`StageGuard`). It does not rely on the previous step having ended with a synchronization. A copy whose
  mark could not be recorded, or that is still queued after 10 s, is an error that stops the engine rather than
  a wait or an overwrite.
- **Failures end the step, not the process.** A gather thread that panics, or rows that do not arrive within
  10 s, poison the gather: the waiting step returns an error at once and later steps are refused.
- **Dropping the gather is bounded.** It waits up to 10 s for its threads to leave (100 ms when it was already
  poisoned), joins the ones that left and detaches one still inside a row read; that thread keeps the row source
  and the staging buffer alive until it ends and takes no further row.
- **The per-token helper never outlives its step.** Without `DSX_ENGRAM_PERSIST=1` the one-token step's helper
  thread is joined on every way out of the step, an error before the first Engram layer included.
- **No thread per step.** The gather threads are created once and joined on drop.

## Receipts (no GPU)

Real model and table on the reference test machine (Ryzen 9 3950X, Samsung 9100 PRO), idle CPUs 17-22 and 25-30 while the
production server was loaded but not decoding. Logs in this folder; the tests are in `nvidia/tests/engram_gather.rs`
and `nvidia/src/gpumodel/prefill/chats.rs` (ignored by default, paths by environment variable).

**Same rows, same order, same bits.** `real_model_engram_rows_match_per_pass_gather_bit_for_bit`: against the
previous code itself (`gather_histories`, `prefetch_into`), 5,760 rows of batched chat steps (1-4 rows), 6,912 rows
of verify passes (2-4 rows) and 2,304 rows of one-token steps, both Engram layers: identical bit patterns.

**Time until the rows are ready** (`real-table-cold-latency.log`, 60 passes each, rows never read before, the
calling thread pinned to one CPU and busy for 300 us first, microseconds from the start of the pass):

| Rows in the pass | Gather | Per-step thread first runs | Layer 1 rows ready, median / p90 | Layer 14 rows ready, median / p90 |
|---:|---|---:|---:|---:|
| 2 | threads per step (before) | 324 | 2,212 / 3,020 | 3,207 / 3,549 |
| 2 | persistent threads | | 642 / 752 | 712 / 846 |
| 4 | threads per step (before) | 322 | 2,608 / 4,154 | 4,663 / 5,174 |
| 4 | persistent threads | | 771 / 965 | 916 / 1,185 |

With the calling thread not busy the per-step thread first ran after 53-60 us; busy for 300 us, after 322-324 us:
it waits for the caller's CPU. The "before" rows used 12 idle CPUs for the per-layer threads; the server spreads
them over all 32, 16 of which hold the expert pool, the engine thread and the coordinator.

For scale: a 4-conversation step measured 47.33 ms over 40 layers on the same build family, about 1.2 ms per
layer, and its `engram exposed wait` was 2.56 ms per step. Whether the persistent gather's 0.77 ms now fits
behind layer 0 in the server is what the GPU run has to show.

**Where a cold read's time goes** (`real-table-fault-latency.log`): one row by page fault costs 82-86 us when the
drive read something within the last 3 ms, 151 us after 10 ms, and 463-500 us after 25 ms or more without a
read, also when the reading thread spins instead of sleeping. A read-ahead request (`madvise WILLNEED`) costs
6-8 us per row. The cause of the idle penalty was not found: the drive's power-state table moves to a
non-operational state only after 100 ms (exit 12.5 ms), and link power management (ASPM L1) is off. It sets a
floor near 0.5 ms under every step's gather, one-token steps included.

**Kernels** (`fatbin-check.txt`): no file under `nvidia/src/kernels` changed. The kernel image built here
(`1bb48355...`, 10,435,040 bytes) is not byte-identical to the `e3ae65b` freeze's (`a06da23c...`, 10,436,344 bytes):
each holds the absolute source directory of its own worktree. Their disassembly (`cuobjdump -sass`, 575,907 lines,
sm_86 and sm_120) and resource usage (`cuobjdump -res-usage`, 209 kernels per architecture) are identical.

**Offline suites** (release, `CUDA_VISIBLE_DEVICES=""`, one test thread; `dsx-core` from job `local#3982` on the
first revision, which the follow-up below did not touch, the other two rerun on the follow-up):

| Suite | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `dsx-core` | 60 | 0 | 0 |
| `dsx --features cuda --lib --bins` | 317 | 0 | 3 |
| `dsx --features cuda --test engram_gather` | 14 | 0 | 3 |

Ignored: the parity test above and the two real-table benches (run by hand for these receipts), the older
`gather_latency` bench, and two helper tests of the chat pool that only run as child processes. New here: 8
`StageGuard` and flag tests in the library suite, 8 tests of the batched gather in `engram_gather` (parity with
the per-step threads, capacity, thread reuse and join, panic, abandoned gather, stuck gather, layer order, staging
under a queued copy).

## Review follow-up (2026-12-18 3:16 PM ET)

Two gaps that were in the code before this branch, found by the blind review of `a109ba9`, closed here:

- Dropping a gather that had not been poisoned joined its threads without a bound, so a pass that failed before
  its `wait` could hang the drop on a thread inside a row read. The drop is now bounded as described above.
  `drop_of_an_unpoisoned_gather_with_blocked_threads_is_bounded` fails against the old join (checked by putting
  the old join back once) and passes now.
- Without `DSX_ENGRAM_PERSIST=1`, an error before the first Engram layer dropped the helper thread's handle and
  left the thread running. It is now joined on every way out of the step (`JoinOnDrop`, 3 library tests).

Also new: `batch_of_five_tokens_fills_240_of_256_rows`, the largest publication this model's shape allows.
The real-model parity test was rerun on this revision: the same 14,976 rows, bit-identical.
