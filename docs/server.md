# NVIDIA server configuration

Normal model inference requires `--model`; the remaining settings have defaults. `--mock` runs the deterministic
fixture engine without model weights; supply `--tokenizer` for that mode.

**Model files**

| | |
|---|---|
| `--model` | the model GGUF; for a model in shards, the first one (the others load from beside it) |
| `--engram` | directory with the official checkpoint's Engram shards (`model-00047/00048-of-00048.safetensors`), or a GGUF holding the table; default: the table in the model GGUF |
| `--tokenizer` | the official `tokenizer.json`; default: the one stored in the model GGUF |
| `--overlay` | a GGUF of replacement tensors laid over the model's, such as an [uncensored overlay](overlays.md) (env `DSX_OVERLAY`) |
| `--rank` | expert hotness order (`expert-rank.json` in the quant repo) |
| `--vision` / `--no-vision` | image input (default: `vision.safetensors` beside the model); `--no-vision` for text only |
| `--vision-max-tokens` | most tokens one image may cost (default 1024, DeepSeek's `vision_max_n_token`); larger images are scaled down to fit. Higher keeps more detail but goes past what the model was tuned on (env `DSX_VISION_MAX_TOKENS`) |

**Server**

| | |
|---|---|
| `--host`, `--port` | listen address (default `127.0.0.1:8090`) |
| `--api-key` | require this key (`Authorization: Bearer <key>` or `x-api-key`; env `DSX_API_KEY`) |
| `--model-name` | model id reported by `/v1/models` (default `deepseek-v4.1-flash`) |
| `--ctx` | context window, prompt + generated tokens (default 32768) |
| `--max-tokens` | generation cap when a request sets none (default 8192) |

**Sampling defaults** (a request's own fields override them)

| | |
|---|---|
| `--temperature`, `--top-p` | default 1.0 and 1.0, the model's recommended sampling |
| `--hesitation-penalty` | logit penalty on hesitation tokens ("Wait", "But", ...) while reasoning; 0 = off (default) |

**Memory** (dsx places experts on the GPUs automatically; [expert placement](placement.md) lists the overrides)

| | |
|---|---|
| `--arena-gb` | RAM for experts the CPU computes (default 0; ~110 on 128 GB) |
| `--chunk` | prefill tokens per pass (default 4096); smaller leaves more VRAM for experts |
| `--cache-sessions N` | conversation lineages kept for prefix reuse, including the active one (default 1). `1` is the existing single-lineage fast path with no host parking; `>1` parks inactive lineages in the host cache so `A -> B -> A` resumes instead of prefilling from token 0 |
| `--session-cache-gb X` | hard budget for the host cache of inactive lineages, decimal GB (default 8). Admission bounds committed arena bytes and the logical host payload (arena extents, saved logits, Engram histories); exceeding it degrades the hit rate, never correctness. Ignored by `--cache-sessions 1` |
| `--prefix-anchor-tokens N` | sparse prefix-anchor interval in prompt tokens for multi-session mode (default 16384; `0` disables anchors). A second agent sharing a long system/tools prefix replays only the divergent tail from an earlier anchor |
| `DSX_GPUS=0,2` | use only these GPUs (all by default) |

Multi-session cache architecture and state audit: [session-cache.md](session-cache.md). Runtime validation was
performed locally; benchmark numbers are not part of this change.

**Several conversations at once**

With `--parallel N` up to N conversations run side by side, taking turns token by token. Each one's slot holds its
compressed K/V rows on the main GPU for the whole `--ctx` (0.84 GB at 262,144 tokens), taken from the expert store. With
`--turn-grow` a slot takes memory only for the tokens it has.

| | |
|---|---|
| `--turn-grow` | conversation slots take GPU memory as their conversations grow: about 68 MB plus 3.2 KB a token. Off by default. Refused with `--turn-static`, `--cache-sessions` above 1, `--turn-park-gb 0` and without `--parallel` 2 or more |
| `--turn-piece-mib N` | the main GPU's expert store is cut into pieces of this size (default 256) and gives them to conversations one at a time. No expert straddles two pieces, so each leaves up to one expert's size unused; the load prints the total |
| `--turn-grow-tokens N` | tokens a slot grows by at a time (default 8192, about 25 MiB) |
| `--turn-reserve-mib N` | GPU memory conversations leave free (default 1024). The image encoder works in it: about 550 MB for a moment at 1,024 tokens an image, more with a higher `--vision-max-tokens` |
| `--turn-store-floor X` | share of the pieces the experts keep while a conversation could wait instead (default 0.6); lowered at load when one conversation at the full `--ctx` would not fit otherwise |
| `--turn-wait-limit-s N` | how long a conversation may wait for GPU memory before its request fails (default 1800), counted from when it began to wait, also when it was already writing |

When a conversation needs memory and less than the reserve would stay free, it gets it from, in this order: a store piece
above the floor; the conversation idle longest, which goes to disk (`--turn-park-gb`) and comes back when it is asked
again; and if every other conversation is running, the one that needs the memory goes to disk itself (with
`--chat-pool-dir` into that folder, where nothing removes it while it waits), waits for a slot
and goes on where it stopped. Its client sees a pause. Only when no memory comes free within
`--turn-wait-limit-s` (another program holds it, say) does the request fail, with an error that says so; what the
conversation had read and written stays on disk, and the same request goes on from there. An image is encoded only with the whole reserve free.

Waiting conversations take turns, the longest wait first. A conversation that runs alone may go below the floor and into
the reserve, with others waiting only for its first two minutes; below the floor it then lets them go first. One that
does not fit beside the others may be passed by smaller ones for a minute, then nobody sits down before it. One that did not
fit even with nobody running holds no one up for the next 10 minutes: the others neither make way nor wait behind it, and
it is tried again every second, which moves nothing as long as there is not enough for it, and the store takes its pieces
back meanwhile. The log has a
line (`still-waiting`) for every minute a conversation waits. The store takes its pieces back when conversations have been
idle for `--turn-idle-release-s`; when none holds memory any more the log says `seats-at-rest` with the free memory.

`DSX_SEAT_LOG_ALL=1` logs every step instead of one line every 5 s.
`DSX_SEAT_TEST_PARK=4096,+150` (tests only) sends a conversation to disk once after 4,096 prompt tokens and once after
writing 150.

Experts that move between GPU and CPU compute slightly differently there, so a greedy answer can differ between a run
with the option and one without. GPU tests: `bench/growing-seats-gpu-tests.sh`.

**Conversations kept across restarts**

With `--parallel` a conversation that loses its slot waits on disk, but by default only as long as the server runs. With
`--chat-pool-dir` it stays in that folder, and the next start of the same build with the same model and settings goes on
from it. What is still in a slot when the server stops is saved then.

| | |
|---|---|
| `--chat-pool-dir DIR` | folder for the conversations and for shared prompt starts (instead of `--prefix-disk-dir`). It must exist and belong to this server alone: a missing folder, for example an encrypted container that is not mounted, means that nothing is saved in this run. It is never created. Refused without `--parallel` 2 or more and with `--prefix-disk-dir` |
| `--chat-pool-gib N` | size limit of the folder in GiB, prompt starts included (default 24). `--prefix-disk-gb` is the limit of the prompt starts, those of all builds together |
| `--stop-save-s N` | time for a planned stop, from the signal (default 45) |
| `--idle-save-s N` | save the conversations in the slots once the server had no request for this long (default 60; 0 = only when they lose their slot or the server stops) |

A saved conversation has an index, written last, and every file has a checksum; what does not pass is removed and the
prompt is read normally; a damaged rewind point costs only itself. A conversation that was loaded stays on disk until a
newer copy of it is complete and flushed to the disk, which happens in the background. One whose prompt was only partly
read replaces no finished one. If the folder cannot be used in a run, a conversation that has to wait for GPU memory is
read again from its tokens. If a save
fails, an idle conversation keeps its slot and is tried again twice, a minute apart. If the model ever produces invalid
numbers, the saved conversations and prompt starts of this build are removed.

After `--idle-save-s` without any request each conversation in a slot that changed since it was last saved is written,
the one used last first. It keeps its slot. A crash, a kill or a power loss then costs what came after the last such
pause. A request that arrives breaks the save off; that conversation is written at the next pause.

With the option SIGTERM and SIGINT are a planned stop. The engine ends its current step (one token or one prompt chunk),
the replies in progress end, every conversation in a slot that changed since it was last saved is written, the one used
last first, and the server exits with 0. A conversation whose prompt was still being read is saved as far as it got; the
same request sent again reads only the rest. The same holds for one that was waiting for GPU memory. After `--stop-save-s` the server exits with what is saved, about 3 s later
at most; a second signal ends it at once. Whatever stops the server must wait longer than that: `TimeoutStopSec` of its
systemd service, `unloadTimeout` of llama-swap and the `TimeoutStopSec` of llama-swap's own service. Without
`--chat-pool-dir` a signal ends the process at once, as before.

A client can tell a reply that a planned stop cut off from a finished one:

| | |
|---|---|
| streamed, `/v1/chat/completions` | last event `{"error": {"message", "type": "server_error", "code": "server_stopping"}}`; no `finish_reason`, no `[DONE]` |
| streamed, `/v1/messages` | `event: error` with `overloaded_error`; no `stop_reason`, no `message_stop` |
| streamed, `/v1/responses` | `event: error` with code `server_stopping`; no `response.completed` |
| not streamed, or a new request during the stop | HTTP 503 with `Retry-After: 120` |

A stop without the option, a crash or a kill breaks the connection in the middle of the stream, without any last event.

At the start, every 10 minutes while nothing runs and before each write, these go, in this order: files left unfinished
for an hour; conversations of other builds, 3 days after that build was last used; what was not used for 14 days; and
when the folder is over its limit or the write would leave less than 4 GiB free, what was unused longest, where a
conversation that never came back counts three times older. Within its 3 days another build keeps its newest 8 GiB even
when room is short, so a start with a wrong build cannot cost all conversations; what it has beyond that is the first to
make room. If a conversation does not fit, the log says `chat-pool-full`. Files with other names are never touched.

If flushing a file takes longer than 10 s and a request needs the room, the log says `chat-pool-stuck`: the server goes
on without the folder, saving and loading nothing, until the disk has caught up (`chat-pool-answers`).

`DSX_POOL_TEST_BAD=1` (tests only) takes one token, written while another conversation waits for GPU memory on disk, for
one with invalid numbers. GPU tests: `bench/chat-pool-gpu-tests.sh`.

**Speed**

| | |
|---|---|
| `--defer-rank R` | add the CPU's lower-ranked experts (router rank R or lower, 0 = best of 6) one layer later instead of waiting for them. T16 decode eval: KL ~0.208 → 0.237 at R=3; R=2/1 raised it to 0.260/0.306 and were rejected. Off by default; the quick start opts into R=3. Speed depends on build and text; see [measurement status](current-state.md) |
| `--dspark DIR` | speculative decoding with the checkpoint's draft layers (`dsx fetch-mtp DIR`). Off by default; drafts only while the answer repeats its prompt or itself and only while that measures faster. Reference machine: code +7 %, prose −0.8 %; see [dspark.md](dspark.md) |
| `--loop DIR`, `--loop-passes N` | the Looped-DeepSeek-V4.1 adapter. Off by default; its gain is a LoRA that one pass (`DSX_LOOP_FOLD=1`) or a merged overlay gets at stock speed; see [looped.md](looped.md) |

Settings by machine (the flags are explained in [expert placement](placement.md)):

| Machine | Flags |
|---|---|
| 2x 24 GB GPU, 128 GB RAM | `--arena-gb 110` |
| 2x 24 GB GPU, both PCIe x16, 150+ GB RAM | `--arena-gb 135` |
| 1x 32 GB GPU, 128 GB RAM | `--main-gb=-2.0 --arena-gb 80`, `DSX_ADAPT=0` |

## Thinking

Thinking is on by default, at high effort. A request turns it off or sets the effort:

| | OpenAI API (`/v1/chat/completions`) | Anthropic API (`/v1/messages`) |
|---|---|---|
| Thinking off | `"reasoning_effort": "none"` or `"thinking": {"type": "disabled"}` | `"thinking": {"type": "disabled"}` |
| Effort | `"reasoning_effort"`: `low` (or `minimal`), `high` (or `medium`), `xhigh`, `max` | `"output_config": {"effort": ...}`: `low`, `high` (or `medium`), `xhigh`, `max` |

