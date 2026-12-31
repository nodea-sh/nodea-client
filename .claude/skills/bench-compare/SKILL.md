---
name: bench-compare
description: Benchmark the inference engine on the current branch against main (or any ref) and report whether it got faster, slower or changed its output. Use after changing anything under src-tauri/crates/nodea-inference that can affect speed or memory (decode loop, context, sampling, caching, batching, speculative decoding, engine settings, llama-cpp-4 bumps), before opening a PR for such a change, or when the user asks "is it faster", "compare with main", "benchmark this branch" or "did this regress".
---

# Compare inference performance: branch vs main

`scripts/bench_compare.py` builds `nodea-bench` in release for a base ref and
for the head (the working tree by default, uncommitted changes included), runs
both on the same model, alternating base and head for several rounds, and
prints a markdown report. Both sides are measured by the **same harness**: the
working tree's `src/bin/nodea-bench.rs` is copied into the base checkout. It
uses only the crate's public API.

## 1. Preconditions

- Run from the nodea-client repo root. Nothing else heavy should be running:
  builds, other benchmarks, a video call. On a laptop, be on mains power.
- The test model must be fetched:
  `cd src-tauri && cargo run -p nodea-inference --bin fetch-test-models -- --only tools`.
  Models live in `$NODEA_TEST_MODELS_DIR` (default `.cache/test-models`);
  check that variable before assuming a model is missing.
- GPU: macOS builds Metal automatically. On Windows or Linux, pass
  `--features vulkan` for a GPU run; without it the run is CPU only. Say which
  one you ran.

## 2. Choose model and scenarios

- **Quick check (default):** `--model tools` (Qwen3-0.6B, about 2 minutes once
  built). Use it to spot regressions and output changes.
- **Realistic numbers:** a 4–8B Q4 GGUF, `--model /path/to/model.gguf`. Ask the
  user for a path if none is known. Small models exaggerate per-token overhead
  and understate prefill and memory effects.
- Scenarios (`--scenarios a,b`; default all):

| Scenario | Measures | Watch it for |
| --- | --- | --- |
| `prefill` | prompt tok/s (4 × ~1.4k-token prompts, 1 output token) | Gap 8 (threads, flash attention, KV type), Gap 9 |
| `decode` | output tok/s (short prompt, 256 tokens) | Gap 4 (speculative), Gap 8 |
| `single` | one ~450-token request end to end | general |
| `multi_turn` | 10 turns with a growing scripted history | Gap 2 (prefix cache): first update ms and wall s should drop |
| `tool_loop` | 5 agent steps with tools and growing tool results | Gap 2, Gap 7 |
| `agent_replay` | a coding agent's session: ~6k-token system prompt and tools, then 8 turns of growing history (tool call, tool result, user message); TTFT per turn and in total | Gap 2 (prefix cache): turns 2-8 TTFT should drop, turn 1 stay `~` |
| `concurrent_1`, `concurrent_4`, `concurrent_8` | 1, 4 or 8 requests at once | Gap 1 (batching): TTFT p95 and wall s down, output tok/s up |
| `decode_drop` | only when named: decode tok/s around token 100 and token 8,000 of one 8,192-token reply. Needs `--n-ctx` above 8,192; if the model stops early, ban its end tokens with `--end-tokens ID,ID` | per-token cost that grows with the reply |
| `kept_caches` | only when named: three ~6k-token conversations, each kept on a lane, then `concurrent_1`'s request alone (turn 4). Needs `--n-ctx 32768` for four lanes. Run `--scenarios concurrent_1,kept_caches --reasoning` with `nodea-bench` and compare turn 4's first update with `concurrent_1`'s | what kept conversations cost a lone request |
| `one_off` | only when named: unrelated prompts of about 33, 165, 375 and 600 tokens (turns 1-4), and one of 570 that is nearly all system message (turn 5) | what the prefix cache costs a prompt that reuses nothing: every turn should stay `~`, except turn 5 on a hybrid model (5-9% later: it saves two checkpoints) |
| `(load)` row | model load seconds | Gap 3 |

## 3. Run

```bash
scripts/bench_compare.py run --model tools                    # working tree vs main
scripts/bench_compare.py run --model tools --base origin/main --head my-branch
make bench-compare MODEL=tools BASE=main ARGS="--scenarios decode,multi_turn"
```

Useful flags: `--rounds N` (default 3), `--repeats N` (default 3),
`--n-ctx N` (default 8192, what a node loads today), `--gpu-layers N`.

- The first run per side compiles llama.cpp into that side's worktree
  (`.cache/bench/worktrees/{base,head}`, own target dir). That takes several
  minutes. Later runs are incremental. Run it in the background and wait for it
  to finish.
- Results go to `.cache/bench/<timestamp>/`: `report.md`, the raw JSON per side
  and round, and a stderr log per run. To re-render a report from JSON:
  `scripts/bench_compare.py report --base base-r*.json --head head-r*.json`.

## 4. Read the report

- `better` / `WORSE`: the change in the median is larger than the runs' spread,
  and larger than 5% (10% for memory and load). `~`: indistinguishable from
  noise. An A/A run of identical builds on an M3 Pro moves single-request rows
  by up to about 9% while staying `~`. Do not report a `~` row as a gain.
- If an expected improvement shows `~`, rerun with `--rounds 5`, or on a bigger
  model, before concluding there is none.
- **Greedy outputs** compares output hashes per request, for the same session,
  head against base:
  - `same`: behaviour unchanged. This is the expectation for pure performance
    work (Gaps 1, 2, 3, 8; speculative decoding must also be output-identical
    under greedy).
  - `CHANGED`: the branch changed what the model says. That is a bug unless the
    change was meant to alter output (for example Gap 5 sampling defaults, a
    template fix or a llama-cpp-4 bump). Reusing the prefix cache up to another
    token can also change a word in a follow-up turn, which is accepted. Investigate with
    `make infer MODEL=tools REQ=...` on both sides before reporting.
  - `vary between runs`: a side is not deterministic with itself (for example
    concurrent requests on GPU), so a difference proves nothing.
- Errors listed under **Errors** mean requests failed; the comparison is not
  valid until they are fixed.

## 5. Report to the user

Give the model, the machine, GPU or CPU, and rounds × repeats. Paste the
table, then two or three lines of interpretation: what improved, what
regressed, whether outputs stayed the same, and anything you would rerun.
Never present `~` rows or tiny-model numbers as the expected production gain.

## Measure a server instead of the engine

`nodea-bench --endpoint http://127.0.0.1:PORT/v1 --served-model NAME --pid PID`
sends the same requests to any server speaking the OpenAI chat API, for example
a backend with a node behind it, and writes the same JSON. The API key comes
from `NODEA_BENCH_API_KEY`. To compare the engine with it, run the engine with
`--reasoning` (a server streams the model's reasoning, so its first update comes
earlier) and the server's context size as `--n-ctx`.

## Limits of what it measures

- Only what a caller of the engine sees: when streamed updates arrive, and the
  final token counts. Hidden reasoning (Qwen3's `<think>`) streams nothing, so
  for reasoning models "first update ms" is close to the whole request. Raw
  speed comes from `prefill` and `decode`, which count every token.
- On Metal, CPU work per token that is shorter than the GPU's time per token is
  hidden: llama.cpp's decode returns before the GPU finishes. A 3 ms per-token
  CPU cost did not show on Qwen3-0.6B; 10 ms did (decode −67%).
- Every scenario except the raw-speed ones also gets `TTFT p50 ms` and
  `TTFT p95 ms` rows, taken over all requests of a round: one value per round.
  With few requests per round, p95 is close to the slowest request.
- `concurrent_*` call the engine directly. A loaded model has one context and
  runs requests one after another, so before Gap 1 the N-th request waits for
  the N−1 before it: TTFT p95 is mostly time in line.
- Each measured run starts its conversations with "Session <k>.", so runs
  cannot reuse each other's prompts from a cache, while run k is identical on
  both sides.

## When the harness does not compile on the base

If the branch changes the engine's public API (for example Gap 1's
`Engine::submit`), update `nodea-bench.rs` on the branch to the new API. The
base then cannot compile it. Once main has a `nodea-bench.rs` with the same
JSON `SCHEMA`, run with `--base-harness own`: the base builds with its own copy.
If `SCHEMA` differs, bump it deliberately and say so in the report; numbers
across schemas are not comparable.
