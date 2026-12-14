# qwengine-dual-sparks

This is a fork of [satellitedown/qwengine](https://github.com/satellitedown/qwengine), a C++20 and CUDA inference engine for Qwen4-35B-A3B. Upstream runs the model on one Blackwell GPU. This fork adds tensor parallelism across two NVIDIA DGX Spark machines (GB10, `sm_121a`, 128 GB unified memory each), a continuous-batching scheduler, and a 1,048,576-token context window. The single-GPU `sm_120a` path (RTX 5090, RTX PRO 6000) is kept but was not re-tested for this fork; see the upstream README for it.

## What the fork adds

- TP=2 across two Sparks over both ConnectX-7 ports. A custom `libibverbs` RoCEv2 transport does the AllReduce, and decode runs it inside CUDA graphs. Prefill AllReduce is bit-exact BF16 and pipelines the transfer behind the kernel that produces it.
- A paged K8V8 KV cache with 64-token pages, plus a radix prefix cache that also stores Gated DeltaNet state checkpoints. Eviction weighs access frequency (a TinyLFU sketch) so long one-off prompts do not flush hot multi-turn sessions.
- Continuous batching for up to 32 running requests. The scheduler alternates decode with prefill work and packs compatible prompt tails, including cache hits. Long prefills use 256-token chunks during decode and `--prefill-chunk` when running alone.
- Sparse attention reuses the scoring work for shared prefix blocks. Each request still scores its own suffix. The two ranks split long index scans.
- DFlash2 speculative decoding at TP=2, with a 49,152-row draft head and a 512-token prompt supplement. Eligible single requests can verify a tree of 3 to 8 nodes. When one request copies a passage, the GB10 pair can verify up to 15 matching tokens in a single step. Both ranks must use the same build and prompt lookup settings. `QWENGINE_SPEC_TREE=off` disables tree verification.
- `response_format` with `json_object` and `json_schema`. Verification follows the grammar through each draft token, including a token that ends reasoning and starts the answer.
- `tool_choice` set to `required` or a named function is enforced by logit masking. Also `repetition_penalty`, a `thinking_budget` that closes the reasoning block before the limit, and parallel tool calls.
- Recurrent-depth looping (`--loop`) at TP=2. With `--loop-xhigh-only`, requests run one pass unless they ask for `reasoning_effort: xhigh` or set `loop_depth`.
- Qwen4-VL image input with 3D mRoPE. Both Sparks share the vision encoder's attention and feed-forward work. The scheduler can serve text between portions of a large image. Once prefill finishes, the engine releases the BF16 patches and keeps resized RGB pixels for replay if it needs to preempt the request.
- FP8 activation quantization for the A8 GEMMs now uses full-range block-64 E4M3 scales and FP32 MMA accumulation. The previous FP16-accumulated path underflowed on long prefills.
- SGLang-compatible `/metrics`, `/get_server_info`, `/get_load` and `/tokenize` endpoints, and an idle heartbeat between ranks so rank 0 stops serving when rank 1 dies.

## Measured on two DGX Sparks

### SGLang vs. qwengine

Across the six stream counts below, qwengine [`89a9250`](https://github.com/totally-tim/qwengine-dual-sparks/commit/89a9250f4c144ee76ea2fc93b93dac407abeeeb0) recorded **1.47× to 1.88×** the original SGLang throughput for code generation. Near one million tokens, its cold prefill rate was **3.04×** the SGLang rate.

We measured SGLang on December 5, 2026 and qwengine on December 13 using the same two Sparks, Qwen4-35B-A3B-NVFP4 and DFlash2 at TP=2. **The benchmark clients and settings differed**, so the ratios are approximate. For a comparison using the same client, see the [earlier runs with qwengine `e3e6e74`](#earlier-comparison-with-sglang).

| Concurrent code streams | SGLang tok/s | qwengine tok/s | qwengine / SGLang |
| ---: | ---: | ---: | ---: |
| 1 | 137.3 | 254.3 | 1.85× |
| 4 | 324.5 | 573.1 | 1.77× |
| 8 | 530.8 | 780.5 | 1.47× |
| 16 | 713.6 | 1,186.5 | 1.66× |
| 24 | 798.2 | 1,457.2 | 1.83× |
| 32 | 871.3 | 1,633.9 | 1.88× |

Rates are aggregate output tokens per second. The SGLang sweep tested more streams than its production limit of 24. The [qwengine sweep](#code-generation-by-concurrency) used 384 tokens per stream and reports the median of six runs.

| Long context and capacity | SGLang | qwengine |
| --- | ---: | ---: |
| Cold prompt length | 975,187 tokens | 1,023,994 tokens |
| Cold prefill | 2,766 tok/s | 8,409 tok/s |
| Exact identifiers recovered | 3/3 | 3/3 |
| KV cache capacity | 2,623,104 tokens (BF16) | 4,980,736 tokens (K8V8) |
| Production limit on running requests | 24 | 32 |

The SGLang cache capacity reflects its December 7 upgrade. We have no matching SGLang run for the [21K session benchmark](#multi-session-throughput) or the current quality suite.

### Multi-session throughput

We compared `b3c1718` and `89a9250` on the same pair with the [TP=2 settings below](#run-on-two-sparks). The [session benchmark](scripts/bench_tp2.py) sent three cold prompts of about 21,000 tokens each, followed by 17 waves with one to six simultaneous streams. It used low reasoning effort, temperatures of 0 and 1, and 672 output tokens per request.

Each build ran first in four of eight pairs. We restarted both ranks for every run. Before timing, we asked Linux to drop the weight-only shards from the page cache and read the embedding shards into it. We matched the prompt hashes and cached token counts for each request. The GPU thermal slowdown counters stayed flat during timing.

| Segment | `b3c1718` tok/s | `89a9250` tok/s | Median paired change | `b3c1718` p95 TTFT (s) | `89a9250` p95 TTFT (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| First wave | 84.0 | 98.6 | +18.3% | 20.004 | 17.012 |
| 17 follow-up waves | 254.7 | 336.7 | +33.0% | 0.483 | 0.259 |
| Follow-ups with three streams | 233.3 | 337.0 | +45.3% | 0.444 | 0.205 |
| Full run | 228.8 | 296.9 | +30.3% | 2.796 | 1.964 |

Each build generated 290,304 tokens across 432 requests. Rates include time to first token (TTFT) and count reasoning. `89a9250` won all eight full runs (two-sided exact sign test `p=0.0078125`).

This workload measures speed. Only 121 streams on `b3c1718` and 112 on `89a9250` started a visible answer before the limit. The rest spent all 672 tokens on reasoning. None of the 120 greedy replies matched byte for byte across builds.

See [the reproduction steps](#verify-and-benchmark-a-pair) for the session command and paired comparison.

### Code generation by concurrency

The same client generated 384 tokens per stream with reasoning off and temperature zero. It reused prompts across successive waves. We ran each of the six possible launch orders once, with a fresh pair for each build. The table shows median aggregate tokens/s including the first token. The last column compares `89a9250` with `b3c1718` within each launch order.

| Streams | `b3c1718` | `623163a` | `89a9250` | Median paired change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 211.1 | 251.6 | 254.3 | +20.5% |
| 2 | 320.3 | 376.5 | 380.5 | +18.8% |
| 3 | 308.1 | 477.6 | 478.2 | +56.5% |
| 4 | 426.3 | 571.5 | 573.1 | +34.3% |
| 8 | 617.0 | 770.6 | 780.5 | +26.1% |
| 16 | 977.5 | 1,172.1 | 1,186.5 | +21.5% |
| 24 | 1,224.3 | 1,437.3 | 1,457.2 | +18.0% |
| 32 | 1,416.3 | 1,626.7 | 1,633.9 | +15.4% |

To reproduce, start a fresh pair and run `python3 scripts/bench_tp2.py "${server[@]}" --prompt code --tokens 384 --concurrency 1 2 3 4 8 16 24 32`.

### Text during image processing

In eight pairs of fresh launches of `623163a` and `89a9250` we streamed
768 code tokens while the other request identified four colors in a square
image. When text started first, we sent the image 180 ms after the first
streamed text. Otherwise the text request started 270 ms after the 2,048 px
image or 650 ms after the 4,096 px image. Both GPUs cooled to 60 °C or
below before each 4,096 px case. The slowdown counters stayed flat during
all timed requests. Numbers are medians, with `623163a` on the left.

| Side (px) | First request | Text TTFT (ms) | Longest text gap (ms) | Image reply (s) | Both done (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,048 | Text | 44 to 43 | 585 to 112 | 2.32 to 2.70 | 4.13 to 4.12 |
| 2,048 | Image | 485 to 63 | 84 to 108 | 1.74 to 2.50 | 3.89 to 4.24 |
| 4,096 | Text | 43 to 42 | 5,032 to 117 | 11.42 to 9.12 | 11.67 to 9.35 |
| 4,096 | Image | 4,675 to 60 | 84 to 70 | 10.78 to 9.51 | 11.50 to 9.51 |

All 32 pairs returned the expected quadrant colors with identical image
answers and text digests. With text first, the 4,096 px stall fell by
97.7%. With the 2,048 px image first, text began 422 ms sooner, but
the image response took 0.76 s longer. Both requests finished 0.35 s
later in that case.

The [overlap benchmark](scripts/bench_vision.py) reproduces these requests. For each size (`--size 2048` then `--size 4096`), run `--first text` followed by `--first image`. Use the same trial number for all four calls, then restart both ranks and increment the trial. The client checks quadrant colors, timing overlap, token counts, cold cache and server counters.

### Retrieval and cache pressure

In one live run of `check_tp2.py --vision --long --churn` on `89a9250`, the model recovered all three IDs from a 1,023,994-token prompt. The cold response took 122.62 s including generation. The repeat reused 1,023,936 tokens and finished in 0.855 s.

Five unrelated scans processed 5,119,845 tokens against a 4,980,736-token cache. The engine evicted 1,790,336 tokens during the scans. Afterward, all eight previously warmed sessions returned all three IDs each and reused 99.88% of their combined prompt tokens. Other requests reached the server during this check.

### Earlier Spark benchmark

We ran [the Qwen4 Spark benchmark](https://github.com/claidler/qwen4-35b-a3b-dgx-spark/blob/ee317684887a06d1b357a7f11bbb6fb6eb44e5cc/bench_qwen4.py) on the same pair with Qwen4-35B-A3B-NVFP4, DFlash2 and K8V8. We restarted both ranks for each run and alternated which build went first. The table shows each build's median across eight runs. The last column takes the median of the eight percentage changes within pairs.

| Client measurement | `b3c1718` | `cebe075` | Paired change |
|---|---:|---:|---:|
| One stream, reasoning off | 201.9 tokens/s | 253.0 tokens/s | +23.2% |
| One stream, low reasoning | 182.7 tokens/s | 217.1 tokens/s | +18.6% |
| Two streams, reasoning off | 296.9 tokens/s | 331.4 tokens/s | +10.6% |
| Four streams, reasoning off | 398.2 tokens/s | 506.0 tokens/s | +24.7% |
| First token, 43,135 uncached input tokens | 5.83 s | 4.14 s | −28.7% |

Single-stream rates measure decode from the first to the last streamed chunk. Concurrent rates divide all completion tokens by elapsed time from dispatch through the last response. The short prompts used temperature zero and seed 42. Each reached the 512-token limit. Low reasoning includes thinking tokens.

Both builds returned the two requested numbers on each retrieval and called the weather tool with the expected arguments in all eight runs. On the second follow-up, the script inserts placeholder assistant messages. Both builds echoed a placeholder twice and ran out of tokens six times. Across all 120 paired requests, 33 matched exactly on visible text, reasoning digest, tool functions and finish reason. The benchmark measures speed and leaves code correctness untested.

To reproduce the workload, use the [two-rank settings below](#run-on-two-sparks) with `QWENGINE_DRAFT_VOCAB=49152` on both ranks. Run the linked script's `run_suite(base_url, model, label, salt, quick=False)` from the first Spark. Use the same salt on both builds in each pair, from `"1780100001"` through `"1780100008"`. We recorded the streamed replies and checked prompt and cache counts against the server counters.

## Earlier comparison with SGLang

The following tables predate the current scheduler and kernel changes. They report one run of each harness on two DGX Sparks (CUDA 13.0, driver 580.178), serving [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with the [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter and the launch flags shown under [Run on two Sparks](#run-on-two-sparks).

The baseline is SGLang at TP=2 on the same machines and checkpoints, with a BF16 KV cache, DFlash2 speculative decoding, at most 24 running requests and 2,048-token prefill chunks, measured on 2026-12-07. qwengine was measured at commit `e3e6e74` on 2026-12-08. Both columns come from the same benchmark script.

### Single stream, 384 output tokens

| Prompt, reasoning effort | SGLang decode tok/s | qwengine decode tok/s | Ratio |
| --- | ---: | ---: | ---: |
| JSON, off | 191.1 | 335.5 | 1.76 |
| Code, off | 100.2 | 160.4 | 1.60 |
| Prose, off | 65.9 | 121.6 | 1.85 |
| JSON, high | 126.6 | 176.6 | 1.40 |
| Code, high | 86.8 | 166.1 | 1.91 |
| Prose, high | 70.5 | 148.2 | 2.10 |
| Mean of the six | 106.9 | 184.7 | 1.73 |

### Concurrent requests

Each level sends one wave of identical code prompts with reasoning off and 256 output tokens. Aggregate throughput includes time to first token. Both engines used the same client here. The [December 5 SGLang sweep](#sglang-vs-qwengine) used a different client and settings.

| Concurrency | SGLang aggregate tok/s | qwengine aggregate tok/s | Ratio | SGLang per-stream median | qwengine per-stream median | SGLang p95 TTFT | qwengine p95 TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 125.2 | 176.5 | 1.41 | 130.3 | 185.4 | 0.083 s | 0.061 s |
| 2 | 162.0 | 241.0 | 1.49 | 86.6 | 138.5 | 0.098 s | 0.115 s |
| 4 | 253.7 | 341.0 | 1.34 | 71.9 | 90.7 | 0.110 s | 0.091 s |
| 8 | 326.4 | 458.9 | 1.41 | 47.4 | 60.2 | 0.191 s | 0.187 s |
| 16 | 388.2 | 699.7 | 1.80 | 27.6 | 49.8 | 0.338 s | 0.215 s |
| 24 | 523.4 | 917.9 | 1.75 | 24.2 | 41.9 | 0.271 s | 0.279 s |

### Long context

| Prompt | Metric | SGLang | qwengine |
| --- | --- | ---: | ---: |
| 32,010 tokens | Cold prefill | 7,372 tok/s | 7,482 tok/s |
| | Cold needle found | no | yes |
| | Warm TTFT | 0.383 s | 0.085 s |
| | Warm decode | 87.1 tok/s | 193.3 tok/s |
| 127,868 tokens | Cold prefill | 7,843 tok/s | 8,129 tok/s |
| | Warm TTFT | 0.194 s | 0.091 s |
| | Warm decode | 101.2 tok/s | 151.6 tok/s |
| 8 agent sessions, second turn | Prefix cache hit rate | 99.56% | 99.56% |
| | Median TTFT | 0.161 s | 0.069 s |

Further checks on the same `e3e6e74` server, without an SGLang comparison:

- A 271,179-token prompt with three needles prefilled cold at 6,992 tok/s and found all three. The warm repeat hit 99.7% of the prefix cache with a TTFT of 0.292 s.
- During a cold 138,944-token prefill (5,504 tok/s), four concurrent 256-token streams had a p95 inter-token gap of 0.101 s and no gap over 1 s.
- All 26 structured-output cases produced schema-valid JSON (13 of 13 semantic checks passed), at 151 to 408 tok/s per case. Five invalid schemas were rejected with HTTP 400.
- Up to six concurrent tool-call requests on a cold cache each returned exactly one correct `get_weather` call.

The 1M-token and cache-churn runs below used the earlier commit `5b99340`, before the FP8 accumulation fix, and have not been repeated on `e3e6e74`.

| Run on `5b99340` | Result |
| --- | --- |
| 1,026,196-token prompt, cold | 6,367 tok/s prefill, 129.6 tok/s decode, 3 of 3 needles found |
| Same prompt, warm | 99.992% prefix cache hit, 0.209 s TTFT, 126.4 tok/s decode, 3 of 3 needles found |
| 8 hot 16K sessions, then two cold 127K scans | All 8 sessions kept a 99.6% hit rate after the scans, median TTFT 0.066 s, 0 tokens evicted |

## Requirements

- Two DGX Sparks connected port to port on both ConnectX-7 rails, with `rdma-core` installed. The RDMA buffers are pinned, so the server needs `LimitMEMLOCK=infinity` under systemd or `ulimit -l unlimited` in a shell.
- The build machine needs the `libibverbs` headers and link library. On Ubuntu, install `libibverbs-dev`. The server links the transport even for a single GPU.
- CUDA Toolkit 13.0 or newer with `nvcc` at `/usr/local/cuda/bin/nvcc` (the `spark` presets use that path), and an NVIDIA driver 580 or newer.
- CMake 3.24 or newer and a C++20 compiler that CUDA accepts (GCC 16 or older).

## Build and test

```bash
git clone https://github.com/totally-tim/qwengine-dual-sparks.git
cd qwengine-dual-sparks
```

```bash
# DGX Spark, release build
cmake --preset spark
cmake --build --preset spark -j

# DGX Spark, with tests and benchmarks
cmake --preset spark-dev
cmake --build --preset spark-dev -j
ctest --preset spark-dev --output-on-failure

# RTX 5090 or RTX PRO 6000 (sm_120a)
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j
```

Both `spark` presets build into `build/`. The CPU-only tests are `text_and_spec`, `comm_cpu`, `radix_scheduler`, `structured_output` and `spec_tree`; select them with `ctest --preset spark-dev -R '<name>'`. `structured_output` skips its full-vocabulary check unless `QWENGINE_MODEL_DIR` or `QWENGINE_TEST_TOKENIZER` points at the tokenizer. The other tests need a GPU.

## Run on two Sparks

Rank 0 serves HTTP and hosts the rendezvous. Rank 1 connects to it and has no HTTP listener. Each rank waits up to 60 seconds for the other, so start them close together. The example addresses are the ConnectX-7 link addresses.

`QWENGINE_PLE_VRAM=0` keeps the 19 GiB PLE table in host memory through `mmap`, which leaves more unified memory for KV pages.

Rank 0:

```bash
QWENGINE_PLE_VRAM=0 ./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 --kv k8v8 \
  --max-running 32 --prefill-chunk 2048 --checkpoint-interval 2048 \
  --tp-size 2 --tp-rank 0 \
  --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3 \
  --host 0.0.0.0 --port 8080
```

Rank 1:

```bash
QWENGINE_PLE_VRAM=0 ./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 --kv k8v8 \
  --max-running 32 --prefill-chunk 2048 --checkpoint-interval 2048 \
  --tp-size 2 --tp-rank 1 \
  --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3
```

With these flags the server sized its KV cache to 4,980,736 tokens. `--kv-pages` and `--gdn-checkpoints` override the automatic sizing. `qwengine-serve --help` lists every flag.

To add recurrent-depth looping, pass the same Open-Channel v4 adapter directory to both ranks with `--loop /path/to/adapter`, for example [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B). Add `--loop-xhigh-only` to keep ordinary requests at one pass.

If preparing an image would exceed the process budget, the server returns HTTP 429 (`server_overloaded`). Retry after earlier image requests finish. The budget covers 4 GiB of image work plus 192 MiB for replay. Leave headroom for incoming HTTP bodies and decoder allocations.

While idle, rank 0 pings rank 1 every 3 seconds. If rank 1 does not answer within 9 seconds, rank 0 marks itself unavailable, returns 503 on `/health` for one second and exits so a supervisor can restart the pair.

Before upgrading or reverting, drain requests, send `SIGTERM` to rank 0 and wait for both processes to exit. Rank 1 acknowledges shutdown after its GPU stream finishes. Sending the signal during a request can interrupt the response.

## Verify and benchmark a pair

Use the same binary on both ranks. A change to the step plan requires both ranks to restart together. Run each command against a fresh, isolated pair so that previous requests cannot supply cached tokens. The examples use the default model ID.

```bash
server=(--url http://localhost:8080 --model qwen4-35b-a3b)
python3 scripts/check_tp2.py "${server[@]}" --vision --long --churn
python3 scripts/bench_tp2.py "${server[@]}" --concurrency 1 3 4 8 16 24 32
python3 scripts/bench_tp2.py "${server[@]}" --sessions
python3 scripts/bench_tp2.py "${server[@]}" --concurrency 4 --mixed
python3 scripts/bench_vision.py "${server[@]}" --trial 1 --size 4096 --first image
```

The checks cover tool calls, structured output, images, cold and cached retrieval through one million tokens, and eight sessions under cache pressure. They verify the served model ID. The tool checks never execute a function.

The benchmarks emit JSON Lines. Aggregate throughput counts completion tokens across the whole wave and includes time to first token. The session workload makes 54 requests against three reusable contexts. The mixed workload measures token gaps while a 128K prompt is loading. For comparisons, alternate which binary runs first and retain the individual runs.

To compare builds across restarts, use the same checkpoint and serving options for both builds. Keep one copy of the benchmark scripts for the whole comparison. Alternate which build goes first. On each fresh launch, run the command below once, setting `trial` to the pair number starting at 1 and `build` to `baseline` or `candidate`.

```bash
python3 scripts/bench_tp2.py "${server[@]}" --sessions --session-trial "$trial" --tokens 672 > "$build-$trial.jsonl"
```

After eight pairs, combine the files in trial order and check the recorded requests.

```bash
cat baseline-{1..8}.jsonl > baseline.jsonl
cat candidate-{1..8}.jsonl > candidate.jsonl
python3 scripts/compare_sessions.py baseline.jsonl candidate.jsonl --tokens 672 --trials 8
```

The comparison checks the client and prompt hashes, token counts, identical cache reuse for each matched prompt and timing records. It reports the median throughput change, wins and a two-sided exact sign test across restart pairs. The test excludes ties. Set the number of pairs before measuring. The first cold wave and the 17 warm waves also have separate results.

Time to first token includes reasoning. Answer latency covers only streams that started an answer before the token limit. Greedy output hashes measure repeatability. They cannot establish answer quality.

### Check edits during long scans

Each trial sends 38 warehouse requests. Fifteen pairs change a route and a package quantity while keeping the same 20,480-token prefix. Six more edits arrive during two cold scans. The model must return the correct JSON with an ordinary stop. The client allows 96 tokens and leaves the grammar unconstrained.

Run the first command once per build on a fresh pair. Use the same trial number and client for both runs. Set `build` to `baseline` or `candidate`. Compare the two files after both runs finish.

```bash
python3 scripts/bench_dispatch.py run "${server[@]}" --trial 1 --out "$build-1.jsonl"
python3 scripts/bench_dispatch.py compare baseline-1.jsonl candidate-1.jsonl
```

Compare correct answers per minute and check which edits finished before the cold prompt finished processing. The elapsed time includes all 12 request waves, from release of each wave through its last reply. Calibration, counter reads and server startup are excluded. The comparison rejects mismatched prompts, cache hits or server capacity. It reports shared mistakes as well as differences.

On two GB10 nodes with the settings above, `fc5f34e` delivered a median of 103.2 correct answers per minute, up from 77.6 on `b3c1718`. It won all eight restart pairs with a median paired gain of 32.9%. We alternated which build ran first and used trials 1 through 8.

Both builds answered all 304 requests correctly with normal stops. The visible text matched byte for byte on 296 replies. During cold scans, 40 of 48 warm edits finished before the scan completed, up from 8. Both builds reused 5,406,720 of 6,566,904 prompt tokens across the eight trials.

### Check prompt lookup

Run the following command on a fresh, idle pair for each build. Use the same trial number for both builds and increment it at the next restart. Leave the sampling seed unset.

```bash
python3 scripts/bench_lookup.py "${server[@]}" --trial 1
```

Each trial copies SQL and CSV files and makes one or four edits in Python files. It runs each task at temperatures 0 and 1. The client checks every byte, requires a normal stop with no cached prompt tokens and reconciles each response with server counters. It reports client throughput, decode steps and prompt and answer hashes. Compare completion tokens per second within each pair.

On two GB10 nodes with K8V8, the ordered lookup path in `34f8126` increased median throughput from 429 to 544 tokens/s compared with `630edb8`. It won all eight alternating restart pairs. The median paired gain was 26.95%. All 64 replies per build matched their targets, with 38,193 completion tokens per build. The test measures copying and editing. Use the session workload to measure mixed traffic.

### Measure chat history processing

Start each build on a fresh pair. Use the same trial number for both builds, then increment it at the next restart. Run the client from the same host each time.

```bash
python3 scripts/bench_history.py "${server[@]}" --trial 1
```

The client times token counting with one and four concurrent requests, then asks for a single digit. The tool history with eight calls only measures counting. Each timing excludes the first round and reports the median of the rest. The score includes all 50 replies. Compare the input and answer hashes, work counters and score before comparing times.

On two GB10 nodes, we tested `fc5f34e` with and without the tokenizer and template changes from `e4b4e39` and `6156636`. Across eight alternating restart pairs, median one-token reply time fell from 45.4 to 42.6 ms for 45 messages and from 58.9 to 49.4 ms for 225 messages. The median paired reductions were 5.8% and 17.9%. Short chats showed no clear change. All 400 replies matched across builds, including the same four wrong digits.

### Check greedy decoding

The same prompt should produce the same text whether the engine verifies a tree of draft tokens or takes one token per step. Start both ranks with `QWENGINE_SPEC_TREE=off QWENGINE_SPEC_SCHEDULE=32:1` and save a reference.

```bash
python3 scripts/check_spec.py "${server[@]}" > reference.jsonl
```

Restart both ranks with their usual DFlash settings and the same weights, tokenizer, and KV format. Run the comparison on the idle pair.

```bash
python3 scripts/check_spec.py "${server[@]}" --reference reference.jsonl
```

The check streams twelve 512-token answers one request at a time. It compares SHA-256 digests of the answer bytes and checks the server counters for both runs. It fails on cache hits, competing requests, or missing work. Use the same positive `--trial` number on both commands to vary the prompts. This check covers greedy decoding at concurrency one.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat completions, streaming or not |
| `GET /v1/models` | Served model ID |
| `GET /health` | 200 when ready, 503 when the engine is unavailable |
| `GET /metrics` | Prometheus metrics with SGLang's `sglang:*` names |
| `GET /get_server_info`, `GET /get_model_info`, `GET /get_load` | SGLang-compatible server, model and load info |
| `POST /tokenize` | Token IDs for a string |

`/v1/chat/completions` accepts `reasoning_effort` (`off`, `low`, `high`, `xhigh`), `thinking_budget`, `tools` and `tool_choice`, `response_format`, `repetition_penalty`, `image_url` content parts and `stream_options.include_usage`.

A request that requires a tool call and a JSON response at the same time returns HTTP 400 with `param` set to `response_format`. Request the tool call first and apply the JSON schema to the follow-up answer.

## Credits and license

The engine is [satellitedown/qwengine](https://github.com/satellitedown/qwengine), which is derived in part from fngine, ingine, Cinference and NInfer. [NOTICE](NOTICE) lists their sources and licenses.

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- NVFP4 quantizations: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [Integral-Inference/Qwen4-35B-A3B-NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).
- DFlash2 drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- Recurrent-depth loop format and adapter: Jason Titus, [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT).

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
