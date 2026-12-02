# KVCRBench

KVCRBench is a standalone correctness and performance harness for vLLM KVCR
remote-G2 reuse. It fills KV blocks on one worker, shapes cache residency,
routes a measured request to another worker, transfers planned blocks through
KVCR/NIXL, and validates the result against a non-remote baseline.

The default router is `mockrouter`, which builds controlled KVCR hints without
starting Dynamo. The optional `dynamo` router exercises the routed Dynamo path
for parity checks.

## When To Use

- Validate that KVCR can complete an end-to-end remote-G2 inference workflow.
- Measure TTFT, TPOT, request latency, transfer latency, bandwidth, and cache
  hit composition under controlled remote-hit ratios.
- Compare `mockrouter` and `dynamo` using the same workload, metrics,
  correctness checks, and artifact formats.
- Produce replayable request/block traces for later analysis.

## Routers

| Router | Selection | Runtime requirements | Route planning |
| --- | --- | --- | --- |
| Mockrouter | Default or `--router mockrouter` | vLLM, KVCR, NIXL, pyzmq, msgspec | KVCRBench observes vLLM KV events and builds controlled hints |
| Dynamo | `--router dynamo` | Mockrouter requirements plus Dynamo runtime/LLM packages | Dynamo observes residency and supplies the hint |

Both routers use the same KVCR request contract at the vLLM boundary:
`SamplingParams.extra_args["kv_transfer_params"]["kv_hint"]`, containing the
KV hint protocol envelope.

## Architecture

KVCRBench is organized around a coordinator, a router adapter, and a set of
worker processes. The coordinator resolves configuration, creates the workload,
starts or attaches workers, asks the selected router for KVCR hints, submits
baseline and measured requests, collects evidence, and writes run output. The
router adapter is either `mockrouter`, which builds controlled hints directly
from observed KV events, or `dynamo`, which exercises the Dynamo-routed path.
Workers run vLLM with KVCR enabled and expose enough state for transfer
validation and metrics.

```text
kvcrbench CLI
  |
  v
Coordinator
  |-- config, workload, artifacts, metrics
  |-- router adapter: mockrouter | dynamo
  |
  +--> source worker(s): vLLM + KVCR + host-pinned G2
  |         |
  |         | KVCR control + NIXL transfer
  |         v
  +--> target worker(s): vLLM + KVCR + measured generation
```

The important production boundary is the router hint passed through
`kv_transfer_params`. KVCRBench keeps that contract intact while allowing the
route source to be controlled by the benchmark.

## Requirements

- Linux host with usable GPUs matching the configured worker topology.
- Local managed mode currently uses one GPU per worker and TP=1. Larger worker
  counts are supported when the host has enough GPUs, free ports, memory, and
  model capacity.
- This KVCR checkout (the benchmark runs from its root) and a Python
  environment with vLLM 0.34.0 or newer, which ships the KVCR secondary-tier
  adapter, plus this checkout installed (`kvcr`, NIXL). The `kvcrbench` wrapper
  uses `python` from `PATH` unless `KVCRBENCH_PYTHON` is set.
- Cached model/tokenizer, or network access for the configured model.
- Free local TCP ports for KVCR control, worker control, and KV events.
- Dynamo packages only when `--router dynamo` is selected.

Recommended environment variables:

```bash
export VLLM_DIR=/path/to/kvcr  # this KVCR checkout, used as the worker cwd
export KVCRBENCH_OUTPUT_DIR=/tmp/kvcrbench
export KVCRBENCH_WORKER_GPUS=0,1
```

Install vLLM and this checkout into the selected environment when needed:

```bash
uv pip install \
  --python "$(command -v python)" \
  --extra-index-url https://pypi.nvidia.com/ \
  "vllm>=0.34.0" -e .
```

The Dynamo router additionally needs the Dynamo release pinned in
`Dockerfile.quick-start-vllm`.

If the model is already cached, force offline model loading:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## Quickstart

Run from the KVCR repository root.

Mockrouter correctness smoke:

```bash
benchmarks/kvcrbench/bin/kvcrbench run \
  --router mockrouter \
  --config benchmarks/kvcrbench/examples/local_2workers.toml \
  --vllm-dir "$VLLM_DIR" \
  --output-dir "$KVCRBENCH_OUTPUT_DIR" \
  --worker-gpus "$KVCRBENCH_WORKER_GPUS" \
  --num-requests 1 \
  --warmup-requests 0 \
  --concurrency 1 \
  --remote-g2-ratio 1.0
```

Dynamo correctness smoke:

```bash
benchmarks/kvcrbench/bin/kvcrbench run \
  --router dynamo \
  -vv \
  --config benchmarks/kvcrbench/examples/local_2workers.toml \
  --vllm-dir "$VLLM_DIR" \
  --output-dir "$KVCRBENCH_OUTPUT_DIR" \
  --worker-gpus "$KVCRBENCH_WORKER_GPUS" \
  --num-requests 1 \
  --warmup-requests 0 \
  --concurrency 1 \
  --remote-g2-ratio 1.0
```

Inspect the effective configuration without probing GPUs:

```bash
benchmarks/kvcrbench/bin/kvcrbench run \
  --router mockrouter \
  --config benchmarks/kvcrbench/examples/local_2workers.toml \
  --dry-run
```

## Common Runs

Use an example TOML as the baseline topology, then override worker count and GPU
assignment for larger local runs:

```bash
benchmarks/kvcrbench/bin/kvcrbench run \
  --config benchmarks/kvcrbench/examples/local_2workers.toml \
  --num-workers 8 \
  --worker-gpus 0,1,2,3,4,5,6,7 \
  --vllm-dir "$VLLM_DIR" \
  --output-dir "$KVCRBENCH_OUTPUT_DIR"
```

Run with a smaller custom GPU set without editing TOML:

```bash
benchmarks/kvcrbench/bin/kvcrbench run \
  --config benchmarks/kvcrbench/examples/local_2workers.toml \
  --worker-gpus 2,3 \
  --vllm-dir "$VLLM_DIR" \
  --output-dir "$KVCRBENCH_OUTPUT_DIR"
```

Run a remote-G2 ratio cell:

```bash
benchmarks/kvcrbench/bin/kvcrbench run \
  --config benchmarks/kvcrbench/examples/local_2workers.toml \
  --remote-g2-ratio 0.75 \
  --vllm-dir "$VLLM_DIR" \
  --output-dir "$KVCRBENCH_OUTPUT_DIR"
```

Verbosity:

| Invocation | Output before final summary |
| --- | --- |
| default | Startup tables and coordinator milestones |
| `-v` | Default output plus live worker logs |
| `-vv` | `-v` plus request and transfer detail tables |

## Configuration

KVCRBench resolves configuration in this order:

```text
CLI option > environment variable > TOML value > built-in default
```

Primary run selectors:

| Setting | CLI | Environment | TOML |
| --- | --- | --- | --- |
| Router | `--router {mockrouter,dynamo}` | `KVCRBENCH_ROUTER` | `run.router` |
| Output directory | `--output-dir PATH` | `KVCRBENCH_OUTPUT_DIR` | `run.output_dir` |
| KVCR bench checkout (worker cwd) | `--vllm-dir PATH` | `KVCRBENCH_VLLM_DIR` | `run.vllm_dir` |
| Worker count | `--num-workers N` | `KVCRBENCH_NUM_WORKERS` | `workers` |
| Worker GPUs | `--worker-gpus LIST` | `KVCRBENCH_WORKER_GPUS` | `workers[].gpus` |
| ISL / OSL | `--isl N`, `--osl N` | `KVCRBENCH_ISL`, `KVCRBENCH_OSL` | `workload.isl`, `workload.osl` |
| Remote-G2 ratio | `--remote-g2-ratio R` | `KVCRBENCH_REMOTE_G2_RATIO` | `workload.remote_g2_ratio` |
| Checksum mode | `--checksum {off,sample,full}` | `KVCRBENCH_CHECKSUM` | `kvcr.checksum` |
| Checksum sample size | `--checksum-sample-blocks N` | `KVCRBENCH_CHECKSUM_SAMPLE_BLOCKS` | `kvcr.checksum_sample_blocks` |
| KVCR operation timeout | `--operation-timeout-ms N` | `KVCRBENCH_OPERATION_TIMEOUT_MS` | `kvcr.operation_timeout_ms` |

The fully resolved configuration is written to `config.effective.toml`. See
[Configuration Reference](docs/configuration.md) for the full schema and
synthetic workload constraints.

## Expected Output

A live run prints startup context, progress milestones, and a final dashboard.
The exact values depend on model, cache sizing, workload, router, and hardware,
but the dashboard should include these metric groups:

```text
KVCRBENCH RESULT: PASSED|FAILED

Run:
  Run directory, router, model, dtype, block size, workers, tensor parallelism

Workload:
  Requests, warmup requests, ISL, OSL, concurrency, remote-G2 ratio

Run outcome:
  Measured requests completed / expected
  Transfers completed / total
  Output tokens completed / expected

Target generation:
  Request latency
  TTFT
  TPOT
  Output token rate

Cache effectiveness:
  G1 hit blocks and hit rate
  Local-G2 hit blocks and hit rate
  Remote-G2 hit blocks and hit rate
  All-G2 hit blocks and hit rate
  Any-cache hit blocks and hit rate
  Miss blocks and miss rate

Remote-G2 transfer:
  Transfer count
  Planned and completed blocks
  Transferred bytes
  Service time
  Makespan
  Service / span ratio
  Completion latency distribution
  Per-transfer bandwidth distribution
  Service-based aggregate bandwidth
  Effective-wall aggregate bandwidth

Balance and throughput:
  Worker assigned/completed/failed request counts
  Source-target pair assigned/completed/failed request counts
  Online execution throughput
  Preparation throughput
  End-to-end scenario throughput

Bottleneck indicators:
  TTFT / request latency
  Transfer span / TTFT
  Remote-G2 / all-G2 hits
  Cache miss rate

Resolved cache capacity:
  Per-worker KV block bytes
  G1 block count and capacity
  G2 configured bytes and usable block count
```

Each run also writes a self-contained run directory. See
[Artifacts Reference](docs/artifacts.md) for the file layout, artifact schemas,
timing definitions, transfer aggregate checks, and stricter post-run
validation commands.

## Output Terms

### Request And Generation Metrics

- `ISL`: input sequence length, in prompt tokens.
- `OSL`: output sequence length, in generated tokens requested by the
  benchmark.
- `Request latency`: target-worker generation latency for a completed measured
  request. This is the worker-side latency used by the summary.
- `TTFT`: time to first token on the target worker.
- `TPOT`: time per output token after the first token. KVCRBench computes this
  from inter-token latencies, so it is unavailable for one-token outputs.
- `Output rate`: completed output tokens divided by worker-side request
  latency.
- `Output tokens completed / expected`: generated tokens observed across
  completed measured requests versus the benchmark target.

### Cache Terms

- `G1`: GPU-resident KV cache hits on the target worker.
- `Local G2`: host-pinned KV cache hits already available on the target worker.
- `Remote G2`: host-pinned KV blocks pulled from a source worker through KVCR.
- `All G2`: local-G2 hits plus remote-G2 hits.
- `Any cache`: G1 hits plus all G2 hits.
- `Misses`: cacheable prompt blocks that were not served by G1, local G2, or
  remote G2.
- `Cacheable prompt blocks`: full prompt blocks eligible for cache accounting.
  Unaligned suffix tokens may still be computed locally.
- `Remote-G2 ratio`: requested fraction of cacheable prompt blocks that the
  benchmark tries to source from remote G2.

### Remote-G2 Transfer Terms

- `Transfers`: completed KVCR transfer operations versus attempted transfer
  operations.
- `Blocks`: remote-G2 blocks completed versus remote-G2 blocks planned.
- `Data`: total bytes transferred for completed remote-G2 transfers.
- `Transfer latency`: one transfer's target-side latency from KVCR `deliver`
  to matching `poll_completed`.
- `Transfer bandwidth`: per-transfer `Data / transfer latency`.
- `Service time`: sum of completed transfer latencies. This represents total
  transfer service demand across all completed transfers.
- `Makespan`: wall-clock span from the earliest completed transfer start to the
  latest completed transfer completion.
- `Service / span`: `service time / makespan`.
  Values near `1.0x` mean little overlap or one transfer. Values above `1.0x`
  indicate overlapping transfers. Values below `1.0x` indicate idle gaps or
  sparse transfer activity.
- `Service-based aggregate bandwidth`: total completed transfer bytes divided
  by service time. Use this to understand serialized transfer efficiency.
- `Effective-wall aggregate bandwidth`: total completed transfer bytes divided
  by makespan. Use this to understand achieved wall-clock throughput for the
  run's transfer window.
- `Checksum mode`: block-level correctness evidence mode. `off` skips block
  hashing, `sample` hashes a deterministic subset, and `full` hashes every
  transferred block.

Remote-G2 bandwidth is KVCR deliver-to-completion bandwidth. It includes the
KVCR/NIXL path observed by the benchmark and should not be read as raw link
bandwidth.

### Balance Terms

- `Worker balance`: request distribution grouped by target worker id.
- `Pair balance`: request distribution grouped by source-worker to
  target-worker pair, for example `0->1`.
- `Groups`: number of target workers or source-target pairs that received
  measured requests.
- `Assigned min / max`: minimum and maximum request counts assigned to any
  group. A narrow range indicates even routing; a wide range indicates skew.
- `Completed`: completed measured requests across the groups in that section.
- `Failed`: failed measured requests across the groups in that section.

Worker balance can look even while pair balance is skewed. Use worker balance
to check target-side load distribution, and pair balance to check remote reuse
traffic distribution.

### Throughput And Bottleneck Terms

- `Online execution`: measured serving interval for the measured requests.
  Throughput is completed measured requests divided by this interval.
- `Preparation`: cache-fill and scenario setup time before the measured serving
  interval. Throughput is not reported for this phase.
- `End-to-end scenario`: total scenario wall time, including preparation and
  online execution. Throughput is completed measured requests divided by total
  scenario time.
- `TTFT / request latency`: fraction of request latency spent before the first
  token.
- `Transfer span / TTFT`: remote transfer makespan divided by TTFT. A high
  value means transfer time is large relative to first-token latency, but it is
  a diagnostic indicator rather than a proof of causality.
- `Remote / all G2 hits`: share of all G2 hits that came from remote G2.
- `Cache miss rate`: miss blocks divided by cacheable prompt blocks.

Use online execution throughput for serving performance. Use end-to-end
scenario throughput when evaluating the total cost of controlled cache-state
setup plus measured execution.

### Capacity Terms

- `KV block`: bytes per KV cache block for the configured model and block size.
- `G1 blocks`: resolved GPU KV cache block count.
- `G1 capacity`: `KV block * G1 blocks`.
- `G2 configured`: configured host-pinned CPU memory budget.
- `G2 usable`: host-pinned capacity after block-size rounding, shown as bytes
  and block count.

## Interpreting Results

A passing run exits zero and prints a final dashboard with:

- request completion and output-token counts;
- target generation latency, TTFT, TPOT, and output rate;
- G1, local-G2, remote-G2, all-G2, any-cache, and miss rates;
- remote-G2 transfer count, block count, bytes, latency, and bandwidth;
- worker/pair balance and end-to-end throughput;
- resolved KV block size and cache capacity when transfer evidence exists.

Remote-G2 bandwidth is KVCR deliver-to-completion bandwidth, not raw link
bandwidth. TTFT and transfer-span ratios are diagnostic indicators, not an
automatic bottleneck verdict.

## Experiments

Use the local examples as baseline cells, then vary one dimension at a time:

- router: `mockrouter`, `dynamo`;
- workers: any supported local worker count for the available GPU topology;
- remote-G2 ratio: `0.0`, `0.25`, `0.5`, `0.75`, `1.0`.

Append successful run directories to a text file and analyze them offline:

```bash
benchmarks/kvcrbench/bin/kvcrbench analyze \
  --runs-file experiment-runs.txt \
  --output-dir kvcrbench-analysis
```

See [Experiment Procedure](docs/experiments.md) for the full campaign recipe
and analyzer outputs.

## Tests

CPU unit suite:

```bash
python -m pytest tests/benchmarks/kvcrbench -q
```

Focused router tests:

```bash
python -m pytest \
  tests/benchmarks/kvcrbench/test_mockrouter_events.py \
  tests/benchmarks/kvcrbench/test_mockrouter_agent.py \
  tests/benchmarks/kvcrbench/test_mockrouter_harness.py \
  tests/benchmarks/kvcrbench/test_dynamo_runner.py -q
```

Run a live GPU integration check after changes to worker startup, router
selection, KV-event parsing, plan construction, or transfer validation.

## Troubleshooting

- `address already in use`: stop stale workers or choose unused control/event
  port bases in TOML.
- Worker exits during startup: confirm configured GPUs are free and the model
  is available in the selected online/offline mode.
- Dynamo import failure: install Dynamo runtime and LLM packages in the active
  Python environment, or point `KVCRBENCH_PYTHON` at that environment.
- Worker never becomes ready: inspect `workers/worker-*.log`; add `-v` for
  live worker logs.
- No host-only prompt: verify CPU offload capacity and G1 block pressure.
- Missing prefetch/deliver: inspect the emitted router hint and source event
  chain.
- Checksum mismatch: compare source and destination checksum probe rows before
  trusting output equality. Use `--checksum full` for full block evidence, or
  `--checksum sample --checksum-sample-blocks N` to reduce hashing overhead.
- Timeout during large transfers: increase `--operation-timeout-ms`; this is
  the KVCR per-operation timeout passed into the secondary-tier config.
- Transfer bottleneck analysis: worker logs include `KVCRBENCH_EVENT` phase
  probes for `control_enqueue`, `source_pin`, `transfer_submit`,
  `nixl_completion`, and `write_done` when run through KVCRBench.
- Dynamo runtime messages in mockrouter runs indicate a router-isolation bug.

## Limitations

- Local functional execution currently supports deterministic synthetic
  workloads, one GPU per worker, and TP=1.
- Trace parsing exists, but full trace-driven GPU execution is still pending.
- Matrix launching, full inference replay, data-plane replay, Perfetto export,
  external workers, Kubernetes orchestration, and TP>1 remain future work.
