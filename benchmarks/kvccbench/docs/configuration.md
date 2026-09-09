# KVCCBench Configuration Reference

KVCCBench accepts configuration from TOML, environment variables, and CLI
overrides. Precedence is:

```text
CLI option > environment variable > TOML value > built-in default
```

The effective configuration is written to each run directory as
`config.effective.toml`.

## Local Examples

The local examples are complete baselines:

- `benchmarks/kvccbench/examples/local_2workers.toml`
- `benchmarks/kvccbench/examples/local_3workers.toml`
- `benchmarks/kvccbench/examples/local_4workers.toml`

They differ only by run name and worker/GPU topology. Each worker owns one GPU
and `tensor_parallel_size = 1`.

## Run Section

| TOML field | Default in examples | Override | Description |
| --- | --- | --- | --- |
| `run.name` | `kvccbench-local-<N>workers` | TOML only | Run directory prefix |
| `run.output_dir` | `/tmp/kvccbench` | `--output-dir`, `KVCCBENCH_OUTPUT_DIR` | Artifact root |
| `run.mode` | `local` | TOML only | Local managed execution |
| `run.router` | `mockrouter` | `--router`, `KVCCBENCH_ROUTER` | Route planner: `mockrouter` or `dynamo` |
| `run.seed` | `0` | TOML only | Deterministic sampling seed base |
| `run.vllm_dir` | current checkout | `--vllm-dir`, `KVCCBENCH_VLLM_DIR` | vLLM checkout used by workers |

`run.backend` is not accepted. Use `run.router`.

## Model Section

| TOML field | Example value | Override | Description |
| --- | --- | --- | --- |
| `model.name` | `Qwen/Qwen3-0.6B-FP8` | `--model`, `KVCCBENCH_MODEL` | Model/tokenizer identifier |
| `model.revision` | unset | TOML only | Optional model revision |
| `model.max_model_len` | `288` | TOML only | vLLM maximum model length |
| `model.block_size` | `16` | TOML only | KV block size in tokens |
| `model.dtype` | `auto` | TOML only | Passed to vLLM |

## Cache Section

| TOML field | Example value | Description |
| --- | --- | --- |
| `cache.gpu_memory_utilization` | `0.10` | vLLM GPU memory fraction |
| `cache.num_gpu_blocks_override` | `19` | Exact G1 block capacity per worker |
| `cache.cpu_bytes_to_use` | `1000000000` | Host-pinned G2 byte budget per worker |
| `cache.enable_external_pinning` | `true` | Enables source pinning for KVCC |
| `cache.enable_prefix_caching` | `true` | Required for event-driven block reuse |

## KVCC Section

| TOML field | Example value | Description |
| --- | --- | --- |
| `kvcc.control_host` | `0.0.0.0` | KVCC peer-control bind host |
| `kvcc.control_advertise_host` | `127.0.0.1` | Host placed in router hints |
| `kvcc.control_port_base` | `23280` | KVCC control port base |
| `kvcc.agent_port_base` | `23380` | Worker/event/status port base |
| `kvcc.control_timeout_ms` | `5000` | Peer-control timeout |
| `kvcc.operation_timeout_ms` | `30000` | KVCC per-operation timeout passed to the secondary tier |
| `kvcc.checksum` | `off` | Block checksum mode: `off`, `sample`, or `full` |
| `kvcc.checksum_sample_blocks` | `1` | Number of deterministic sampled blocks when `checksum = "sample"` |
| `kvcc.eager_ctrl_connect` | `false` | Connect peers during initialization |
| `kvcc.early_remote_pin` | `false` | Request early source pinning |
| `kvcc.opportunistic_query` | `false` | KVCC opportunistic query mode |

With two workers and the example bases, mockrouter uses:

- KVCC peer-control ports `23280-23281`;
- agent request/status ports `23380-23381`;
- KV-event ports `23480-23481`.

Dynamo uses:

- KVCC peer-control ports `23280-23281`;
- KV-event ports `23380-23381`;
- Dynamo system/status ports `23480-23481`;
- forward-pass metrics ports `23580-23581`.

## Sampling Section

| TOML field | Example value | Description |
| --- | --- | --- |
| `sampling.temperature` | `0.0` | Must be zero for deterministic correctness |
| `sampling.ignore_eos` | `true` | Forces exactly OSL tokens |

## Workload Section

| TOML field | Example value | Override | Description |
| --- | --- | --- | --- |
| `workload.mode` | `synthetic` | TOML only | Functional GPU runner mode |
| `workload.isl` | `272` | `--isl`, `KVCCBENCH_ISL` | Exact prompt length |
| `workload.osl` | `8` | `--osl`, `KVCCBENCH_OSL` | Exact output length |
| `workload.num_requests` | `100` | `--num-requests` | Measured request count |
| `workload.warmup_requests` | `10` | `--warmup-requests` | Warmups excluded from metrics |
| `workload.concurrency` | `2` | `--concurrency` | Online execution concurrency |
| `workload.remote_g2_ratio` | `0.0` | `--remote-g2-ratio`, `KVCCBENCH_REMOTE_G2_RATIO` | Planned remote-block fraction |
| `workload.shared_prefix_ratio` | `0.0` | TOML only | Must be zero for current functional scenario |
| `workload.pairing_policy` | `all_ordered_pairs` | TOML only | Balanced source/target cycle |
| `workload.cacheable_prompt_blocks` | `16` | TOML only | Full prompt blocks eligible for reuse |
| `workload.preparation_batch_size` | `2` | TOML only | Requests prepared per batch |

Trace fields (`trace_path`, `trace_format`, `replay_policy`, and
`max_requests`) are accepted by the schema, but trace-driven GPU execution is
not wired into the functional runner yet.

## Worker Records

```toml
[[workers]]
id = 0
gpus = [0]
tensor_parallel_size = 1
```

Local mode requires:

- contiguous worker IDs beginning at zero;
- one unique GPU per worker;
- `tensor_parallel_size = 1`.

`--num-workers` and `--worker-gpus` rebuild all worker records and reset TP to
one.

## Synthetic Geometry

The local functional scenario validates these exact relationships:

```text
isl = (cacheable_prompt_blocks + 1) * block_size
isl + osl <= max_model_len <= (num_gpu_blocks_override - 1) * block_size
1 <= concurrency <= preparation_batch_size <= worker_count
num_gpu_blocks_override >= ceil((isl + osl) / block_size) + 1
```

For the default 16 cacheable blocks and 16-token block size, ISL must be 272.
The extra full prompt block is a terminal block that vLLM does not cache.

The requested remote ratio must select a whole number of cacheable blocks:

| Ratio | Remote blocks | Expected accounting |
| ---: | ---: | --- |
| `0.0` | 0 | no transfer; 16 misses |
| `0.25` | 4 | 4 remote-G2 hits and 12 misses |
| `0.5` | 8 | 8 remote-G2 hits and 8 misses |
| `0.75` | 12 | 12 remote-G2 hits and 4 misses |
| `1.0` | 16 | 16 remote-G2 hits and no misses |

## CLI Options

| Option | Effect |
| --- | --- |
| `--config PATH` | Load TOML before environment and CLI overrides |
| `--router {mockrouter,dynamo}` | Select route planner |
| `--num-workers N` | Rebuild workers on GPUs `0..N-1` unless `--worker-gpus` is set |
| `--worker-gpus LIST` | Rebuild workers from comma-separated GPU IDs |
| `--model NAME` | Override `model.name` |
| `--vllm-dir PATH` | Override `run.vllm_dir` |
| `--isl N`, `--osl N` | Override prompt/output lengths |
| `--num-requests N` | Override measured request count |
| `--warmup-requests N` | Override warmup request count |
| `--concurrency N` | Override online concurrency |
| `--remote-g2-ratio R` | Override planned remote-block fraction |
| `--checksum {off,sample,full}` | Override block checksum validation mode |
| `--checksum-sample-blocks N` | Override sampled checksum block count |
| `--operation-timeout-ms N` | Override KVCC per-operation timeout |
| `--output-dir PATH` | Override artifact root |
| `--dry-run` | Print resolved configuration without launching workers |
| `-v`, `-vv` | Increase stdout detail |
