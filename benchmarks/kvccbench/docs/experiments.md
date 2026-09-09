# KVCCBench Experiment Procedure

This procedure describes a manual scaling campaign using the local examples.
It is intentionally conservative: each run is independent, and artifacts are
checked before analysis.

## Campaign Matrix

Baseline cells:

- routers: `mockrouter`, `dynamo`;
- worker samples: 2, 3, 4;
- remote-G2 ratios: `0.0`, `0.25`, `0.5`, `0.75`, `1.0`.

That is 30 cells. Run each cell three times for 90 independent runs.

Keep these values fixed unless the experiment is specifically about them:

```text
workload.isl = 272
workload.osl = 8
cache.num_gpu_blocks_override = 19
workload.concurrency = 2
workload.preparation_batch_size = 2
```

This isolates worker-count and remote-ratio effects.

## Run A Cell

Example: mockrouter, two workers, 25% remote G2.

```bash
benchmarks/kvccbench/bin/kvccbench run \
  --router mockrouter \
  --config benchmarks/kvccbench/examples/local_2workers.toml \
  --vllm-dir "$VLLM_DIR" \
  --output-dir "$KVCCBENCH_OUTPUT_DIR" \
  --concurrency 2 \
  --remote-g2-ratio 0.25
```

The matching Dynamo cell changes only `--router dynamo`.

Use the three- or four-worker TOML for larger worker samples. Use
`--worker-gpus` only when physical GPU indices differ from `0..N-1`.

Before moving to the next cell, confirm:

- the command exited zero;
- `summary.json.correctness.passed` is true;
- the effective config has the intended router, worker count, ratio, ISL, OSL,
  G1 blocks, and concurrency;
- no KVCCBench worker remains on the GPUs.

## Record Runs

Append each successful run directory to a plain text file:

```text
# experiment-runs.txt
/path/to/results/kvccbench-local-2workers-<timestamp>-<id>
/path/to/results/kvccbench-local-2workers-<timestamp>-<id>
```

Blank lines and lines beginning with `#` are ignored. Duplicate paths are an
analysis error.

## Analyze Runs

```bash
benchmarks/kvccbench/bin/kvccbench analyze \
  --runs-file experiment-runs.txt \
  --output-dir kvccbench-analysis
```

Use `--dry-run` to validate inputs and print the compact comparison table
without creating output files.

Analyzer outputs:

| Artifact | Contents |
| --- | --- |
| `experiment_summary.json` | Cells, repetitions, distributions, reductions, correlations, invalid runs, warnings |
| `experiment_cells.csv` | One row per repetition/cell with pooled context |
| `experiment_requests.csv` | Every measured request from every valid run |
| `analysis.md` | Human-readable comparisons, interpretation, warnings, and invalid-run reasons |

## Qwen3-4B Worker Assignment

Use the assignment example to run one candidate placement for
`/images/models/Qwen/Qwen3-4B` with block size 32:

```bash
benchmarks/kvccbench/bin/kvccbench run \
  --config benchmarks/kvccbench/examples/qwen3_4b_assignment.toml \
  --worker-gpus 0,1,2,3 \
  --output-dir /tmp/kvccbench-qwen3-4b-assignment
```

Each run is one candidate worker assignment. To sweep candidate workers and ISL,
copy the TOML and change only these fields:

```text
workload.assignment_group_id
workload.assignment_target_worker_id
workload.assignment_local_tier
workload.assignment_local_blocks
workload.assignment_remote_blocks
workload.cacheable_prompt_blocks
workload.isl
cache.num_gpu_blocks_override
model.max_model_len
```

Keep the geometry consistent:

```text
isl = (cacheable_prompt_blocks + 1) * 32
miss_blocks = cacheable_prompt_blocks - assignment_local_blocks - assignment_remote_blocks
model.max_model_len <= (cache.num_gpu_blocks_override - 1) * 32
```

For controlled host-residency experiments, keep
`cache.num_gpu_blocks_override` close to the request block requirement so the
source worker can be pushed from G1 into local G2 during preparation.

Analyze completed assignment runs with:

```bash
benchmarks/kvccbench/bin/kvccbench analyze \
  --mode assignment \
  --runs-file assignment-runs.txt \
  --output-dir assignment-analysis
```

## Inclusion Rules

A run is excluded when:

- correctness failed;
- required artifacts are missing or malformed;
- requested and achieved ratios disagree with the cell;
- transfer aggregate differs between `transfer_metrics.json` and
  `summary.json`;
- invariant model, workload, or hardware properties are incompatible with the
  cell group.

Fewer or more than three compatible repetitions is reported explicitly.

## Interpreting Reductions

Remote-G2 TTFT reduction compares each nonzero ratio with ratio zero for the
same router and worker count. Worker-count reduction compares three or four
workers with two workers for the same router and ratio.

Positive reduction means lower TTFT. Correlations and reductions do not prove
causality; check repetition coefficient of variation, worker/pair balance,
cache accounting, transfer bandwidth, and transfer-span/TTFT warnings before
drawing performance conclusions.
