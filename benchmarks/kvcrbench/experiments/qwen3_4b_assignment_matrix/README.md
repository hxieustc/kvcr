# Qwen3-4B Assignment Matrix

This directory preserves the Qwen3-4B KVCRBench experiment used to study
target-worker assignment for TTFT minimization with `block_size = 32`.

The experiment varies cacheable prompt blocks `N` and splits those blocks across
G1 hits, local G2 hits, remote G2 fetches, and misses. The retained analysis
focuses on when remote KV fetch should be preferred over target-side recompute.

## Layout

- `configs/`: TOML inputs for the 24 executed matrix cells. The retry config is
  retained as historical context but is not part of the default runner glob.
- `run_matrix.py`: reruns the checked-in matrix with checksum disabled and the
  raised KVCR operation timeout used by the retained run.
- `analysis/analysis.md`: main writeup with the test matrix, raw miss data,
  transfer bandwidth, transfer phase breakdown, and miss-cost curve fitting.
- `analysis/*.csv` and `analysis/*.json`: compact raw/derived tables used by
  the writeup.
- `runs/`: compact top-level artifacts from each successful run. Worker caches
  and other transient subdirectories are intentionally omitted.
- `logs/`, `runner.log`, `results.tsv`, and `run_dirs.txt`: runner output from
  the retained execution.

## Rerun

From the vLLM checkout root:

```bash
benchmarks/kvcrbench/experiments/qwen3_4b_assignment_matrix/run_matrix.py \
  --worker-gpus 0,1 \
  --output-dir /tmp/kvcrbench-qwen3-cost-matrix-rerun
```

The script assumes `/images/models/Qwen/Qwen3-4B` exists, and uses the active
Python on `PATH` unless `KVCRBENCH_PYTHON` or `--python` is provided. The
retained run was generated with checksum mode `off` and phase timestamp logging
enabled through KVCRBench worker environment variables.
