# KVCRBench Artifacts Reference

Each run produces a self-contained directory. The run directory path is printed
in the startup and final dashboards.

## Artifact Layout

| Artifact | Contents |
| --- | --- |
| `config.effective.toml` | Fully resolved configuration |
| `manifest.json` | Host, model, GPU inventory, worker assignment, environment, and Git revision |
| `summary.json` | Correctness, latency, cache, transfer, balance, throughput, and capacity metrics |
| `normalized_workload.ndjson` | Warmup/measured request stream |
| `execution_trace.ndjson` | Source/target IDs, ratios, cache accounting, router hint, and output match |
| `raw_io.ndjson` | Exact input, baseline output, measured output, token IDs, and failure stage |
| `events.ndjson` | Run lifecycle and progress events |
| `request_metrics.csv` | Measured request metrics |
| `transfer_metrics.csv` | Per-transfer metrics |
| `transfer_metrics.json` | Native-typed transfer records and canonical aggregate |
| `workers/worker-*.log` | vLLM, KVCR, NIXL, checksum, control-message, and probe logs |

Worker logs are stored without stdout prefixes. At verbosity levels 1 and 2,
KVCRBench also streams worker logs to stdout with `[worker-N]` prefixes.

## Summary Checks

For a successful nonzero remote-G2 run:

```bash
export RUN_DIR="/tmp/kvcrbench/kvcrbench-local-2workers-<timestamp>-<id>"

jq -e '
  .correctness.passed == true and
  .correctness.failures == [] and
  .remote_g2.planned_blocks > 0 and
  .remote_g2.completed_blocks == .remote_g2.planned_blocks and
  .remote_g2.success_rate == 1.0
' "$RUN_DIR/summary.json"
```

For a full-ratio smoke run with the default local geometry:

```bash
jq -e '
  .remote_g2.planned_blocks == 16 and
  .remote_g2.completed_blocks == 16 and
  .remote_g2.achieved_ratio == 1.0 and
  .metrics.cache_hits.remote_g2.hit_rate == 1.0 and
  .metrics.cache_hits.misses.hit_rate == 0.0
' "$RUN_DIR/summary.json"
```

The transfer aggregate must match the summary:

```bash
jq -e -s '.[0].aggregate == .[1].transfers' \
  "$RUN_DIR/transfer_metrics.json" "$RUN_DIR/summary.json"
```

## Transfer Metrics JSON

`transfer_metrics.json` has four top-level keys:

```json
{
  "schema_version": 1,
  "run_id": "kvcrbench-local-2workers-<timestamp>-<id>",
  "transfers": [
    {
      "plan_id": "<plan-hash>",
      "request_id": "request-000000",
      "source_worker_id": 0,
      "target_worker_id": 1,
      "status": "completed",
      "remote_blocks_planned": 16,
      "remote_blocks_completed": 16,
      "transfer_bytes": 29360128,
      "start_wall_time_ns": 1784830000000000000,
      "completion_wall_time_ns": 1784830000088430000,
      "completion_latency_ns": 88430000,
      "bandwidth_bytes_per_second": 332015153.2,
      "checksum_matches": true
    }
  ],
  "aggregate": {
    "transfer_count": {"total": 1, "completed": 1, "failed": 0},
    "blocks": {"planned": 16, "completed": 16},
    "transferred_bytes": 29360128,
    "service_time_ns": 88430000,
    "makespan_ns": 88430000,
    "service_to_span_ratio": 1.0,
    "service_bandwidth_bytes_per_second": 332015153.2,
    "effective_wall_bandwidth_bytes_per_second": 332015153.2,
    "completion_latency_ns": {
      "count": 1,
      "avg": 88430000.0,
      "p50": 88430000.0,
      "p90": 88430000.0,
      "p99": 88430000.0
    },
    "bandwidth_bytes_per_second": {
      "count": 1,
      "avg": 332015153.2,
      "p50": 332015153.2,
      "p90": 332015153.2,
      "p99": 332015153.2
    }
  }
}
```

Unavailable timestamps, durations, bandwidths, and derived aggregates are
`null`, not zero. With no transfer records, `transfers` is `[]`, counts and
bytes are zero, distributions have count zero, and timing-derived aggregate
values are `null`.

## Timing And Bandwidth

For each completed transfer:

- transfer latency is target-worker monotonic time from `deliver` to
  `poll_completed`;
- per-transfer bandwidth is `transfer_bytes * 1e9 / completion_latency_ns`;
- service time is the sum of completed-transfer durations;
- makespan is the wall-clock span from earliest transfer start to latest
  transfer completion;
- service/span below `1.0x` indicates gaps, near `1.0x` indicates mostly
  serial continuous work, and above `1.0x` indicates overlapping transfer work;
- service-based bandwidth uses service time;
- effective-wall bandwidth uses makespan.

Wall timestamps align processes approximately. Per-transfer latency uses
monotonic timestamps when both events come from the same process clock.

## Request Metrics

`request_metrics.csv` records measured-phase requests only. Important columns:

- `worker_ttft_ns`: worker-observed time to first token;
- `tpot_ns`: standard TPOT, first-to-last output token interval divided by
  one fewer than output-token count;
- `worker_request_latency_ns`: target generation interval;
- `g1_hit_blocks`, `local_g2_hit_blocks`, `remote_g2_hit_blocks`;
- `remote_blocks_planned`, `remote_blocks_completed`;
- `outputs_match` and `first_token_matches`.

## Correctness Evidence

Successful nonzero-ratio artifacts must show:

- at least one planned and completed remote block;
- nonzero transfer bytes;
- matching source and destination SHA-256 checksums;
- identical baseline and measured output text and token IDs;
- `finish_reason == "length"` with exactly OSL output tokens;
- no fatal worker-log lines.

A successful ratio-zero run has no transfer records. Its cacheable prompt
blocks are misses, and G1, local-G2, and remote-G2 hit counts are zero.
