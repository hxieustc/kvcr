# KVCR Secondary-Tier End-to-End Tests

This directory contains a set of correctness / performance regression tests
for the KVCR secondary-tier implementation.

---

## Regression Tests: Correctness and Performance

### Test Categories

Seven tests cover two categories. Always-on tests run on the kvcr main branch
with no extra flags. Feature-gated tests skip automatically when their CLI flag
is absent, so CI pipelines are not broken before the relevant kvcr branch lands.

| File | Type | Always on | Gate flag | One-line purpose |
| --- | --- | --- | --- | --- |
| `test_regression_transfer.py` | Correctness | yes | — | Core KVCR transfer, partial delivery, and service-backed G2 |
| `test_regression_coverage.py` | Correctness | yes | — | Block delivery coverage chain |
| `test_regression_lru.py` | Correctness | no | `--kvcr-policy lru` | LRU eviction does not corrupt data |
| `test_regression_g3.py` | Correctness | no | `--g3-paths` | G3 file-backed tier delivers correct bytes |
| `test_regression_restart.py` | Correctness | no | `--kvcr-service-socket` | KVCR hot-restart preserves KV state |
| `test_regression_budget.py` | Performance | yes | — | NIXL transfer latency relative to cold prefill |
| `test_regression_ttft.py` | Performance | yes | — | Warm vs cold TTFT ratio |

### Test Methodology

All tests start a Dynamo KV router and two `dynamo.vllm` worker
processes (Worker A and Worker B), each on a dedicated GPU:

- Worker A's host-pinned KV cache is filled with known prompts; a request is
then sent to Worker B.
- The router attaches a KVCR plan pointing to A as the KV source;
- B fetches the prefix blocks via NIXL, recomputes the short suffix locally, and
generates output tokens that must exactly match A's saved baseline.

Every test — correctness and performance alike — ends with a decoded-output
comparison: B's generated token IDs are asserted equal to A's local baseline.
This guarantees that timing measurements and block-level assertions are backed
by an end-to-end correctness check, not just protocol-level bookkeeping.

The tests do not modify production vLLM or Dynamo code. An observable KVCR
subclass is installed in a test entry-point process and emits structured JSON
records (`KVCR_TEST_EVENT`) for every significant operation.

---

## Test Architecture and Default Setup

### Startup sequence

```text
+---------------------------------------------------------------------------------------------------+
| Main pytest process                                                                               |
|                                                                                                   |
|  [1] dynamo_env fixture                                                                           |
|      unset NATS_SERVER; select tcp + zmq + unique temporary file discovery                        |
|                                                                                                   |
|  [2] RouterCtx thread                                                                             |
|      asyncio loop + DistributedRuntime + KvRouter(use_kv_events=True)                             |
|      - discovers worker registrations and per-worker KVCR control endpoints                       |
|      - consumes KV events and maintains device/host-pinned overlap indexes                        |
|      - selects the request target and constructs the remote-G2 decision                           |
|                                  ^                                      |                         |
|                                  | KV events (ZMQ)                      | request plane (TCP)     |
+----------------------------------+--------------------------------------+-------------------------+
                                   |                                      |
                      +------------+------------+            +------------v------------+
                      | Worker A subprocess     |            | Worker B subprocess     |
                      | CUDA device 0           |            | CUDA device 1           |
|             [3] --> | dynamo.vllm             |    [5] --> | dynamo.vllm             |
                      | OffloadingConnector     |            | OffloadingConnector     |
                      | TieringOffloadingSpec   |            | TieringOffloadingSpec   |
                      |                         |            |                         |
             [4] fill | GPU KV cache            |            | GPU KV cache            |
               prompts|       |                 |            |                         |
                      |       v                 |            |                         |
                      | primary host-pinned tier|            | primary host-pinned tier|
                      |       |                 |            |              ^          |
                      |       v                 |            |              | deliver  |
                      | KVCR secondary tier     |            | KVCR secondary tier ----+
                      | control PULL            |<-----------| submit_hint(...)         |
                      | tcp://127.0.0.1:23280   |            | tcp://127.0.0.1:23281   |
                      +-------------------------+            +-------------------------+
                                   ^                                      ^
                                   |                                      |
                                   +---------------+  +-------------------+
                                                   |  |
                                      /tmp/dynamo_store_kv_<random>
                                      file discovery backend

  [6] Test sends A's cached prefix through KvRouter with Worker B pinned as target.
  [7] Router attaches {source=A, target=B, source_control_endpoint=A:23280}.
  [8] Worker B calls KVCR submit_hint/deliver for the planned blocks.
  [9] Worker B recomputes the suffix and generates output tokens.
  [10] Test asserts KVCR probes, checksums, and B's output == A's baseline.
```

Startup is asymmetric by design: the router starts with zero required workers,
A starts and fills before B exists, and B starts only after the router observes
A's host-pinned prefix. This ensures the final request has a distinct remote
source (A) and forced target (B) with no pre-existing device cache on B.

### Default topology

| Resource | Worker A | Worker B |
| --- | ---: | ---: |
| CUDA device | 0 | 1 |
| KV-event port | 23080 | 23081 |
| Dynamo system port | 23090 | 23091 |
| Forward-pass metric port | 23180 | 23181 |
| KVCR control port | 23280 | 23281 |

All eight ports must be distinct within a host. Override the defaults when
another process owns a port or when running multiple harness instances
concurrently.

### File discovery backend

The module-scoped `dynamo_env` fixture configures an isolated local backend:

```bash
unset NATS_SERVER
export DYN_REQUEST_PLANE=tcp
export DYN_EVENT_PLANE=zmq
export DYN_DISCOVERY_BACKEND=file
export DYN_FILE_KV=/tmp/dynamo_store_kv_<random>
```

A unique `/tmp/dynamo_store_kv_<random>` directory is created for each test
module and removed after teardown. Previous values are restored on exit.

### Controlled GPU eviction and block count

Fill prompts are generated synthetically from fixed token-ID ranges (no
tokeniser required) with a length driven by `--isl-blocks`:

```text
prompt_tokens   = isl_blocks × BLOCK_SIZE + LOCAL_SUFFIX_TOKENS
                = isl_blocks × 16 + 8
num_gpu_blocks  = ceil((prompt_tokens + max_output_tokens) / 16) + 1
```

`LOCAL_SUFFIX_TOKENS = 8` (half a block) is the portion B always recomputes
locally; it ensures exactly `isl_blocks` complete blocks are offloaded and
transferred. The `+1` accounts for the null block vLLM reserves.

With the default `--isl-blocks 10` and `--max-output-tokens 16`:

```text
prompt_tokens  = 10 × 16 + 8 = 168 tokens
num_gpu_blocks = ceil((168 + 16) / 16) + 1 = 13
```

Three fill prompts use distinct token-ID ranges (starting at 1000, 3000, 5000)
so the router sees no prefix overlap between them. With 13 GPU blocks and
prompts of 11 blocks each (168 / 16 ≈ 11), the second and third fill prompts
force eviction of the first prompt's blocks to host-pinned memory; one prompt
ends up with `device_blocks == 0` and `host_pinned_extension_blocks == 10`.
The test selects that prompt as the transfer candidate, ensuring blocks must
arrive via KVCR and cannot be served from B's device cache.

Between runs in the performance tests, a fourth synthetic token-ID range
(starting at 7000) is sent to B as an eviction flush to clear its GPU prefix
cache before the next measurement.

### Data and output integrity

Every test verifies two layers of correctness:

1. **KV data integrity** — SHA-256 is computed over each pinned source DRAM
   descriptor before the NIXL write (inside the observable KVCR wrapper on A)
   and over each destination descriptor after `poll_completed` confirms success
   (on B). The test compares key sets, byte sizes, and digests. Raw KV data is
   never copied into pytest output.

2. **Decoded output correctness** — A's output token IDs for the selected
   prompt are captured during the fill phase and used as the ground truth.
   After B completes generation, B's streamed token IDs are compared exactly
   against the baseline. Temperature-zero sampling makes both sequences
   deterministic regardless of how many blocks were reused remotely versus
   recomputed locally.

### Common CLI for Verbosity

```text
-v -s --log-cli-level INFO
```

are common CLI to increase the verbosity level.

---

## Correctness Regression Tests

All five correctness tests follow the same end-to-end flow: fill A, wait for
host-only offload, trigger B's transfer, assert probes + checksums + decoded
output. They differ in what additional assertions they make and what feature
branch they target.

### test_regression_transfer — Core KVCR Transfer Protocol

**Name:** `test_router_plan_drives_worker_b_kvcr_calls` /
`test_partial_kvcr_delivery` in `test_regression_transfer.py`

**Purpose:** Verify the detailed KVCR protocol between the router, Worker A,
and Worker B: the router hint carries the correct source endpoint and block
hashes; B calls `submit_hint` with the right fields; B calls `deliver` with
descriptors matching the plan; NIXL transfer completes with all-success
entries; B generates output matching A's baseline.

**Scope:** This is the most detailed protocol test. It asserts:

- Router plan selects A's advertised control endpoint as the source.
- `submit_hint` is called exactly once (setup-only, zero keys) with A's
  endpoint, copy mode, and `block_hashes` matching the plan.
- `deliver` is called with exactly `planned_blocks` descriptors; operation
  handle pairs with `poll_completed`.
- Source (A) and destination (B) SHA-256 checksums match for every delivered
  key.
- Every source descriptor is read from Worker A's service-backed KVCR G2
  region.
- `remote_prompt_tokens == isl_blocks × BLOCK_SIZE` (160 at default
  `--isl-blocks 10`) and `0 < local_prompt_tokens < BLOCK_SIZE`.
- B's output token IDs exactly match A's local baseline.
- NIXL `mem_type` is `"DRAM"` or `"FILE"` (the latter when G3 is active);
  `addr > 0`; `device_Id == 0`.

In partial-delivery mode (`--partial-submit-load PCT`), A withholds
`planned_blocks - floor(planned_blocks × (1 − PCT/100))` descriptors.
The test asserts exactly the expected number of successes and failures, and
that B's output still matches A's baseline despite recomputing the missing
blocks.

**How to run:**

```bash
# Full delivery (default)
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_transfer.py \
  -v -s --gpus 0,1

# Partial delivery (50 % withheld — 1 of 3 blocks delivered)
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_transfer.py \
  -v -s --gpus 0,1 --partial-submit-load 50
```

**Parameters:**

| Flag | Default | Description |
| --- | --- | --- |
| `--gpus` | `0,1` | Two comma-separated GPU indices |
| `--isl-blocks` | `10` | KV blocks shared from A to B (sets prompt length and `num_gpu_blocks`) |
| `--max-output-tokens` | `16` | Tokens generated per request |
| `--eager-ctrl-connect` | `true` | Eager KVCR peer-control setup |
| `--partial-submit-load` | `0.0` | `> 0` enables partial delivery sub-test |

**Expected output — full delivery (default `--isl-blocks 10`):**

```text
[KVCR E2E 01] Router ready: registered_workers=0
[KVCR E2E 05] Router observed Worker A host-only prefix: device_blocks=0 host_pinned_extension_blocks=10
[KVCR E2E 10] Router supplied KVCR plan: blocks=10 source_control_endpoint=tcp://127.0.0.1:23280
[KVCR E2E 14] Worker B fetched remote KV: blocks=10 bytes=<bytes> elapsed_ms=<ms>
[KVCR E2E 15] Source and destination KV checksums matched: blocks=10
[KVCR E2E 16] Worker B computed local suffix and completed generation: remote_prompt_tokens=160
[KVCR E2E 17] Remote-reuse output matched Worker A baseline

=== KVCR HUMAN-READABLE RESULT ===
Prompt:
<selected factual question>
Worker A output (local baseline):
<decoded answer>
Worker B output (remote KV reuse):
<decoded answer>
=== END KVCR HUMAN-READABLE RESULT ===

test_regression_transfer.py::test_router_plan_drives_worker_b_kvcr_calls[eager-True] PASSED
```

**Expected output — partial delivery (`--isl-blocks 10 --partial-submit-load 50`):**

```text
[KVCR E2E 03] Router plan has enough blocks for partial delivery test: expected_delivered=5 planned_blocks=10
[KVCR E2E 04] Worker B received partial KVCR delivery: delivered_blocks=5 failed_blocks=5
[KVCR E2E 05] Partial source/destination checksums matched: blocks=5
[KVCR E2E 06] Worker B output matched baseline despite partial KV delivery

test_regression_transfer.py::test_partial_kvcr_delivery[eager-True] PASSED
```

**Caveats:**

- `--partial-submit-load 0` (default): full delivery test runs, partial test
  skips. `PCT > 0`: partial test runs, full test skips.
- PCT must be large enough to withhold at least one block:
  `floor(isl_blocks × (1 − PCT/100)) < isl_blocks`. For 10 blocks, PCT ≥ 10.
- The full-delivery fixture starts one KVCR service daemon for Worker A; Worker B
  remains on the normal path. Allocation and reclaim behavior remain covered
  in the KVCR repository.
- The fixture sizes the G2 pool from `--kvcr-cpu-bytes`: capacity is
  `floor(bytes / kv_bytes_per_block)` and every fill block must be resident at
  once, or FIFO evicts the ones under test. Raise it for larger models.

---

### test_regression_coverage — Block Delivery Coverage Chain

**Name:** `test_kv_reuse_coverage_does_not_regress` in
`test_regression_coverage.py`

**Purpose:** Detect policy or inventory bugs that silently reduce KV reuse
without causing a KVCR protocol error. Targets regressions in the
`moein/finish_policy` branch (LRU eviction callbacks, `decide_ingest`) and in
the KVCR inventory rebuild path after restart.

**Scope:** Asserts the complete block-count chain:
`host_pinned_extension_blocks (A overlap) ≥ planned_blocks (router plan) ==
len(deliver blocks) (NIXL call) == len(poll_completed entries)`.
Also checks SHA-256 checksums for every delivered key and compares B's
decoded output against A's baseline. A bug at any stage breaks one link.

**How to run:**

```bash
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_coverage.py \
  -v --gpus 0,1
```

**Parameters:** Common flags only (`--gpus`, `--max-output-tokens`,
`--eager-ctrl-connect`). No test-specific flags.

**Expected output — pass:**

```text
test_regression_coverage.py::test_kv_reuse_coverage_does_not_regress[eager-True] PASSED
================== 1 passed, 14 warnings in 90.96s (0:01:30) ===================
```

**Expected output — fail (inventory shrank):**

```text
AssertionError: Router plan covers 2 blocks but A offloaded 3: KVCR inventory
shrank between offload and plan
```

**Expected output — fail (NIXL dropped a block silently):**

```text
AssertionError: NIXL delivered 2 blocks but planned 3: blocks were silently dropped
```

**Expected output — fail (output diverged):**

```text
AssertionError: B's decoded output does not match A's local baseline after
full KV reuse — coverage regression or non-determinism
```

**Caveats:** None — always runs on the main kvcr branch.

---

### test_regression_lru — LRU Eviction Policy

**Name:** `test_lru_eviction_does_not_break_transfer` in
`test_regression_lru.py`

**Purpose:** Verify that the LRU eviction policy added by `moein/finish_policy`
does not corrupt block data, drop needed blocks, or alter deterministic output.

**Scope:** Runs the standard fill-and-transfer flow with LRU configured.
Asserts source/destination SHA-256 checksums and that B's decoded output
exactly matches A's baseline. If `on_ingest`, `on_remove`, or `decide_ingest`
corrupt metadata or evict the wrong blocks, either the checksum comparison or
the output comparison will fail.

**How to run:**

```bash
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_lru.py \
  -v --gpus 0,1 --kvcr-policy lru
```

**Parameters:**

| Flag | Default | Description |
| --- | --- | --- |
| `--kvcr-policy` | `fifo` | Set to `lru` to activate this test |

**Expected output — pass:**

```text
test_regression_lru.py::test_lru_eviction_does_not_break_transfer[eager-True] PASSED
```

**Expected output — skip (flag absent):**

```text
test_regression_lru.py::test_lru_eviction_does_not_break_transfer[eager-True] SKIPPED (requires --kvcr-policy lru)
================== 1 skipped, 14 warnings in 1.52s ========================
```

**Expected output — fail (LRU corrupted block data):**

```text
AssertionError: LRU eviction corrupted block data: source and destination checksums differ
```

**Expected output — fail (output diverged):**

```text
AssertionError: LRU eviction caused output divergence from baseline
```

**Caveats:** Requires the `moein/finish_policy` kvcr branch. The main kvcr
branch does not yet accept a `policy` argument in `KVCRSecondaryTierManager`;
passing `--kvcr-policy lru` without that branch will cause the worker to fail
at startup.

---

### test_regression_g3 — G3 File-Backed Tier

**Name:** `test_g3_tier_delivery_checksums_match` in `test_regression_g3.py`

**Purpose:** Verify that the file-backed G3 tier added by `priel/g3` delivers
correct bytes to B. A page-alignment error or direct-I/O bug produces wrong
data without crashing; only the SHA-256 checksum and output-token comparisons
catch it.

**Scope:** Asserts that at least one delivered block has `mem_type == "FILE"`
(confirming G3 was actually used and did not silently fall back to DRAM),
that source/destination SHA-256 checksums match for all delivered keys, and
that B's decoded output matches A's baseline.

**How to run:**

```bash
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_g3.py \
  -v --gpus 0,1 --g3-paths /dev/shm/kvcr-g3
```

**Parameters:**

| Flag | Default | Description |
| --- | --- | --- |
| `--g3-paths` | *(absent)* | Writable path for the G3 file-backed tier (e.g. `/dev/shm/kvcr-g3`) |

**Expected output — pass:**

```text
test_regression_g3.py::test_g3_tier_delivery_checksums_match[eager-True] PASSED
```

**Expected output — skip (flag absent):**

```text
test_regression_g3.py::test_g3_tier_delivery_checksums_match[eager-True] SKIPPED (requires --g3-paths)
```

**Expected output — fail (G3 silently unused):**

```text
AssertionError: No G3 (FILE) blocks in delivery — G3 tier was not used.
mem_types seen: ['DRAM', 'DRAM', 'DRAM'].
Check that --g3-paths are writable and the kvcr g3 branch is active.
```

**Expected output — fail (data corrupted):**

```text
AssertionError: G3 block checksums differ: possible page-alignment or direct-I/O bug
```

**Caveats:** Requires the `priel/g3` kvcr branch and a writable path (tmpfs
works). The existing `test_regression_transfer.py` assertion
`mem_type in {"DRAM", "FILE"}` accepts G3 blocks, so G3 does not break the
base test.

---

### test_regression_restart — KVCR Hot-Restart Recovery

**Name:** `test_kvcr_restart_preserves_transfer` in
`test_regression_restart.py`

**Purpose:** Verify that B can still fetch KV blocks from A after A's KVCR
sub-process is killed and the KVCR-Guard standby promotes. Covers the
hot-restart and resilient-handoff development branches.

**Scope:** After filling A and waiting for host-only offload, the test kills
the KVCR process (not the vLLM worker) using the `kvcr_pid` emitted in A's
`init` probe. It waits for KVCR-Guard promotion to appear in A's log and for
A's KV inventory to reappear in the router's overlap scores. Then it triggers
B's transfer and asserts SHA-256 checksums and decoded output match baseline.

Detects: broken recovery journal replay, shared-pool re-attachment failure,
ZMQ endpoint loss after restart, G2 inventory not recovered.

**How to run:**

```bash
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_restart.py \
  -v --gpus 0,1 --kvcr-service-socket /tmp/kvcr-service.sock
```

**Parameters:**

| Flag | Default | Description |
| --- | --- | --- |
| `--kvcr-service-socket` | *(absent)* | KVCR service socket path; the daemon must run separately |

**Expected output — pass:**

```text
test_regression_restart.py::test_kvcr_restart_preserves_transfer[eager-True] PASSED
```

**Expected output — skip (flag absent or KVCR is in-process):**

```text
test_regression_restart.py::test_kvcr_restart_preserves_transfer[eager-True] SKIPPED (requires --kvcr-service-socket)
```

**Expected output — fail (inventory did not recover):**

```text
TimeoutError: Worker <id> did not expose host-pinned extension blocks after restart.
```

**Expected output — fail (recovered blocks have wrong data):**

```text
AssertionError: Checksum mismatch after KVCR restart: recovered blocks have wrong data
```

**Expected output — fail (output diverged after restart):**

```text
AssertionError: Output diverged after KVCR restart: recovered KV blocks are corrupt
```

**Caveats:** Only meaningful when KVCR runs as a process separate from the
vLLM worker (KVCR service branches). If `kvcr_pid == vLLM worker pid`,
the test auto-skips with a message explaining that the in-process mode does
not support restart. The KVCR-Guard promotion log pattern matched is `"promoti"`
(prefix of both `"promoting"` and `"promoted"`).

---

## Performance Regression Tests

Both performance tests measure timing AND end-to-end decode correctness. Every
performance test ends with `assert remote_output_ids == local_output_ids` just
like the correctness tests.

Timing checks use two complementary mechanisms:

1. **Absolute guard** — a ratio cap relative to a same-session cold baseline.
   Hardware-agnostic because both measurements run on the same worker in the
   same session. Catches catastrophic hangs without needing a pre-recorded
   threshold.

2. **Baseline comparison** (opt-in via `--perf-baseline <path>`) — catches
   marginal regressions by comparing against a prior run on the **same
   hardware**. The file is an **append-only JSONL log**: every execution
   appends one JSON record containing the run name, timestamp, CLI metadata,
   raw per-run measurements, and averages. When comparing, the most recent
   prior record for the same test is used as the baseline; any average more
   than 20% worse fails. Example file after two runs:

   ```jsonl
   {"averages":{"budget_cold_ms":{"avg":145.2,"max":147.5,"min":143.0,"std":2.1},"budget_transfer_ms":{"avg":510.0,"max":518.0,"min":502.0,"std":8.0}},"cli":{"block_size":64,"gpus":[2,3],"isl_blocks":10,"runs":4,...},"raw":{"cold_ms":[143.0,144.5,146.0,145.0],"transfer_ms":[520.0,504.0,518.0,510.0]},"run_name":"main_branch","test":"budget","timestamp":"2026-08-08T10:00:00Z"}
   {"averages":{"budget_cold_ms":{"avg":147.1,"max":149.0,"min":145.0,"std":2.0},"budget_transfer_ms":{"avg":850.0,"max":900.0,"min":820.0,"std":40.0}},"cli":{...},"raw":{...},"run_name":"feature_lru","test":"budget","timestamp":"2026-08-08T11:00:00Z"}
   ```

   `raw` contains all measurements including the warmup run (index 0).
   `averages` contains stats computed over runs 1..N only (warmup excluded).
   Comparison uses `averages[metric]["avg"]` from the prior entry.

   Use `--run-name` to label each execution. Use `--runs N` to repeat each
   measurement N times with B's GPU cache evicted between runs. The **first
   run is always excluded as warmup**; avg/std/min/max are computed from
   runs 2..N. Use `--runs >= 3` for meaningful statistics (1 warmup + at
   least 2 measured runs). Both budget and ttft tests share one JSONL file,
   tagging their entries with `"test": "budget"` and `"test": "ttft"`.

   The `cli` block in each entry is populated automatically from
   `HarnessConfig.perf_cli_metadata()`, which includes `block_size`,
   `isl_blocks`, and all other performance-relevant flags. Adding a new CLI
   flag to `perf_cli_metadata()` is the only change needed to propagate it
   into all future baseline entries.

---

### test_regression_budget — Transfer Latency Budget

**Name:** `test_transfer_completes_within_cold_prefill_budget` in
`test_regression_budget.py`

**Purpose:** Detect slowdowns in the NIXL transfer path — NIXL hangs, G3 I/O
stalls, KVCR service socket round-trip overhead, transfer-lifecycle refactor
regressions.

**Scope:** Measures two timings on Worker B:

- `cold_ms`: time for B to recompute `COLD_PROBE_PROMPT` from scratch (same
  length as fill prompt, no KVCR source available).
- `transfer_ms`: time from request submission to `poll_completed` success for
  the warm fill-prompt tokens (KVCR delivers prefix from A).

Asserts `transfer_ms ≤ cold_ms × 10` (absolute guard). With
`--perf-baseline`, also asserts `budget_transfer_ms ≤ baseline × 1.20`.
After the timing check, B completes full generation and output is compared
against A's baseline.

**How to run:**

```bash
# Without baseline (absolute guard only)
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_budget.py \
  -v -s --gpus 0,1

# With baseline (run once per branch on same hardware)
# Step 1 — baseline branch:
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_budget.py \
  -v -s --gpus 0,1 --perf-baseline /tmp/kvcr_perf.json
# Step 2 — target branch:
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_budget.py \
  -v -s --gpus 0,1 --perf-baseline /tmp/kvcr_perf.json
```

**Parameters:**

| Flag | Default | Description |
| --- | --- | --- |
| `--gpus` | `0,1` | Two comma-separated GPU indices |
| `--isl-blocks` | `10` | KV blocks shared; sets prompt length for both cold and warm paths |
| `--runs` | `1` | Repeat each timed measurement N times and use the average |
| `--run-name` | *(empty)* | Label for this execution in the JSONL baseline file |
| `--perf-baseline` | *(absent)* | Path to JSONL baseline file |

**Expected output — pass (no baseline, single run):**

```text
[BUDGET] cold=145ms  transfer=510ms  ratio=3.52x  (absolute cap: 10.0x = 1448ms)
test_regression_budget.py::test_transfer_completes_within_cold_prefill_budget[eager-True] PASSED
```

**Expected output — pass (4 runs, baseline write, Step 1; first run excluded as warmup):**

```text
[BUDGET] runs=4 (excl. warmup)
  cold:     avg=145ms  std=1.5ms  min=143ms  max=147ms
  transfer: avg=510ms  std=8.0ms  min=502ms  max=518ms
  ratio=3.52x  (absolute cap: 10.0x = 1448ms)
[BUDGET] first execution recorded in /tmp/kvcr_perf.json
test_regression_budget.py::test_transfer_completes_within_cold_prefill_budget[eager-True] PASSED
```

**Expected output — pass (baseline compare, Step 2, no regression):**

```text
[BUDGET] runs=4 (excl. warmup)
  cold:     avg=147ms  std=2.0ms  min=145ms  max=149ms
  transfer: avg=512ms  std=7.0ms  min=505ms  max=520ms
  ratio=3.48x  (absolute cap: 10.0x = 1466ms)
[BUDGET] comparing against run 'main_branch' (2026-08-08T10:00:00Z)
test_regression_budget.py::test_transfer_completes_within_cold_prefill_budget[eager-True] PASSED
```

**Expected output — fail (absolute guard, NIXL hang):**

```text
AssertionError: NIXL transfer took 1832ms; cold prefill took 141ms;
budget (10.0x) = 1410ms — possible latency regression in KVCR transfer path
```

**Expected output — fail (baseline comparison, >20% slower):**

```text
AssertionError: Performance regression detected:
  budget_transfer_ms: 850.0ms vs baseline 504.0ms (+68.7%, limit +20%)
```

**Expected output — fail (output diverged):**

```text
AssertionError: B's decoded output does not match A's local baseline —
KVCR transfer delivered correct bytes but decode diverged
```

**Caveats:** On Qwen3-0.6B the observed `transfer_ms / cold_ms` ratio is
~3–4× because the fixed ZMQ peer-control handshake adds ~350 ms regardless
of block count; the 10× absolute cap is sized accordingly. Tighten for larger
models where NIXL data transfer dominates.

---

### test_regression_ttft — Warm vs Cold TTFT

**Name:** `test_kv_reuse_ttft_does_not_regress` in `test_regression_ttft.py`

**Purpose:** Detect regressions in the KVCR control or transfer path that
would make B's TTFT with KVCR reuse worse than a reference ceiling. Also
surfaces whether KVCR actually reduced compute by comparing warm TTFT
(NIXL prefix fetch + short local suffix) against cold TTFT (full recompute).

**Scope:** Measures two TTFT values on Worker B:

- `cold_ttft_ms`: total time for B to process `COLD_PROBE_PROMPT` (no KVCR
  source) with `max_tokens=1`. Captures prefill + first decode.
- `warm_ttft_ms`: time from request submission to first token arrival for the
  fill-prompt tokens, measured via `GenerationHandle.first_chunk_time`.
  `start_generation` is used with `max_output_tokens` so the full decoded
  output is also captured for correctness comparison.

Asserts `warm_ttft_ms ≤ cold_ttft_ms × 20` (absolute guard). With
`--perf-baseline`, also asserts `ttft_warm_ms ≤ baseline × 1.20`.
After timing, B's full decoded output is compared against A's baseline.

**How to run:**

```bash
# Without baseline (absolute guard only)
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_ttft.py \
  -v -s --gpus 0,1

# With baseline (run once per branch on same hardware)
# Step 1 — baseline branch:
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_ttft.py \
  -v -s --gpus 0,1 --perf-baseline /tmp/kvcr_perf.json
# Step 2 — target branch:
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_ttft.py \
  -v -s --gpus 0,1 --perf-baseline /tmp/kvcr_perf.json
```

**Parameters:**

| Flag | Default | Description |
| --- | --- | --- |
| `--gpus` | `0,1` | Two comma-separated GPU indices |
| `--isl-blocks` | `10` | KV blocks shared; higher values increase prefill savings relative to ZMQ overhead |
| `--max-output-tokens` | `16` | Tokens generated in the warm decode pass |
| `--runs` | `1` | Repeat each timed measurement N times and use the average |
| `--run-name` | *(empty)* | Label for this execution in the JSONL baseline file |
| `--perf-baseline` | *(absent)* | Path to JSONL baseline file |

**Expected output — pass (no baseline, single run, default `--isl-blocks 10`):**

```text
[TTFT] cold=195ms  warm=220ms  ratio=1.13x  (absolute cap: 20.0x = 3900ms)
test_regression_ttft.py::test_kv_reuse_ttft_does_not_regress[eager-True] PASSED
```

**Expected output — pass (4 runs, baseline write, Step 1; first run excluded as warmup):**

```text
[TTFT] runs=4 (excl. warmup)
  cold: avg=194ms  std=3.5ms  min=190ms  max=198ms
  warm: avg=218ms  std=5.0ms  min=213ms  max=224ms
  ratio=1.12x  (absolute cap: 20.0x = 3880ms)
[TTFT] first execution recorded in /tmp/kvcr_perf.json
test_regression_ttft.py::test_kv_reuse_ttft_does_not_regress[eager-True] PASSED
```

**Expected output — pass (baseline compare, Step 2, no regression):**

```text
[TTFT] runs=4 (excl. warmup)
  cold: avg=196ms  std=2.8ms  min=193ms  max=200ms
  warm: avg=221ms  std=4.5ms  min=216ms  max=227ms
  ratio=1.13x  (absolute cap: 20.0x = 3920ms)
[TTFT] comparing against run 'main_branch' (2026-08-08T10:00:00Z)
test_regression_ttft.py::test_kv_reuse_ttft_does_not_regress[eager-True] PASSED
```

The router's per-request timing confirms KVCR delivered 160 tokens at the
default `--isl-blocks 10` (visible with `-s`):

```json
"timing": {"ttft_ms": 218.3, "prefill_time_ms": 35.1},
"cached_tokens": 160
```

**Expected output — fail (absolute guard, NIXL stall):**

```text
AssertionError: Warm TTFT (3200ms) exceeded 20.0x cold TTFT (137ms,
cap=2740ms) — possible regression in KVCR transfer path
```

**Expected output — fail (baseline comparison, >20% slower):**

```text
AssertionError: Performance regression detected:
  ttft_warm_ms: 312.0ms vs baseline 156.0ms (+100.0%, limit +20%)
```

**Expected output — fail (output diverged):**

```text
AssertionError: B's decoded output does not match A's local baseline —
KVCR prefix delivered correct bytes but decode diverged
```

**Caveats:** At `--isl-blocks 10` on Qwen3-0.6B, the warm/cold TTFT ratio is
~1.1–1.5×: the ZMQ peer-control handshake (~350 ms fixed overhead) still
dominates, but 160-token prefill savings narrow the gap versus the old default
of 48 tokens. For large models where prefill time exceeds the handshake
overhead, the ratio falls below 1× (warm is faster than cold). The 20×
absolute cap is intentionally wide; `--perf-baseline` with `--runs 3` is the
primary regression signal. Increase `--isl-blocks` and/or use a larger model
to make the warm-vs-cold improvement more pronounced.

---

## Running All Tests

Always-on tests, no flags (default `--isl-blocks 10`):

```bash
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_transfer.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_coverage.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_budget.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_ttft.py \
  -v -s --gpus 0,1
```

Performance tests with 3 averaged runs and branch-to-branch baseline
comparison (run on the baseline branch first, then on the target branch, same
machine):

```bash
# Step 1 — baseline branch (4 runs: 1 warmup + 3 measured)
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_budget.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_ttft.py \
  -v -s --gpus 0,1 --runs 4 --run-name main_branch \
  --perf-baseline /tmp/kvcr_perf.json

# Step 2 — target branch (same machine, same GPUs)
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_budget.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_ttft.py \
  -v -s --gpus 0,1 --runs 4 --run-name feature_branch \
  --perf-baseline /tmp/kvcr_perf.json
```

Full suite with all feature flags (when relevant kvcr branches are active):

```bash
.venv/bin/python -m pytest \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_transfer.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_coverage.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_budget.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_ttft.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_lru.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_g3.py \
  tests/v1/kv_offload/kvcr-tests/kvcr-e2e/test_regression_restart.py \
  -v -s --gpus 0,1 \
  --isl-blocks 10 \
  --runs 3 --run-name my_branch \
  --kvcr-policy lru \
  --g3-paths /dev/shm/kvcr-g3 \
  --kvcr-service-socket /tmp/kvcr-service.sock \
  --perf-baseline /tmp/kvcr_perf.json
```

---

## Environment Variables

All CLI flags can be set via environment variable. Precedence: CLI > env >
default.

| Variable | CLI flag | Default | Description |
| --- | --- | --- | --- |
| `KVCR_E2E_MODEL` | `--model` | `Qwen/Qwen3-0.6B-FP8` | Model path or HF ID |
| `KVCR_E2E_PYTHON` | `--python` | current interpreter | Worker Python executable |
| `KVCR_E2E_VLLM_DIR` | `--vllm-dir` | repo root | KVCR checkout (worker cwd; vLLM is the installed package) |
| `KVCR_E2E_GPUS` | `--gpus` | `0,1` | Two comma-separated GPU indices |
| `KVCR_E2E_KV_EVENT_PORTS` | `--kv-event-ports` | `23080,23081` | ZMQ KV-event ports |
| `KVCR_E2E_SYSTEM_PORTS` | `--system-ports` | `23090,23091` | Dynamo system ports |
| `KVCR_E2E_FPM_PORTS` | `--fpm-ports` | `23180,23181` | Forward-pass metric ports |
| `KVCR_E2E_CONTROL_PORTS` | `--control-ports` | `23280,23281` | KVCR control ports |
| `KVCR_E2E_EAGER_CTRL_CONNECT` | `--eager-ctrl-connect` | `true` | Eager peer-control setup |
| `KVCR_E2E_MAX_OUTPUT_TOKENS` | `--max-output-tokens` | `16` | Tokens per request |
| `KVCR_E2E_PARTIAL_SUBMIT_LOAD` | `--partial-submit-load` | `0.0` | Partial delivery percentage |
| `KVCR_E2E_KVCR_POLICY` | `--kvcr-policy` | `fifo` | Eviction policy (`fifo` or `lru`) |
| `KVCR_E2E_KVCR_CPU_BYTES` | `--kvcr-cpu-bytes` | `100000000` | CPU bytes for host-pinned offload |
| `KVCR_E2E_G3_PATHS` | `--g3-paths` | *(absent)* | Comma-separated G3 tier paths |
| `KVCR_E2E_KVCR_SERVICE_SOCKET` | `--kvcr-service-socket` | *(absent)* | KVCR service socket |
| `KVCR_E2E_PERF_BASELINE` | `--perf-baseline` | *(absent)* | Path to JSONL baseline for comparison |
| `KVCR_E2E_RUNS` | `--runs` | `1` | Timed measurement repetitions per performance test |
| `KVCR_E2E_RUN_NAME` | `--run-name` | *(empty)* | Label stored in each JSONL baseline entry |
| `KVCR_E2E_ISL_BLOCKS` | `--isl-blocks` | `10` | KV blocks to share from A to B via KVCR |
