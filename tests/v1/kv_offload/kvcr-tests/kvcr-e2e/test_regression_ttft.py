# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import sys
import time
from collections.abc import Callable

import pytest
from helpers import (
    HarnessConfig,
    RouterCtx,
    WorkerHandle,
    append_perf_execution,
    assert_no_perf_regression,
    compute_stats,
    fill_worker,
    generate,
    load_perf_entries,
    make_cold_token_ids,
    start_generation,
    wait_for_host_only_candidate,
    wait_for_worker_ids,
)

# Absolute guard: catches catastrophic hangs even without a baseline file.
# On Qwen3-0.6B the ratio is ~1.1-1.5x at --isl-blocks 10; 20x flags only
# true stalls in the KVCR control/transfer path.
TTFT_REGRESSION_FACTOR = 20.0

_TEST_NAME = "ttft"


@pytest.mark.timeout(600)
def test_kv_reuse_ttft_does_not_regress(
    harness_config: HarnessConfig,
    router: RouterCtx,
    start_worker_a: Callable[[], WorkerHandle],
    start_worker_b: Callable[[], WorkerHandle],
) -> None:
    """Assert warm TTFT (KVCR prefix + local suffix) doesn't regress vs cold.

    With --runs N the loop executes N times. The first run is treated as a
    warmup and excluded from statistics; avg/std/min/max are computed from
    runs 2..N. Between runs B's GPU prefix cache is evicted. Use --runs >= 3
    for meaningful statistics (1 warmup + at least 2 measured runs).

    Two complementary checks run in every invocation:
    1. Absolute: warm_ttft <= cold_ttft * 20x  (always, catches hangs)
    2. Baseline: if --perf-baseline is set, compare avg against the most
       recent prior execution for this test (20% regression cap).

    The warm path uses start_generation with max_output_tokens so that the
    full decoded output can be compared against A's baseline. TTFT is taken
    from GenerationHandle.first_chunk_time.
    """
    worker_a = start_worker_a()
    ids_after_a = wait_for_worker_ids(router, 1, (worker_a,))
    source_id = next(iter(ids_after_a))

    fill_token_lists, local_outputs = fill_worker(harness_config, router, source_id)
    token_ids, _ = wait_for_host_only_candidate(router, fill_token_lists, source_id)
    local_output_ids = local_outputs[tuple(token_ids)]

    worker_b = start_worker_b()
    all_ids = wait_for_worker_ids(router, 2, (worker_a, worker_b))
    target_id = next(iter(all_ids - {source_id}))

    cold_token_ids = make_cold_token_ids(harness_config)
    eviction_ids = next(t for t in fill_token_lists if t != token_ids)

    prior_entries = (
        load_perf_entries(harness_config.perf_baseline, _TEST_NAME)
        if harness_config.perf_baseline is not None
        else []
    )

    cold_raw: list[float] = []
    warm_raw: list[float] = []

    for run_idx in range(harness_config.runs):
        if run_idx > 0:
            generate(harness_config, router, eviction_ids, target_id, max_tokens=1)

        cold_start = time.monotonic()
        generate(harness_config, router, cold_token_ids, target_id, max_tokens=1)
        cold_raw.append((time.monotonic() - cold_start) * 1000)

        warm_start = time.monotonic()
        warm_gen = start_generation(
            harness_config,
            router,
            token_ids,
            target_id,
            max_tokens=harness_config.max_output_tokens,
        )
        try:
            warm_gen.future.result(timeout=90)
        finally:
            if not warm_gen.future.done():
                warm_gen.cancel()

        first_chunk = warm_gen.first_chunk_time
        warm_raw.append(
            (first_chunk - warm_start) * 1000
            if first_chunk is not None
            else (time.monotonic() - warm_start) * 1000
        )

        remote_output_ids = [
            token_id
            for chunk in warm_gen.chunks
            for token_id in chunk.get("token_ids", ())
        ]
        assert remote_output_ids == local_output_ids, (
            f"Run {run_idx + 1}: B's decoded output does not match "
            "A's local baseline — KVCR prefix delivered correct bytes "
            "but decode diverged"
        )

    # Exclude the first run (warmup) from statistics when more than one run.
    measured_cold = cold_raw[1:] if len(cold_raw) > 1 else cold_raw
    measured_warm = warm_raw[1:] if len(warm_raw) > 1 else warm_raw

    cold_stats = compute_stats(measured_cold)
    warm_stats = compute_stats(measured_warm)
    cold_ttft_ms = cold_stats["avg"]
    warm_ttft_ms = warm_stats["avg"]
    ratio = warm_ttft_ms / cold_ttft_ms
    cap_ms = cold_ttft_ms * TTFT_REGRESSION_FACTOR
    runs = harness_config.runs
    warmup_note = " (excl. warmup)" if runs > 1 else ""

    out = sys.__stdout__ or sys.stdout
    if runs > 1:
        out.write(
            f"\n[TTFT] runs={runs}{warmup_note}\n"
            f"  cold: avg={cold_ttft_ms:.0f}ms  std={cold_stats['std']:.1f}ms"
            f"  min={cold_stats['min']:.0f}ms  max={cold_stats['max']:.0f}ms\n"
            f"  warm: avg={warm_ttft_ms:.0f}ms  std={warm_stats['std']:.1f}ms"
            f"  min={warm_stats['min']:.0f}ms  max={warm_stats['max']:.0f}ms\n"
            f"  ratio={ratio:.2f}x"
            f"  (absolute cap: {TTFT_REGRESSION_FACTOR}x = {cap_ms:.0f}ms)\n"
        )
    else:
        out.write(
            f"\n[TTFT] cold={cold_ttft_ms:.0f}ms  warm={warm_ttft_ms:.0f}ms"
            f"  ratio={ratio:.2f}x"
            f"  (absolute cap: {TTFT_REGRESSION_FACTOR}x = {cap_ms:.0f}ms)\n"
        )
    out.flush()

    assert warm_ttft_ms <= cap_ms, (
        f"Warm TTFT ({warm_ttft_ms:.0f}ms) exceeded {TTFT_REGRESSION_FACTOR}x "
        f"cold TTFT ({cold_ttft_ms:.0f}ms, cap={cap_ms:.0f}ms) — "
        "possible regression in KVCR transfer path (NIXL hang, ZMQ stall, "
        "G3 I/O block, or KVCR control channel latency spike)"
    )

    if harness_config.perf_baseline is not None:
        averages = {
            "ttft_cold_ms": cold_stats,
            "ttft_warm_ms": warm_stats,
        }
        append_perf_execution(
            harness_config.perf_baseline,
            _TEST_NAME,
            harness_config.run_name,
            harness_config.perf_cli_metadata(),
            {"cold_ttft_ms": cold_raw, "warm_ttft_ms": warm_raw},
            averages,
        )
        if prior_entries:
            prior = prior_entries[-1]
            out.write(
                f"[TTFT] comparing against run '{prior.get('run_name', '')}' "
                f"({prior.get('timestamp', '')})\n"
            )
            out.flush()
            assert_no_perf_regression(prior["averages"], averages)
        else:
            out.write(
                f"[TTFT] first execution recorded in {harness_config.perf_baseline}\n"
            )
            out.flush()
