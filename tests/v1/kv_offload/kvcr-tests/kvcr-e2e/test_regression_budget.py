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
    parse_probe_records,
    start_generation,
    wait_for_host_only_candidate,
    wait_for_probe,
    wait_for_worker_ids,
)

# Absolute guard: catches catastrophic hangs even without a baseline file.
# ZMQ peer-control handshake adds fixed overhead, so the ratio is typically
# 3-7x on small models; 10x flags only true hangs.
TRANSFER_LATENCY_BUDGET_FACTOR = 10.0

_TEST_NAME = "budget"


@pytest.mark.timeout(600)
def test_transfer_completes_within_cold_prefill_budget(
    harness_config: HarnessConfig,
    router: RouterCtx,
    start_worker_a: Callable[[], WorkerHandle],
    start_worker_b: Callable[[], WorkerHandle],
) -> None:
    """Assert NIXL transfer doesn't regress vs a baseline or absolute cap.

    With --runs N the loop executes N times. The first run is treated as a
    warmup and excluded from statistics; avg/std/min/max are computed from
    runs 2..N. Between runs B's GPU prefix cache is evicted. Use --runs >= 3
    for meaningful statistics (1 warmup + at least 2 measured runs).

    Two complementary checks run in every invocation:
    1. Absolute: transfer_ms <= cold_ms * 10x  (always, catches hangs)
    2. Baseline: if --perf-baseline is set, compare avg against the most
       recent prior execution for this test (20% regression cap).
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
    transfer_raw: list[float] = []

    for run_idx in range(harness_config.runs):
        if run_idx > 0:
            generate(harness_config, router, eviction_ids, target_id, max_tokens=1)

        cold_start = time.monotonic()
        generate(harness_config, router, cold_token_ids, target_id, max_tokens=1)
        cold_raw.append((time.monotonic() - cold_start) * 1000)

        probe_offset = len(parse_probe_records(worker_b.log_text()))

        transfer_start = time.monotonic()
        generation = start_generation(
            harness_config,
            router,
            token_ids,
            target_id,
            max_tokens=harness_config.max_output_tokens,
        )
        try:
            wait_for_probe(
                worker_b,
                "poll_completed",
                predicate=lambda r: any(
                    result.get("entries") and all(result["entries"].values())
                    for result in r.get("results", ())
                ),
                timeout=90,
                record_offset=probe_offset,
            )
            transfer_raw.append((time.monotonic() - transfer_start) * 1000)
            generation.future.result(timeout=90)

            remote_output_ids = [
                token_id
                for chunk in generation.chunks
                for token_id in chunk.get("token_ids", ())
            ]
            assert remote_output_ids == local_output_ids, (
                f"Run {run_idx + 1}: B's decoded output does not match "
                "A's local baseline — KVCR transfer delivered correct bytes "
                "but decode diverged"
            )
        finally:
            if not generation.future.done():
                generation.cancel()

    # Exclude the first run (warmup) from statistics when more than one run.
    measured_cold = cold_raw[1:] if len(cold_raw) > 1 else cold_raw
    measured_transfer = transfer_raw[1:] if len(transfer_raw) > 1 else transfer_raw

    cold_stats = compute_stats(measured_cold)
    transfer_stats = compute_stats(measured_transfer)
    cold_ms = cold_stats["avg"]
    transfer_ms = transfer_stats["avg"]
    budget_ms = cold_ms * TRANSFER_LATENCY_BUDGET_FACTOR
    runs = harness_config.runs
    warmup_note = " (excl. warmup)" if runs > 1 else ""

    out = sys.__stdout__ or sys.stdout
    if runs > 1:
        out.write(
            f"\n[BUDGET] runs={runs}{warmup_note}\n"
            f"  cold:     avg={cold_ms:.0f}ms  std={cold_stats['std']:.1f}ms"
            f"  min={cold_stats['min']:.0f}ms  max={cold_stats['max']:.0f}ms\n"
            f"  transfer: avg={transfer_ms:.0f}ms  std={transfer_stats['std']:.1f}ms"
            f"  min={transfer_stats['min']:.0f}ms  max={transfer_stats['max']:.0f}ms\n"
            f"  ratio={transfer_ms / cold_ms:.2f}x"
            f"  (absolute cap: {TRANSFER_LATENCY_BUDGET_FACTOR}x = {budget_ms:.0f}ms)\n"
        )
    else:
        out.write(
            f"\n[BUDGET] cold={cold_ms:.0f}ms  transfer={transfer_ms:.0f}ms"
            f"  ratio={transfer_ms / cold_ms:.2f}x"
            f"  (absolute cap: {TRANSFER_LATENCY_BUDGET_FACTOR}x = {budget_ms:.0f}ms)\n"
        )
    out.flush()

    assert transfer_ms <= budget_ms, (
        f"NIXL transfer took {transfer_ms:.0f}ms; cold prefill took "
        f"{cold_ms:.0f}ms; budget ({TRANSFER_LATENCY_BUDGET_FACTOR}x) "
        f"= {budget_ms:.0f}ms — possible latency regression in KVCR "
        "transfer path"
    )

    if harness_config.perf_baseline is not None:
        averages = {
            "budget_cold_ms": cold_stats,
            "budget_transfer_ms": transfer_stats,
        }
        append_perf_execution(
            harness_config.perf_baseline,
            _TEST_NAME,
            harness_config.run_name,
            harness_config.perf_cli_metadata(),
            {"cold_ms": cold_raw, "transfer_ms": transfer_raw},
            averages,
        )
        if prior_entries:
            prior = prior_entries[-1]
            out.write(
                f"[BUDGET] comparing against run '{prior.get('run_name', '')}' "
                f"({prior.get('timestamp', '')})\n"
            )
            out.flush()
            assert_no_perf_regression(prior["averages"], averages)
        else:
            out.write(
                f"[BUDGET] first execution recorded in {harness_config.perf_baseline}\n"
            )
            out.flush()
