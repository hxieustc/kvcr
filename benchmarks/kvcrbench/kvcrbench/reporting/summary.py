# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from pathlib import Path

from benchmarks.kvcrbench.kvcrbench.reporting.formatting import (
    MIB,
    UNAVAILABLE,
    display_bytes,
    display_completed_planned,
    display_mib_per_second,
    display_milliseconds,
    display_nonnegative_integer,
    display_nonnegative_number,
    display_nonnegative_percent,
    display_positive_milliseconds,
    display_rate,
    display_scaled_nonnegative,
    display_with_unit,
    display_worker_id,
    is_integer_at_least,
    mapping,
    nested,
    render_dashboard,
    render_dashboard_section,
    render_failures,
)
from benchmarks.kvcrbench.kvcrbench.reporting.tables import render_dashboard_rows


def render_summary(run_dir: Path, summary: Mapping[str, object]) -> str:
    correctness = mapping(summary.get("correctness"))
    metrics = mapping(summary.get("metrics"))
    transfers = mapping(summary.get("transfers"))
    verdict = "PASSED" if correctness.get("passed") is True else "FAILED"
    sections = [f"Run directory:\n{textwrap.indent(str(run_dir), '  ')}"]

    failures = correctness.get("failures")
    if isinstance(failures, list) and failures:
        sections.append(render_failures(failures))

    sections.extend(
        (
            _render_run_outcome(mapping(summary.get("run_outcome"))),
            _render_target_generation(metrics),
            _render_cache_effectiveness(metrics),
            _render_remote_transfer(transfers),
            _render_balance(
                "WORKER BALANCE",
                mapping(summary.get("worker_metrics")),
            ),
            _render_balance(
                "PAIR BALANCE",
                mapping(summary.get("pair_metrics")),
            ),
            _render_execution_throughput(mapping(summary.get("timing"))),
            _render_bottleneck_indicators(metrics),
        )
    )
    if "cache_capacity" in summary:
        sections.append(_render_cache_capacity(mapping(summary["cache_capacity"])))
    return render_dashboard(f"KVCRBENCH RESULT: {verdict}", sections)


def _render_run_outcome(outcome: Mapping[str, object]) -> str:
    rows = (
        (
            "Requests completed / expected",
            display_completed_planned(
                nested(outcome, "requests", "completed"),
                nested(outcome, "requests", "expected"),
            ),
        ),
        (
            "Transfers completed / total",
            display_completed_planned(
                nested(outcome, "transfers", "completed"),
                nested(outcome, "transfers", "total"),
            ),
        ),
        (
            "Output tokens completed / expected",
            display_completed_planned(
                nested(outcome, "output_tokens", "completed"),
                nested(outcome, "output_tokens", "expected"),
            ),
        ),
    )
    return render_dashboard_section(
        "RUN OUTCOME",
        render_dashboard_rows(("Metric", "Value"), rows, right_aligned=(1,)),
    )


def _render_balance(
    title: str,
    groups: Mapping[str, object],
) -> str:
    assigned = [
        value
        for group in groups.values()
        if (value := nested(mapping(group), "assigned_requests")) is not None
        and is_integer_at_least(value, minimum=0)
    ]
    completed = sum(
        value
        for group in groups.values()
        if (value := nested(mapping(group), "completed_requests")) is not None
        and is_integer_at_least(value, minimum=0)
    )
    failed = sum(
        value
        for group in groups.values()
        if (value := nested(mapping(group), "failed_requests")) is not None
        and is_integer_at_least(value, minimum=0)
    )
    rows = (
        ("Groups", display_nonnegative_integer(len(groups))),
        (
            "Assigned min / max",
            f"{min(assigned)} / {max(assigned)}" if assigned else UNAVAILABLE,
        ),
        ("Completed", display_nonnegative_integer(completed)),
        ("Failed", display_nonnegative_integer(failed)),
    )
    return render_dashboard_section(
        title,
        render_dashboard_rows(("Metric", "Value"), rows, right_aligned=(1,)),
    )


def _render_execution_throughput(timing: Mapping[str, object]) -> str:
    rows = (
        (
            "Online execution",
            display_with_unit(
                display_milliseconds(timing.get("online_execution_time_ns")),
                "ms",
            ),
            display_with_unit(
                display_nonnegative_number(timing.get("online_requests_per_second")),
                "req/s",
            ),
        ),
        (
            "Preparation",
            display_with_unit(
                display_milliseconds(timing.get("preparation_time_ns")),
                "ms",
            ),
            UNAVAILABLE,
        ),
        (
            "End-to-end scenario",
            display_with_unit(
                display_milliseconds(timing.get("scenario_time_ns")),
                "ms",
            ),
            display_with_unit(
                display_nonnegative_number(timing.get("scenario_requests_per_second")),
                "req/s",
            ),
        ),
    )
    return render_dashboard_section(
        "EXECUTION THROUGHPUT",
        render_dashboard_rows(
            ("Interval", "Time", "Throughput"),
            rows,
            right_aligned=(1, 2),
        ),
    )


def _distribution_row(
    metrics: Mapping[str, object],
    path: tuple[str, ...],
    label: str,
    unit: str,
    *,
    divisor: int = 1,
) -> tuple[str, ...]:
    def display(key: str) -> str:
        value = nested(metrics, *path, key)
        if divisor == 1:
            return display_nonnegative_number(value)
        return display_scaled_nonnegative(value, divisor=divisor)

    return (
        label,
        unit,
        display_nonnegative_integer(nested(metrics, *path, "count")),
        display("avg"),
        display("p50"),
        display("p90"),
        display("p99"),
    )


def _render_target_generation(metrics: Mapping[str, object]) -> str:
    headers = ("Metric", "Unit", "Samples", "Average", "P50", "P90", "P99")
    rows = (
        _distribution_row(
            metrics,
            ("target_generation", "request_latency_ms"),
            "Request latency",
            "ms",
        ),
        _distribution_row(metrics, ("ttft_ms",), "TTFT", "ms"),
        _distribution_row(metrics, ("tpot_ms",), "TPOT", "ms"),
        _distribution_row(
            metrics,
            ("target_generation", "output_rate_tokens_per_second"),
            "Output rate",
            "tok/s",
        ),
    )
    return render_dashboard_section(
        "TARGET GENERATION",
        render_dashboard_rows(headers, rows, right_aligned=range(2, 7)),
    )


def _render_cache_effectiveness(metrics: Mapping[str, object]) -> str:
    headers = ("Tier", "Hits / Cacheable", "Hit rate")
    denominator = nested(metrics, "cache_hits", "cacheable_prompt_blocks")
    rows = []
    for label, key in (
        ("G1", "g1"),
        ("Local G2", "local_g2"),
        ("Remote G2", "remote_g2"),
        ("All G2", "aggregated_g2"),
        ("Any cache", "any_cache"),
        ("Misses", "misses"),
    ):
        rows.append(
            (
                label,
                display_completed_planned(
                    nested(metrics, "cache_hits", key, "hit_blocks"),
                    denominator,
                ),
                display_rate(nested(metrics, "cache_hits", key, "hit_rate")),
            )
        )
    return render_dashboard_section(
        "CACHE EFFECTIVENESS",
        render_dashboard_rows(headers, rows, right_aligned=(1, 2)),
    )


def _render_remote_transfer(transfers: Mapping[str, object]) -> str:
    ratio = display_nonnegative_number(nested(transfers, "service_to_span_ratio"))
    if ratio != UNAVAILABLE:
        ratio = f"{ratio}x"
    summary = render_dashboard_rows(
        (
            "Transfers",
            "Blocks",
            "Data",
            "Service time",
            "Makespan",
            "Service / span",
        ),
        (
            (
                display_completed_planned(
                    nested(transfers, "transfer_count", "completed"),
                    nested(transfers, "transfer_count", "total"),
                ),
                display_completed_planned(
                    nested(transfers, "blocks", "completed"),
                    nested(transfers, "blocks", "planned"),
                ),
                display_bytes(transfers.get("transferred_bytes")),
                display_with_unit(
                    display_positive_milliseconds(transfers.get("service_time_ns")),
                    "ms",
                ),
                display_with_unit(
                    display_positive_milliseconds(transfers.get("makespan_ns")),
                    "ms",
                ),
                ratio,
            ),
        ),
        right_aligned=range(6),
    )
    distribution = render_dashboard_rows(
        ("Metric", "Unit", "Samples", "Average", "P50", "P90", "P99"),
        (
            _distribution_row(
                transfers,
                ("completion_latency_ns",),
                "Transfer latency",
                "ms",
                divisor=1_000_000,
            ),
            _distribution_row(
                transfers,
                ("bandwidth_bytes_per_second",),
                "Transfer bandwidth",
                "MiB/s",
                divisor=MIB,
            ),
        ),
        right_aligned=range(2, 7),
    )
    aggregate = render_dashboard_rows(
        ("Aggregate bandwidth", "Service-based", "Effective wall"),
        (
            (
                "MiB/s",
                display_mib_per_second(
                    transfers.get("service_bandwidth_bytes_per_second")
                ),
                display_mib_per_second(
                    transfers.get("effective_wall_bandwidth_bytes_per_second")
                ),
            ),
        ),
        right_aligned=(1, 2),
    )
    return render_dashboard_section(
        "REMOTE G2 TRANSFER",
        "\n\n".join((summary, distribution, aggregate)),
    )


def _render_bottleneck_indicators(metrics: Mapping[str, object]) -> str:
    prefix = ("bottleneck_indicators",)
    indicator_rows = (
        (
            "TTFT / request latency",
            display_rate(nested(metrics, *prefix, "ttft_to_request_latency")),
        ),
        (
            "Transfer span / TTFT",
            display_nonnegative_percent(
                nested(metrics, *prefix, "transfer_span_to_ttft")
            ),
        ),
        (
            "Remote / all G2 hits",
            display_rate(nested(metrics, *prefix, "remote_to_all_g2_hits")),
        ),
        (
            "Cache miss rate",
            display_rate(nested(metrics, *prefix, "cache_miss_rate")),
        ),
    )
    return render_dashboard_section(
        "BOTTLENECK INDICATORS",
        render_dashboard_rows(
            ("Indicator", "Value"), indicator_rows, right_aligned=(1,)
        ),
    )


def _render_cache_capacity(capacity: Mapping[str, object]) -> str:
    headers = (
        "Worker",
        "KV block",
        "G1 blocks",
        "G1 capacity",
        "G2 configured",
        "G2 usable",
    )
    rows = []
    workers = capacity.get("workers")
    if isinstance(workers, list):
        for value in workers:
            worker = mapping(value)
            usable_bytes = display_bytes(worker.get("resolved_g2_usable_bytes"))
            usable_blocks = display_nonnegative_integer(
                worker.get("resolved_g2_usable_blocks")
            )
            usable = (
                f"{usable_bytes} / {usable_blocks} blocks"
                if UNAVAILABLE not in (usable_bytes, usable_blocks)
                else UNAVAILABLE
            )
            rows.append(
                (
                    display_worker_id(worker.get("worker_id")),
                    display_bytes(capacity.get("resolved_bytes_per_block")),
                    display_nonnegative_integer(worker.get("configured_g1_blocks")),
                    display_bytes(worker.get("resolved_g1_bytes")),
                    display_bytes(worker.get("configured_g2_bytes")),
                    usable,
                )
            )
    if not rows:
        rows.append((UNAVAILABLE,) * len(headers))
    return render_dashboard_section(
        "RESOLVED CACHE CAPACITY",
        render_dashboard_rows(
            headers,
            rows,
            right_aligned=(0, 1, 2, 3, 4, 5),
        ),
    )
