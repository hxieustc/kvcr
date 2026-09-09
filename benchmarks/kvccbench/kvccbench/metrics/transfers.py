# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.kvccbench.kvccbench.metrics.records import TransferMetrics
from benchmarks.kvccbench.kvccbench.metrics.stats import metric_distribution


def empty_transfer_metrics() -> dict[str, object]:
    return {
        "transfer_count": {"total": 0, "completed": 0, "failed": 0},
        "blocks": {"planned": 0, "completed": 0},
        "transferred_bytes": 0,
        "service_time_ns": None,
        "makespan_ns": None,
        "service_to_span_ratio": None,
        "service_bandwidth_bytes_per_second": None,
        "effective_wall_bandwidth_bytes_per_second": None,
        "completion_latency_ns": metric_distribution([]),
        "bandwidth_bytes_per_second": metric_distribution([]),
    }


def aggregate_transfer_metrics(
    transfers: Sequence[TransferMetrics],
) -> dict[str, object]:
    if not transfers:
        return empty_transfer_metrics()
    completed = [item for item in transfers if item.status == "completed"]
    completed_bytes = sum(item.transfer_bytes for item in completed)
    durations = [
        item.completion_latency_ns
        for item in completed
        if item.completion_latency_ns is not None and item.completion_latency_ns > 0
    ]
    service_time_ns = (
        sum(durations) if completed and len(durations) == len(completed) else None
    )
    valid_windows = [
        (item.start_wall_time_ns, item.completion_wall_time_ns)
        for item in completed
        if item.start_wall_time_ns is not None
        and item.completion_wall_time_ns is not None
        and item.completion_wall_time_ns >= item.start_wall_time_ns
    ]
    makespan_ns: int | None = None
    if completed and len(valid_windows) == len(completed):
        makespan_ns = max(end for _, end in valid_windows) - min(
            start for start, _ in valid_windows
        )
        if makespan_ns <= 0:
            makespan_ns = None
    bandwidth_samples = [
        bandwidth
        for item in completed
        if (bandwidth := item.bandwidth_bytes_per_second) is not None
    ]
    return {
        "transfer_count": {
            "total": len(transfers),
            "completed": len(completed),
            "failed": len(transfers) - len(completed),
        },
        "blocks": {
            "planned": sum(item.remote_blocks_planned for item in transfers),
            "completed": sum(item.remote_blocks_completed for item in completed),
        },
        "transferred_bytes": completed_bytes,
        "service_time_ns": service_time_ns,
        "makespan_ns": makespan_ns,
        "service_to_span_ratio": (
            service_time_ns / makespan_ns
            if service_time_ns is not None and makespan_ns is not None
            else None
        ),
        "service_bandwidth_bytes_per_second": (
            completed_bytes * 1_000_000_000 / service_time_ns
            if service_time_ns is not None
            else None
        ),
        "effective_wall_bandwidth_bytes_per_second": (
            completed_bytes * 1_000_000_000 / makespan_ns
            if makespan_ns is not None
            else None
        ),
        "completion_latency_ns": metric_distribution(durations),
        "bandwidth_bytes_per_second": metric_distribution(bandwidth_samples),
    }
