# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.kvccbench.kvccbench.metrics.records import (
    RequestMetrics,
    TransferMetrics,
)
from benchmarks.kvccbench.kvccbench.metrics.stats import (
    cache_hit_metrics,
    distribution_stats,
    hit_rate,
    metric_distribution,
)
from benchmarks.kvccbench.kvccbench.metrics.transfers import (
    aggregate_transfer_metrics,
)


def empty_metrics() -> dict[str, object]:
    return {
        "ttft_ms": metric_distribution([]),
        "tpot_ms": metric_distribution([]),
        "target_generation": {
            "request_latency_ms": metric_distribution([]),
            "output_rate_tokens_per_second": metric_distribution([]),
        },
        "cache_hits": {
            "cacheable_prompt_blocks": 0,
            "g1": {"hit_blocks": 0, "hit_rate": None},
            "local_g2": {"hit_blocks": 0, "hit_rate": None},
            "remote_g2": {"hit_blocks": 0, "hit_rate": None},
            "aggregated_g2": {"hit_blocks": 0, "hit_rate": None},
            "any_cache": {"hit_blocks": 0, "hit_rate": None},
            "misses": {"hit_blocks": 0, "hit_rate": None},
        },
        "remote_g2_transfer": {
            "completed_blocks": 0,
            "transferred_bytes": 0,
            "bandwidth_bytes_per_second": metric_distribution([]),
        },
        "bottleneck_indicators": {
            "ttft_to_request_latency": None,
            "transfer_span_to_ttft": None,
            "remote_to_all_g2_hits": None,
            "cache_miss_rate": None,
        },
    }


def remote_g2_summary(
    requested_ratio: float,
    *,
    planned_blocks: int,
    completed_blocks: int,
    cacheable_blocks: int,
    remote_hit_blocks: int,
    successful_transfers: int,
    attempted_transfers: int,
) -> dict[str, int | float]:
    return {
        "requested_ratio": requested_ratio,
        "planned_blocks": planned_blocks,
        "completed_blocks": completed_blocks,
        "achieved_ratio": (
            remote_hit_blocks / cacheable_blocks if cacheable_blocks else 0.0
        ),
        "success_rate": (
            successful_transfers / attempted_transfers if attempted_transfers else 0.0
        ),
    }


def summarize(
    requests: Sequence[RequestMetrics],
    transfers: Sequence[TransferMetrics],
    requested_remote_ratio: float,
    expected_request_count: int,
    expected_output_tokens: int,
    online_execution_time_ns: int | None = None,
    preparation_time_ns: int | None = None,
    scenario_time_ns: int | None = None,
) -> dict[str, object]:
    failures = _correctness_failures(requests, transfers)
    completed_requests = [item for item in requests if item.status == "completed"]
    if len(completed_requests) != expected_request_count:
        failures.append(
            f"expected {expected_request_count} completed requests, "
            f"got {len(completed_requests)}"
        )
    completed_output_tokens = sum(item.output_tokens for item in completed_requests)
    if completed_output_tokens != expected_output_tokens:
        failures.append(
            f"expected {expected_output_tokens} completed output tokens, "
            f"got {completed_output_tokens}"
        )
    completed_transfers = [item for item in transfers if item.status == "completed"]
    completed_transfer_request_ids = {item.request_id for item in completed_transfers}
    missing_transfer_request_ids = sorted(
        item.request_id
        for item in completed_requests
        if item.remote_blocks_planned > 0
        if item.request_id not in completed_transfer_request_ids
    )
    if missing_transfer_request_ids:
        failures.append(
            "completed requests missing completed transfers: "
            + ", ".join(missing_transfer_request_ids)
        )
    planned = sum(item.remote_blocks_planned for item in transfers)
    completed = sum(item.remote_blocks_completed for item in transfers)
    cacheable = sum(item.cacheable_prompt_blocks for item in requests)
    remote_hits = sum(item.remote_blocks_completed for item in requests)
    successful = len(completed_transfers)
    return {
        "correctness": {"passed": not failures, "failures": failures},
        "run_outcome": {
            "requests": {
                "expected": expected_request_count,
                "completed": len(completed_requests),
            },
            "transfers": {
                "total": len(transfers),
                "completed": successful,
            },
            "output_tokens": {
                "expected": expected_output_tokens,
                "completed": completed_output_tokens,
            },
        },
        "remote_g2": remote_g2_summary(
            requested_remote_ratio,
            planned_blocks=planned,
            completed_blocks=completed,
            cacheable_blocks=cacheable,
            remote_hit_blocks=remote_hits,
            successful_transfers=successful,
            attempted_transfers=len(transfers),
        ),
        "requests": _aggregate_requests(requests),
        "transfers": aggregate_transfer_metrics(transfers),
        "metrics": _aggregate_metrics(requests, transfers),
        "worker_metrics": _group_metrics(
            requests,
            transfers,
            online_execution_time_ns,
            by_pair=False,
        ),
        "pair_metrics": _group_metrics(
            requests,
            transfers,
            online_execution_time_ns,
            by_pair=True,
        ),
        "timing": _timing_metrics(
            len(completed_requests),
            online_execution_time_ns,
            preparation_time_ns,
            scenario_time_ns,
        ),
    }


def _timing_metrics(
    completed_requests: int,
    online_execution_time_ns: int | None,
    preparation_time_ns: int | None,
    scenario_time_ns: int | None,
) -> dict[str, int | float | None]:
    def rate(duration_ns: int | None) -> float | None:
        if duration_ns is None or duration_ns <= 0:
            return None
        return completed_requests * 1_000_000_000 / duration_ns

    return {
        "online_execution_time_ns": online_execution_time_ns,
        "preparation_time_ns": preparation_time_ns,
        "scenario_time_ns": scenario_time_ns,
        "online_requests_per_second": rate(online_execution_time_ns),
        "scenario_requests_per_second": rate(scenario_time_ns),
    }


def _group_metrics(
    requests: Sequence[RequestMetrics],
    transfers: Sequence[TransferMetrics],
    online_execution_time_ns: int | None,
    *,
    by_pair: bool,
) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[RequestMetrics]] = {}
    for request in requests:
        key = (
            f"{request.source_worker_id}->{request.target_worker_id}"
            if by_pair
            else str(request.target_worker_id)
        )
        grouped.setdefault(key, []).append(request)
    result = {}
    for key, items in sorted(grouped.items()):
        request_ids = {item.request_id for item in items}
        group_transfers = [
            transfer for transfer in transfers if transfer.request_id in request_ids
        ]
        result[key] = _aggregate_group(
            items,
            group_transfers,
            online_execution_time_ns,
        )
    return result


def _aggregate_group(
    requests: Sequence[RequestMetrics],
    transfers: Sequence[TransferMetrics],
    online_execution_time_ns: int | None,
) -> dict[str, object]:
    completed = [request for request in requests if request.status == "completed"]
    bandwidth = [
        value
        for transfer in transfers
        if transfer.status == "completed"
        and (value := transfer.bandwidth_bytes_per_second) is not None
    ]
    return {
        "assigned_requests": len(requests),
        "completed_requests": len(completed),
        "failed_requests": len(requests) - len(completed),
        "ttft_ms": metric_distribution(
            [
                request.worker_ttft_ns
                for request in completed
                if request.worker_ttft_ns is not None
            ],
            scale=1_000_000,
        ),
        "tpot_ms": metric_distribution(
            [request.tpot_ns for request in completed if request.tpot_ns is not None],
            scale=1_000_000,
        ),
        "request_latency_ms": metric_distribution(
            [
                latency
                for request in completed
                if (latency := request.worker_request_latency_ns) is not None
            ],
            scale=1_000_000,
        ),
        "requested_remote_blocks": sum(
            request.remote_blocks_planned for request in requests
        ),
        "completed_remote_blocks": sum(
            request.remote_blocks_completed for request in completed
        ),
        "transferred_bytes": sum(request.transfer_bytes for request in completed),
        "transfer_bandwidth_bytes_per_second": metric_distribution(bandwidth),
        "online_requests_per_second": (
            len(completed) * 1_000_000_000 / online_execution_time_ns
            if online_execution_time_ns is not None and online_execution_time_ns > 0
            else None
        ),
        "cache_hits": _aggregate_metrics(completed, [])["cache_hits"],
    }


def _aggregate_requests(
    requests: Sequence[RequestMetrics],
) -> dict[str, object]:
    return {
        "worker_ttft_ns": distribution_stats(
            [
                item.worker_ttft_ns
                for item in requests
                if item.worker_ttft_ns is not None
            ]
        ),
        "coordinator_latency_ns": distribution_stats(
            [
                item.coordinator_latency_ns
                for item in requests
                if item.coordinator_latency_ns is not None
            ]
        ),
        "inter_token_latency_ns": distribution_stats(
            [value for item in requests for value in item.inter_token_latencies_ns]
        ),
    }


def _aggregate_metrics(
    requests: Sequence[RequestMetrics],
    transfers: Sequence[TransferMetrics],
) -> dict[str, object]:
    cacheable_prompt_blocks = sum(
        request.cacheable_prompt_blocks for request in requests
    )
    g1_hit_blocks = sum(request.g1_hit_blocks for request in requests)
    local_g2_hit_blocks = sum(request.local_g2_hit_blocks for request in requests)
    remote_g2_hit_blocks = sum(request.remote_blocks_completed for request in requests)
    aggregated_g2_hit_blocks = local_g2_hit_blocks + remote_g2_hit_blocks
    any_cache_hit_blocks = g1_hit_blocks + aggregated_g2_hit_blocks
    miss_blocks = cacheable_prompt_blocks - any_cache_hit_blocks
    completed_transfers = [
        transfer for transfer in transfers if transfer.status == "completed"
    ]
    bandwidth_samples: list[float] = []
    for transfer in completed_transfers:
        bandwidth = transfer.bandwidth_bytes_per_second
        if bandwidth is not None:
            bandwidth_samples.append(bandwidth)
    return {
        "ttft_ms": metric_distribution(
            [
                request.worker_ttft_ns
                for request in requests
                if request.worker_ttft_ns is not None
            ],
            scale=1_000_000,
        ),
        "tpot_ms": metric_distribution(
            [request.tpot_ns for request in requests if request.tpot_ns is not None],
            scale=1_000_000,
        ),
        "target_generation": {
            "request_latency_ms": metric_distribution(
                [
                    latency
                    for request in requests
                    if (latency := request.worker_request_latency_ns) is not None
                ],
                scale=1_000_000,
            ),
            "output_rate_tokens_per_second": metric_distribution(
                [
                    rate
                    for request in requests
                    if (rate := request.output_rate_tokens_per_second) is not None
                ]
            ),
        },
        "cache_hits": {
            "cacheable_prompt_blocks": cacheable_prompt_blocks,
            "g1": cache_hit_metrics(g1_hit_blocks, cacheable_prompt_blocks),
            "local_g2": cache_hit_metrics(local_g2_hit_blocks, cacheable_prompt_blocks),
            "remote_g2": cache_hit_metrics(
                remote_g2_hit_blocks, cacheable_prompt_blocks
            ),
            "aggregated_g2": cache_hit_metrics(
                aggregated_g2_hit_blocks, cacheable_prompt_blocks
            ),
            "any_cache": cache_hit_metrics(
                any_cache_hit_blocks, cacheable_prompt_blocks
            ),
            "misses": cache_hit_metrics(miss_blocks, cacheable_prompt_blocks),
        },
        "remote_g2_transfer": {
            "completed_blocks": sum(
                transfer.remote_blocks_completed for transfer in completed_transfers
            ),
            "transferred_bytes": sum(
                transfer.transfer_bytes for transfer in completed_transfers
            ),
            "bandwidth_bytes_per_second": metric_distribution(bandwidth_samples),
        },
        "bottleneck_indicators": {
            "ttft_to_request_latency": _ttft_to_request_latency(requests),
            "transfer_span_to_ttft": _transfer_span_to_ttft(requests, transfers),
            "remote_to_all_g2_hits": (
                remote_g2_hit_blocks / aggregated_g2_hit_blocks
                if aggregated_g2_hit_blocks > 0
                else None
            ),
            "cache_miss_rate": hit_rate(miss_blocks, cacheable_prompt_blocks),
        },
    }


def _ttft_to_request_latency(
    requests: Sequence[RequestMetrics],
) -> float | None:
    if not requests:
        return None
    latencies = [request.worker_request_latency_ns for request in requests]
    if any(latency is None or latency <= 0 for latency in latencies):
        return None
    ttfts = [request.worker_ttft_ns for request in requests]
    if any(ttft is None or ttft < 0 for ttft in ttfts):
        return None
    total_latency = sum(latency for latency in latencies if latency is not None)
    return sum(ttft for ttft in ttfts if ttft is not None) / total_latency


def _transfer_span_to_ttft(
    requests: Sequence[RequestMetrics],
    transfers: Sequence[TransferMetrics],
) -> float | None:
    completed = [item for item in transfers if item.status == "completed"]
    if not completed:
        return None
    requests_by_id = {request.request_id: request for request in requests}
    windows_by_request: dict[str, list[tuple[int, int]]] = {}
    for transfer in completed:
        start = transfer.start_wall_time_ns
        end = transfer.completion_wall_time_ns
        request = requests_by_id.get(transfer.request_id)
        if (
            start is None
            or end is None
            or end < start
            or request is None
            or request.worker_ttft_ns is None
            or request.worker_ttft_ns <= 0
        ):
            return None
        windows_by_request.setdefault(transfer.request_id, []).append((start, end))
    transfer_span = sum(
        max(end for _, end in windows) - min(start for start, _ in windows)
        for windows in windows_by_request.values()
    )
    ttft = sum(
        requests_by_id[request_id].worker_ttft_ns or 0
        for request_id in windows_by_request
    )
    return transfer_span / ttft if ttft > 0 else None


def _correctness_failures(
    requests: Sequence[RequestMetrics],
    transfers: Sequence[TransferMetrics],
) -> list[str]:
    failures: list[str] = []
    if not requests:
        failures.append("no measured requests were recorded")
    if not transfers and any(request.remote_blocks_planned > 0 for request in requests):
        failures.append("no transfers were recorded")

    for request in requests:
        prefix = f"request {request.request_id}:"
        if request.worker_ttft_ns is None:
            failures.append(f"{prefix} missing worker TTFT")
        if request.coordinator_latency_ns is None:
            failures.append(f"{prefix} missing coordinator latency")
        if request.output_tokens != request.expected_output_tokens:
            failures.append(
                f"{prefix} expected {request.expected_output_tokens} output tokens, "
                f"got {request.output_tokens}"
            )
        if request.first_token_matches is not True:
            failures.append(f"{prefix} first output token mismatch")
        if request.status != "completed":
            failures.append(f"{prefix} request status {request.status}")
        if request.cacheable_prompt_blocks < 0:
            failures.append(
                f"{prefix} cacheable prompt blocks {request.cacheable_prompt_blocks}"
            )
        elif request.cacheable_prompt_blocks == 0:
            failures.append(f"{prefix} no cacheable prompt blocks")
        if request.g1_hit_blocks < 0:
            failures.append(f"{prefix} G1 hit blocks {request.g1_hit_blocks}")
        if request.local_g2_hit_blocks < 0:
            failures.append(
                f"{prefix} local G2 hit blocks {request.local_g2_hit_blocks}"
            )
        if request.remote_blocks_completed < 0:
            failures.append(
                f"{prefix} remote G2 hit blocks {request.remote_blocks_completed}"
            )
        total_hits = (
            request.g1_hit_blocks
            + request.local_g2_hit_blocks
            + request.remote_blocks_completed
        )
        if total_hits > request.cacheable_prompt_blocks:
            failures.append(
                f"{prefix} cache hits {total_hits} exceed "
                f"{request.cacheable_prompt_blocks} cacheable prompt blocks"
            )
        if request.remote_blocks_planned < 0:
            failures.append(
                f"{prefix} remote blocks planned {request.remote_blocks_planned}"
            )
        elif request.remote_blocks_completed != request.remote_blocks_planned:
            failures.append(
                f"{prefix} completed {request.remote_blocks_completed} of "
                f"{request.remote_blocks_planned} remote blocks"
            )

    for transfer in transfers:
        prefix = f"transfer {transfer.plan_id}:"
        if transfer.status != "completed":
            failures.append(f"{prefix} transfer status {transfer.status}")
        if transfer.remote_blocks_planned <= 0:
            failures.append(f"{prefix} no remote blocks were planned")
        elif transfer.remote_blocks_completed != transfer.remote_blocks_planned:
            failures.append(
                f"{prefix} completed {transfer.remote_blocks_completed} of "
                f"{transfer.remote_blocks_planned} remote blocks"
            )
        if transfer.checksum_matches is False:
            failures.append(f"{prefix} checksum mismatch")
    return failures
