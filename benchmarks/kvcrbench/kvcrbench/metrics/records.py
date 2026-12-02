# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean
from typing import Any

from benchmarks.kvcrbench.kvcrbench.metrics.stats import (
    distribution_stats,
    hit_rate,
)


@dataclass(frozen=True)
class RequestMetrics:
    request_id: str
    source_worker_id: int
    target_worker_id: int
    worker_ttft_ns: int | None
    coordinator_latency_ns: int | None
    inter_token_latencies_ns: tuple[int, ...]
    prompt_tokens: int
    output_tokens: int
    expected_output_tokens: int
    completion_reason: str | None
    outputs_match: bool
    remote_blocks_planned: int
    remote_blocks_completed: int
    transfer_bytes: int
    status: str
    cacheable_prompt_blocks: int
    g1_hit_blocks: int
    local_g2_hit_blocks: int
    requested_remote_ratio: float = 1.0
    achieved_remote_ratio: float = 1.0
    phase: str = "measured"
    first_token_matches: bool = True

    @property
    def tpot_ns(self) -> float | None:
        if self.output_tokens < 2 or not self.inter_token_latencies_ns:
            return None
        return fmean(self.inter_token_latencies_ns)

    @property
    def worker_request_latency_ns(self) -> int | None:
        if self.worker_ttft_ns is None:
            return None
        return self.worker_ttft_ns + sum(self.inter_token_latencies_ns)

    @property
    def output_rate_tokens_per_second(self) -> float | None:
        latency_ns = self.worker_request_latency_ns
        if latency_ns is None or latency_ns <= 0:
            return None
        return self.output_tokens * 1_000_000_000 / latency_ns

    def to_csv_row(self) -> dict[str, Any]:
        itl = distribution_stats(self.inter_token_latencies_ns)
        denominator = self.cacheable_prompt_blocks
        aggregated_g2_hit_blocks = (
            self.local_g2_hit_blocks + self.remote_blocks_completed
        )
        return {
            "request_id": self.request_id,
            "phase": self.phase,
            "source_worker_id": self.source_worker_id,
            "target_worker_id": self.target_worker_id,
            "requested_remote_ratio": self.requested_remote_ratio,
            "achieved_remote_ratio": self.achieved_remote_ratio,
            "worker_ttft_ns": self.worker_ttft_ns,
            "worker_request_latency_ns": self.worker_request_latency_ns,
            "output_rate_tokens_per_second": self.output_rate_tokens_per_second,
            "coordinator_latency_ns": self.coordinator_latency_ns,
            "tpot_ns": self.tpot_ns,
            "itl_mean_ns": itl["mean"],
            "itl_p50_ns": itl["p50"],
            "itl_p90_ns": itl["p90"],
            "itl_p99_ns": itl["p99"],
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "expected_output_tokens": self.expected_output_tokens,
            "completion_reason": self.completion_reason,
            "outputs_match": self.outputs_match,
            "first_token_matches": self.first_token_matches,
            "cacheable_prompt_blocks": denominator,
            "g1_hit_blocks": self.g1_hit_blocks,
            "g1_hit_rate": hit_rate(self.g1_hit_blocks, denominator),
            "local_g2_hit_blocks": self.local_g2_hit_blocks,
            "local_g2_hit_rate": hit_rate(self.local_g2_hit_blocks, denominator),
            "remote_g2_hit_blocks": self.remote_blocks_completed,
            "remote_g2_hit_rate": hit_rate(self.remote_blocks_completed, denominator),
            "aggregated_g2_hit_blocks": aggregated_g2_hit_blocks,
            "aggregated_g2_hit_rate": hit_rate(aggregated_g2_hit_blocks, denominator),
            "remote_blocks_planned": self.remote_blocks_planned,
            "remote_blocks_completed": self.remote_blocks_completed,
            "transfer_bytes": self.transfer_bytes,
            "status": self.status,
        }


@dataclass(frozen=True)
class TransferMetrics:
    plan_id: str
    request_id: str
    source_worker_id: int
    target_worker_id: int
    remote_blocks_planned: int
    remote_blocks_completed: int
    transfer_bytes: int
    start_wall_time_ns: int | None
    completion_wall_time_ns: int | None
    completion_latency_ns: int | None
    checksum_matches: bool | None
    status: str

    @property
    def bandwidth_bytes_per_second(self) -> float | None:
        latency_ns = self.completion_latency_ns
        if latency_ns is None or latency_ns <= 0:
            return None
        return self.transfer_bytes * 1_000_000_000 / latency_ns

    def to_csv_row(self) -> dict[str, Any]:
        row = self.to_dict()
        checksum: bool | str | None = self.checksum_matches
        if checksum is None:
            checksum = "not_checked"
        row["checksum_matches"] = checksum
        return row

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "request_id": self.request_id,
            "source_worker_id": self.source_worker_id,
            "target_worker_id": self.target_worker_id,
            "status": self.status,
            "remote_blocks_planned": self.remote_blocks_planned,
            "remote_blocks_completed": self.remote_blocks_completed,
            "transfer_bytes": self.transfer_bytes,
            "start_wall_time_ns": self.start_wall_time_ns,
            "completion_wall_time_ns": self.completion_wall_time_ns,
            "completion_latency_ns": self.completion_latency_ns,
            "bandwidth_bytes_per_second": self.bandwidth_bytes_per_second,
            "checksum_matches": self.checksum_matches,
        }
