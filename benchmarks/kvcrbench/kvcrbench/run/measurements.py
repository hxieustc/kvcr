# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import hashlib
import json

from benchmarks.kvcrbench.kvcrbench.metrics import RequestMetrics, TransferMetrics
from benchmarks.kvcrbench.kvcrbench.run.execution import (
    ExecutionResult,
    PreparedRequest,
)
from benchmarks.kvcrbench.kvcrbench.run.raw_io import first_token_matches
from benchmarks.kvcrbench.kvcrbench.run.scenario import ScenarioRequest
from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest


def metrics_for_execution(
    request: NormalizedRequest,
    execution: ExecutionResult,
) -> tuple[RequestMetrics, TransferMetrics | None]:
    timestamps = execution.token_timestamps_ns
    itl = tuple(end - start for start, end in zip(timestamps, timestamps[1:]))
    ttft = timestamps[0] - execution.generation_start_ns if timestamps else None
    evidence = execution.evidence
    planned_blocks = 0 if evidence is None else evidence.planned_blocks
    completed_blocks = 0 if evidence is None else evidence.completed_blocks
    transfer_bytes = 0 if evidence is None else evidence.transferred_bytes
    achieved_ratio = (
        completed_blocks / execution.cacheable_prompt_blocks
        if execution.cacheable_prompt_blocks
        else 0.0
    )
    request_metric = RequestMetrics(
        request_id=request.request_id,
        source_worker_id=execution.source_worker_id,
        target_worker_id=execution.target_worker_id,
        worker_ttft_ns=ttft,
        coordinator_latency_ns=execution.coordinator_latency_ns,
        inter_token_latencies_ns=itl,
        prompt_tokens=len(execution.prompt_token_ids),
        output_tokens=len(execution.remote_output_ids),
        expected_output_tokens=request.max_tokens,
        completion_reason=execution.finish_reason,
        outputs_match=(execution.remote_output_ids == execution.baseline_output_ids),
        first_token_matches=first_token_matches(execution),
        remote_blocks_planned=planned_blocks,
        remote_blocks_completed=completed_blocks,
        transfer_bytes=transfer_bytes,
        status="completed",
        cacheable_prompt_blocks=execution.cacheable_prompt_blocks,
        g1_hit_blocks=execution.g1_hit_blocks,
        local_g2_hit_blocks=execution.local_g2_hit_blocks,
        requested_remote_ratio=request.remote_g2_ratio,
        achieved_remote_ratio=achieved_ratio,
        phase=(
            request.schedule.phase
            if isinstance(request, ScenarioRequest)
            else "measured"
        ),
    )
    if evidence is None:
        return request_metric, None
    plan_id = hashlib.sha256(
        json.dumps(
            evidence.plan,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    transfer_metric = TransferMetrics(
        plan_id=plan_id,
        request_id=request.request_id,
        source_worker_id=execution.source_worker_id,
        target_worker_id=execution.target_worker_id,
        remote_blocks_planned=evidence.planned_blocks,
        remote_blocks_completed=evidence.completed_blocks,
        transfer_bytes=evidence.transferred_bytes,
        start_wall_time_ns=execution.transfer_start_wall_time_ns,
        completion_wall_time_ns=(execution.transfer_completion_wall_time_ns),
        completion_latency_ns=execution.completion_latency_ns,
        checksum_matches=evidence.checksums_match,
        status="completed",
    )
    return request_metric, transfer_metric


def failed_request_metrics(
    prepared: PreparedRequest,
    transfer: TransferMetrics | None,
) -> RequestMetrics:
    schedule = prepared.scenario.schedule
    completed_blocks = 0 if transfer is None else transfer.remote_blocks_completed
    transfer_bytes = 0 if transfer is None else transfer.transfer_bytes
    cacheable_blocks = len(prepared.full_block_hashes)
    return RequestMetrics(
        request_id=prepared.request_id,
        source_worker_id=schedule.source_worker_id,
        target_worker_id=schedule.target_worker_id,
        worker_ttft_ns=None,
        coordinator_latency_ns=None,
        inter_token_latencies_ns=(),
        prompt_tokens=len(prepared.prompt_token_ids),
        output_tokens=0,
        expected_output_tokens=prepared.scenario.max_tokens,
        completion_reason=None,
        outputs_match=False,
        remote_blocks_planned=schedule.remote_block_count,
        remote_blocks_completed=completed_blocks,
        transfer_bytes=transfer_bytes,
        status="failed",
        cacheable_prompt_blocks=cacheable_blocks,
        g1_hit_blocks=0,
        local_g2_hit_blocks=0,
        requested_remote_ratio=prepared.scenario.remote_g2_ratio,
        achieved_remote_ratio=(
            completed_blocks / cacheable_blocks if cacheable_blocks else 0.0
        ),
        phase="measured",
    )
