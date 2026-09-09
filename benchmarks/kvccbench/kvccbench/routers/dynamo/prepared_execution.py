# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from benchmarks.kvccbench.kvccbench.run.execution import (
    ExecutionResult,
    PreparedRequest,
)
from benchmarks.kvccbench.kvccbench.transfer.observation import (
    collect_transfer_observation,
)


@dataclass(frozen=True)
class DynamoPreparedExecutionContext:
    config: Any
    router: object
    worker_processes: Mapping[int, object]
    router_worker_ids: Mapping[int, int]
    deps: Any


def execute_prepared_dynamo_request(
    context: DynamoPreparedExecutionContext,
    prepared: PreparedRequest,
) -> ExecutionResult:
    coordinator_started = time.monotonic_ns()
    schedule = prepared.scenario.schedule
    target_runtime_id = context.router_worker_ids[schedule.target_worker_id]
    scores = context.deps.overlap_scores(
        context.router,
        list(prepared.prompt_token_ids),
    )
    target_overlap = context.deps.worker_overlap(scores, target_runtime_id)
    g1_hit_blocks, local_g2_hit_blocks = context.deps.target_cache_hit_blocks(
        target_overlap
    )
    plan: dict[str, Any] | None = None
    extra_args: dict[str, Any] | None = None
    if prepared.remote_block_hashes:
        plan = {
            "source_control_endpoint": prepared.source_control_endpoint,
            "block_hashes": list(prepared.remote_block_hashes),
            "target_cached_prefix_blocks": 0,
        }
        extra_args = {
            "kvccbench_request_id": prepared.request_id,
            "kv_transfer_params": {"router_hint": plan},
        }
    remote, chunks, timestamps, generation_start = context.deps.generate(
        context.config,
        context.router,
        list(prepared.prompt_token_ids),
        target_runtime_id,
        extra_args=extra_args,
        seed=prepared.scenario.sampling_seed,
    )
    evidence = None
    completion_latency_ns = None
    transfer_start_wall_time_ns = None
    transfer_completion_wall_time_ns = None
    if plan is not None:
        target = context.worker_processes[schedule.target_worker_id]
        source = context.worker_processes[schedule.source_worker_id]
        plan = context.deps.wait_for_router_plan(
            target,
            benchmark_request_id=prepared.request_id,
            source_endpoint=prepared.source_control_endpoint,
            expected_blocks=len(prepared.remote_block_hashes),
        )
        observation = collect_transfer_observation(
            source_worker=source,
            target_worker=target,
            source_worker_id=context.router_worker_ids[schedule.source_worker_id],
            target_worker_id=target_runtime_id,
            source_endpoint=prepared.source_control_endpoint,
            expected_plan=plan,
            wait_for_operation=context.deps.wait_for_operation,
            parse_probe_records=context.deps.parse_probe_records,
            validate_transfer_evidence=context.deps.validate_transfer_evidence,
            extract_transfer_timing=context.deps.extract_transfer_timing,
            use_evidence_request_id_for_timing=True,
            checksum=context.config.checksum,
            checksum_sample_blocks=context.config.checksum_sample_blocks,
        )
        evidence = observation.evidence
        completion_latency_ns = observation.completion_latency_ns
        transfer_start_wall_time_ns = observation.transfer_start_wall_time_ns
        transfer_completion_wall_time_ns = observation.transfer_completion_wall_time_ns
    return ExecutionResult(
        request_id=prepared.request_id,
        source_worker_id=schedule.source_worker_id,
        target_worker_id=schedule.target_worker_id,
        prompt_token_ids=prepared.prompt_token_ids,
        prompt_text=prepared.prompt_text,
        baseline_output_ids=prepared.baseline_output_ids,
        baseline_output_text=prepared.baseline_output_text,
        remote_output_ids=remote,
        remote_output_text=context.deps.decode_token_ids(context.config.model, remote),
        finish_reason=context.deps.finish_reason(chunks),
        token_timestamps_ns=timestamps,
        generation_start_ns=generation_start,
        coordinator_latency_ns=time.monotonic_ns() - coordinator_started,
        completion_latency_ns=completion_latency_ns,
        transfer_start_wall_time_ns=transfer_start_wall_time_ns,
        transfer_completion_wall_time_ns=transfer_completion_wall_time_ns,
        evidence=evidence,
        cacheable_prompt_blocks=len(prepared.full_block_hashes),
        g1_hit_blocks=g1_hit_blocks,
        local_g2_hit_blocks=local_g2_hit_blocks,
        prepared=prepared,
    )


__all__ = (
    "DynamoPreparedExecutionContext",
    "execute_prepared_dynamo_request",
)
