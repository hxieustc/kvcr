# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from benchmarks.kvcrbench.kvcrbench.run.execution import ExecutionResult
from benchmarks.kvcrbench.kvcrbench.run.scenario import ScenarioRequest
from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest


def validate_execution(
    request: NormalizedRequest,
    execution: ExecutionResult,
    *,
    strict_scenario: bool = False,
) -> None:
    context = (
        f"request={request.request_id} source={execution.source_worker_id} "
        f"target={execution.target_worker_id}"
    )
    if execution.request_id != request.request_id:
        raise RuntimeError(f"{context}: execution returned wrong request ID")
    if execution.prompt_token_ids != request.prompt_token_ids:
        raise RuntimeError(f"{context}: execution returned wrong prompt tokens")
    if len(execution.remote_output_ids) != request.max_tokens:
        raise RuntimeError(
            f"{context}: expected {request.max_tokens} output tokens, "
            f"got {len(execution.remote_output_ids)}"
        )
    if execution.finish_reason != "length":
        raise RuntimeError(
            f"{context}: expected length finish, got {execution.finish_reason}"
        )
    if len(execution.token_timestamps_ns) != len(execution.remote_output_ids):
        raise RuntimeError(f"{context}: token timestamps are incomplete")
    if any(
        end < start
        for start, end in zip(
            execution.token_timestamps_ns,
            execution.token_timestamps_ns[1:],
        )
    ):
        raise RuntimeError(f"{context}: token timestamps are not monotonic")
    if strict_scenario and isinstance(request, ScenarioRequest):
        _validate_scenario_execution(request, execution, context)


def _validate_scenario_execution(
    request: ScenarioRequest,
    execution: ExecutionResult,
    context: str,
) -> None:
    expected_cacheable = len(request.logical_hash_ids) - 1
    schedule = (
        execution.prepared.scenario.schedule
        if execution.prepared is not None
        else request.schedule
    )
    expected_remote = schedule.remote_block_count
    if execution.cacheable_prompt_blocks != expected_cacheable:
        raise RuntimeError(
            f"{context}: expected {expected_cacheable} cacheable blocks, "
            f"got {execution.cacheable_prompt_blocks}"
        )
    _validate_assignment_profile(schedule, execution, context)
    evidence = execution.evidence
    if expected_remote == 0:
        if evidence is not None:
            raise RuntimeError(
                f"{context}: zero-ratio request produced transfer evidence"
            )
    elif evidence is None:
        raise RuntimeError(f"{context}: missing transfer evidence")
    elif (
        evidence.planned_blocks != expected_remote
        or evidence.completed_blocks != expected_remote
    ):
        raise RuntimeError(
            f"{context}: expected {expected_remote} remote blocks, "
            f"planned {evidence.planned_blocks} and completed "
            f"{evidence.completed_blocks}"
        )


def _validate_assignment_profile(
    schedule: object,
    execution: ExecutionResult,
    context: str,
) -> None:
    local_tier = getattr(schedule, "local_tier", "none")
    local_block_count = getattr(schedule, "local_block_count", 0)
    if local_tier == "g1":
        if (
            execution.g1_hit_blocks != local_block_count
            or execution.local_g2_hit_blocks != 0
        ):
            raise RuntimeError(
                f"{context}: assignment G1 blocks mismatch: "
                f"expected G1={local_block_count}, got "
                f"G1={execution.g1_hit_blocks}, "
                f"local G2={execution.local_g2_hit_blocks}"
            )
        return
    if local_tier == "local_g2":
        if (
            execution.g1_hit_blocks != 0
            or execution.local_g2_hit_blocks != local_block_count
        ):
            raise RuntimeError(
                f"{context}: assignment local-G2 blocks mismatch: "
                f"expected local G2={local_block_count}, got "
                f"G1={execution.g1_hit_blocks}, "
                f"local G2={execution.local_g2_hit_blocks}"
            )
        return
    if execution.g1_hit_blocks != 0 or execution.local_g2_hit_blocks != 0:
        raise RuntimeError(
            f"{context}: unexpected target cache hits: "
            f"G1={execution.g1_hit_blocks}, "
            f"local G2={execution.local_g2_hit_blocks}"
        )
