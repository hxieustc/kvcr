# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from benchmarks.kvccbench.kvccbench.run.assignment import assignment_profile_record
from benchmarks.kvccbench.kvccbench.run.execution import (
    ExecutionResult,
    PreparedRequest,
)
from benchmarks.kvccbench.kvccbench.run.raw_io import first_token_matches
from benchmarks.kvccbench.kvccbench.run.workload import NormalizedRequest


def execution_trace_record(
    request: NormalizedRequest,
    execution: ExecutionResult,
) -> dict[str, object]:
    evidence = execution.evidence
    assert evidence is not None
    return {
        "schema_version": 1,
        "request_id": request.request_id,
        "source_worker_id": execution.source_worker_id,
        "target_worker_id": execution.target_worker_id,
        "router_hint": evidence.plan,
        "remote_blocks_completed": evidence.completed_blocks,
        "cache_hits": {
            "cacheable_prompt_blocks": execution.cacheable_prompt_blocks,
            "g1_hit_blocks": execution.g1_hit_blocks,
            "local_g2_hit_blocks": execution.local_g2_hit_blocks,
            "remote_g2_hit_blocks": evidence.completed_blocks,
        },
        "outputs_match": (execution.remote_output_ids == execution.baseline_output_ids),
        "first_token_matches": first_token_matches(execution),
    }


def persistent_trace_record(
    prepared: PreparedRequest,
    execution: ExecutionResult,
    phase: str,
) -> dict[str, object]:
    evidence = execution.evidence
    record = {
        "schema_version": 1,
        "phase": phase,
        "request_id": prepared.request_id,
        "source_worker_id": execution.source_worker_id,
        "target_worker_id": execution.target_worker_id,
        "requested_remote_ratio": prepared.scenario.remote_g2_ratio,
        "achieved_remote_ratio": (
            0.0
            if evidence is None
            else evidence.completed_blocks / execution.cacheable_prompt_blocks
        ),
        "cacheable_prompt_blocks": execution.cacheable_prompt_blocks,
        "g1_hit_blocks": execution.g1_hit_blocks,
        "local_g2_hit_blocks": execution.local_g2_hit_blocks,
        "remote_g2_hit_blocks": (0 if evidence is None else evidence.completed_blocks),
        "router_hint": None if evidence is None else evidence.plan,
        "remote_blocks_completed": (
            0 if evidence is None else evidence.completed_blocks
        ),
        "outputs_match": (execution.remote_output_ids == execution.baseline_output_ids),
        "first_token_matches": first_token_matches(execution),
    }
    assignment_profile = assignment_profile_record(prepared)
    if assignment_profile["enabled"]:
        record["assignment_profile"] = assignment_profile
    return record
