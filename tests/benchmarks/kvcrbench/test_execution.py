# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from benchmarks.kvcrbench.kvcrbench.routers.common.evidence import TransferEvidence
from benchmarks.kvcrbench.kvcrbench.run.execution import (
    ExecutionResult,
    ExecutionRouter,
    PreparedRequest,
)
from benchmarks.kvcrbench.kvcrbench.run.scenario import (
    ScenarioRequest,
    ScheduledRequest,
)
from benchmarks.kvcrbench.kvcrbench.run.validation import validate_execution
from benchmarks.kvcrbench.kvcrbench.run.workload import (
    generate_synthetic_requests,
)


def _scenario_request(
    *,
    local_tier: str = "none",
    local_block_count: int = 0,
    remote_block_count: int = 8,
    remote_block_start: int = 0,
    assignment_group_id: str | None = None,
) -> ScenarioRequest:
    request = generate_synthetic_requests(
        num_requests=1,
        isl=272,
        osl=8,
        block_size=16,
        token_ids=range(1000, 2000),
        seed=0,
        shared_prefix_ratio=0.0,
        replay_policy="concurrency",
        concurrency=1,
        target_worker_policy="all_ordered_pairs",
        remote_g2_ratio=0.5,
    )[0]
    return ScenarioRequest.from_request(
        request,
        ScheduledRequest(
            request_index=0,
            phase="measured",
            source_worker_id=1,
            target_worker_id=2,
            remote_block_count=remote_block_count,
            local_tier=local_tier,
            local_block_count=local_block_count,
            remote_block_start=remote_block_start,
            assignment_group_id=assignment_group_id,
        ),
    )


def _prepared_request(
    scenario: ScenarioRequest,
    *,
    cacheable_prompt_blocks: int = 16,
    remote_blocks: int | None = None,
) -> PreparedRequest:
    full_hashes = tuple(range(cacheable_prompt_blocks))
    remote_blocks = (
        scenario.schedule.remote_block_count if remote_blocks is None else remote_blocks
    )
    start = scenario.schedule.remote_block_start
    return PreparedRequest(
        scenario=scenario,
        prompt_token_ids=scenario.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=tuple(range(scenario.max_tokens)),
        baseline_output_text="baseline",
        full_block_hashes=full_hashes,
        remote_block_hashes=full_hashes[start : start + remote_blocks],
        source_control_endpoint="tcp://127.0.0.1:23281",
        preparation_latency_ns=123,
    )


def _execution_result(
    *,
    request: ScenarioRequest,
    cacheable_prompt_blocks: int = 16,
    g1_hit_blocks: int = 0,
    local_g2_hit_blocks: int = 0,
    remote_blocks_completed: int = 8,
) -> ExecutionResult:
    prepared = _prepared_request(
        request,
        cacheable_prompt_blocks=cacheable_prompt_blocks,
        remote_blocks=remote_blocks_completed,
    )
    evidence = (
        None
        if remote_blocks_completed == 0
        else TransferEvidence(
            request_id=request.request_id,
            planned_blocks=request.schedule.remote_block_count,
            completed_blocks=remote_blocks_completed,
            transferred_bytes=remote_blocks_completed * 1024,
            checksums_match=True,
            plan={"block_hashes": list(prepared.remote_block_hashes)},
        )
    )
    return ExecutionResult(
        request_id=prepared.request_id,
        source_worker_id=prepared.source_worker_id,
        target_worker_id=prepared.target_worker_id,
        prompt_token_ids=prepared.prompt_token_ids,
        prompt_text=prepared.prompt_text,
        baseline_output_ids=prepared.baseline_output_ids,
        baseline_output_text=prepared.baseline_output_text,
        remote_output_ids=prepared.baseline_output_ids,
        remote_output_text="measured",
        finish_reason="length",
        token_timestamps_ns=tuple(range(request.max_tokens)),
        generation_start_ns=0,
        coordinator_latency_ns=10,
        completion_latency_ns=None,
        transfer_start_wall_time_ns=None,
        transfer_completion_wall_time_ns=None,
        evidence=evidence,
        cacheable_prompt_blocks=cacheable_prompt_blocks,
        g1_hit_blocks=g1_hit_blocks,
        local_g2_hit_blocks=local_g2_hit_blocks,
        prepared=prepared,
    )


def test_prepared_request_preserves_scenario_and_remote_prefix() -> None:
    scenario = _scenario_request()
    full_hashes = tuple(range(16))

    prepared = PreparedRequest(
        scenario=scenario,
        prompt_token_ids=scenario.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=tuple(range(8)),
        baseline_output_text="baseline",
        full_block_hashes=full_hashes,
        remote_block_hashes=full_hashes[:8],
        source_control_endpoint="tcp://127.0.0.1:23281",
        preparation_latency_ns=123,
    )

    assert prepared.scenario.schedule.phase == "measured"
    assert prepared.request_id == "request-000000"
    assert prepared.source_worker_id == 1
    assert prepared.target_worker_id == 2
    assert prepared.full_block_hashes == full_hashes
    assert prepared.remote_block_hashes == full_hashes[:8]
    assert prepared.baseline_output_ids == tuple(range(8))
    assert prepared.preparation_latency_ns == 123


def test_execution_result_supports_prepared_and_zero_ratio_evidence() -> None:
    scenario = _scenario_request()
    prepared = PreparedRequest(
        scenario=scenario,
        prompt_token_ids=scenario.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=tuple(range(8)),
        baseline_output_text="baseline",
        full_block_hashes=tuple(range(16)),
        remote_block_hashes=(),
        source_control_endpoint="tcp://127.0.0.1:23281",
        preparation_latency_ns=123,
    )

    result = ExecutionResult(
        request_id=prepared.request_id,
        source_worker_id=prepared.source_worker_id,
        target_worker_id=prepared.target_worker_id,
        prompt_token_ids=prepared.prompt_token_ids,
        prompt_text=prepared.prompt_text,
        baseline_output_ids=prepared.baseline_output_ids,
        baseline_output_text=prepared.baseline_output_text,
        remote_output_ids=prepared.baseline_output_ids,
        remote_output_text="measured",
        finish_reason="length",
        token_timestamps_ns=tuple(range(8)),
        generation_start_ns=0,
        coordinator_latency_ns=10,
        completion_latency_ns=None,
        transfer_start_wall_time_ns=None,
        transfer_completion_wall_time_ns=None,
        evidence=None,
        cacheable_prompt_blocks=16,
        g1_hit_blocks=0,
        local_g2_hit_blocks=0,
        prepared=prepared,
    )

    assert result.prepared is prepared
    assert result.evidence is None


def test_assignment_validation_rejects_wrong_local_g1_count() -> None:
    request = _scenario_request(
        local_tier="g1",
        local_block_count=4,
        remote_block_count=2,
        remote_block_start=4,
        assignment_group_id="g",
    )
    execution = _execution_result(
        request=request,
        g1_hit_blocks=3,
        local_g2_hit_blocks=0,
        remote_blocks_completed=2,
    )

    with pytest.raises(RuntimeError, match="assignment G1 blocks"):
        validate_execution(request, execution, strict_scenario=True)


def test_execution_router_protocol_exposes_persistent_lifecycle() -> None:
    assert {
        "start",
        "prepare",
        "execute",
        "is_healthy",
        "close",
    } <= set(ExecutionRouter.__dict__)


def test_execution_result_accepts_transfer_evidence() -> None:
    evidence = TransferEvidence(
        request_id="request-000000",
        planned_blocks=8,
        completed_blocks=8,
        transferred_bytes=1024,
        checksums_match=True,
        plan={"block_hashes": list(range(8))},
    )

    assert evidence.completed_blocks == 8
