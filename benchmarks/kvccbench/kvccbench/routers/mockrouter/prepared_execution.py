# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from benchmarks.kvccbench.kvccbench.routers.mockrouter.config import (
    MockRouterHarnessConfig,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.dependencies import (
    MockRouterDependencies,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.events import (
    KVEventSubscriber,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.worker import (
    MockRouterWorker,
)
from benchmarks.kvccbench.kvccbench.run.execution import (
    ExecutionResult,
    PreparedRequest,
)
from benchmarks.kvccbench.kvccbench.transfer.observation import (
    collect_transfer_observation,
)


@dataclass(frozen=True)
class MockRouterPreparedExecutionContext:
    config: MockRouterHarnessConfig
    workers: Mapping[int, MockRouterWorker]
    events: Mapping[int, KVEventSubscriber]
    event_locks: Mapping[int, Any]
    deps: MockRouterDependencies


def execute_prepared_request(
    context: MockRouterPreparedExecutionContext,
    prepared: PreparedRequest,
) -> ExecutionResult:
    coordinator_started = time.monotonic_ns()
    schedule = prepared.scenario.schedule
    target = context.workers[schedule.target_worker_id]
    target_events = context.events[schedule.target_worker_id]
    with context.event_locks[schedule.target_worker_id]:
        context.deps.drain_kv_events(target_events)
        g1_hit_blocks, local_g2_hit_blocks = target_events.state.prefix_hit_blocks(
            prepared.full_block_hashes
        )
    transfer_parameters: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    if prepared.remote_block_hashes:
        hint = context.deps.make_router_hint(
            prepared.request_id,
            prepared.source_control_endpoint,
            prepared.remote_block_hashes,
        )
        plan = hint["actions"][0]["payload"]
        transfer_parameters = {"kv_hint": hint}
    remote = context.deps.generate(
        target,
        context.config,
        context.deps.validate_generation_response,
        request_id=prepared.request_id,
        input_text=prepared.prompt_text,
        token_ids=list(prepared.prompt_token_ids),
        seed=prepared.scenario.sampling_seed,
        kv_transfer_params=transfer_parameters,
    )
    evidence = None
    completion_latency_ns = None
    transfer_start_wall_time_ns = None
    transfer_completion_wall_time_ns = None
    if plan is not None:
        source = context.workers[schedule.source_worker_id]
        observation = collect_transfer_observation(
            source_worker=source,
            target_worker=target,
            source_worker_id=schedule.source_worker_id,
            target_worker_id=schedule.target_worker_id,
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
        remote_output_ids=tuple(remote["output"]["token_ids"]),
        remote_output_text=remote["output"]["text"],
        finish_reason=remote["finish_reason"],
        token_timestamps_ns=tuple(remote["token_timestamps_ns"]),
        generation_start_ns=remote["generation_start_ns"],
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
    "MockRouterPreparedExecutionContext",
    "execute_prepared_request",
)
