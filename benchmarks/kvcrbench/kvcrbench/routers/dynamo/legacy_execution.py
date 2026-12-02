# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from collections.abc import MutableSequence
from dataclasses import dataclass
from typing import Any

from benchmarks.kvcrbench.kvcrbench.routers.dynamo.legacy import (
    DynamoLegacySetupContext,
    prepare_legacy_dynamo_transfer,
)
from benchmarks.kvcrbench.kvcrbench.run.execution import ExecutionResult
from benchmarks.kvcrbench.kvcrbench.run.progress import ProgressReporter
from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest
from benchmarks.kvcrbench.kvcrbench.transfer.failure_evidence import (
    raise_transfer_execution_failure,
)
from benchmarks.kvcrbench.kvcrbench.transfer.observation import (
    collect_transfer_observation,
)


@dataclass(frozen=True)
class DynamoLegacyExecutionContext:
    config: Any
    environment: Any
    deps: Any
    resources: MutableSequence[object]
    progress: ProgressReporter
    verbosity: int


def execute_legacy_dynamo_request(
    context: DynamoLegacyExecutionContext,
    request: NormalizedRequest,
) -> ExecutionResult:
    coordinator_started = time.monotonic_ns()
    setup = prepare_legacy_dynamo_transfer(
        DynamoLegacySetupContext(
            config=context.config,
            environment=context.environment,
            deps=context.deps,
            resources=context.resources,
            progress=context.progress,
            verbosity=context.verbosity,
            request_id=request.request_id,
        )
    )
    source_endpoint = f"tcp://127.0.0.1:{context.config.control_ports[0]}"

    context.progress.milestone(
        "execution",
        "starting remote-G2 request",
        request_id=request.request_id,
    )
    try:
        remote, chunks, token_timestamps, generation_start = context.deps.generate(
            context.config,
            setup.router,
            setup.prompt,
            setup.target_worker_id,
        )
        observation = collect_transfer_observation(
            source_worker=setup.source_worker,
            target_worker=setup.target_worker,
            source_worker_id=setup.source_worker_id,
            target_worker_id=setup.target_worker_id,
            source_endpoint=source_endpoint,
            expected_plan=None,
            wait_for_operation=context.deps.wait_for_operation,
            parse_probe_records=context.deps.parse_probe_records,
            validate_transfer_evidence=context.deps.validate_transfer_evidence,
            extract_transfer_timing=context.deps.extract_transfer_timing,
            use_evidence_request_id_for_timing=False,
            checksum=context.config.checksum,
            checksum_sample_blocks=context.config.checksum_sample_blocks,
        )
    except Exception as error:
        raise_transfer_execution_failure(
            error,
            request_id=request.request_id,
            source_worker_id=setup.source_worker_id,
            target_worker_id=setup.target_worker_id,
            source_worker=setup.source_worker,
            target_worker=setup.target_worker,
            plan=None,
            parse_probe_records=context.deps.parse_probe_records,
            failed_transfer_metric=context.deps.failed_transfer_metric,
            plan_from_target_records=context.deps.plan_from_records,
        )
    context.progress.milestone(
        "execution",
        "request completed",
        request_id=request.request_id,
    )
    finish = context.deps.finish_reason(chunks)
    return ExecutionResult(
        request_id=request.request_id,
        source_worker_id=setup.source_worker_id,
        target_worker_id=setup.target_worker_id,
        prompt_token_ids=tuple(setup.prompt),
        prompt_text=context.deps.decode_token_ids(context.config.model, setup.prompt),
        baseline_output_ids=setup.baseline_output_ids,
        baseline_output_text=context.deps.decode_token_ids(
            context.config.model,
            setup.baseline_output_ids,
        ),
        remote_output_ids=remote,
        remote_output_text=context.deps.decode_token_ids(context.config.model, remote),
        finish_reason=finish,
        token_timestamps_ns=token_timestamps,
        generation_start_ns=generation_start,
        coordinator_latency_ns=time.monotonic_ns() - coordinator_started,
        completion_latency_ns=observation.completion_latency_ns,
        transfer_start_wall_time_ns=observation.transfer_start_wall_time_ns,
        transfer_completion_wall_time_ns=(observation.transfer_completion_wall_time_ns),
        evidence=observation.evidence,
        cacheable_prompt_blocks=len(setup.prompt) // context.config.block_size,
        g1_hit_blocks=setup.g1_hit_blocks,
        local_g2_hit_blocks=setup.local_g2_hit_blocks,
    )


__all__ = (
    "DynamoLegacyExecutionContext",
    "execute_legacy_dynamo_request",
)
