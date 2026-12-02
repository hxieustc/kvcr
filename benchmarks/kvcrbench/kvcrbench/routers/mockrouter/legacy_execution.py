# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from collections.abc import MutableSequence
from dataclasses import dataclass
from typing import Any

from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.config import (
    MockRouterHarnessConfig,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.dependencies import (
    MockRouterDependencies,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.errors import (
    MockRouterHarnessFailure,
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
class MockRouterLegacyExecutionContext:
    config: MockRouterHarnessConfig
    deps: MockRouterDependencies
    resources: MutableSequence[Any]
    progress: ProgressReporter
    verbosity: int


def execute_legacy_request(
    context: MockRouterLegacyExecutionContext,
    request: NormalizedRequest,
) -> ExecutionResult:
    coordinator_started = time.monotonic_ns()
    context.progress.milestone("setup", "preparing mockrouter router")
    source_events = context.deps.kv_event_subscriber_cls(
        f"tcp://127.0.0.1:{context.config.kv_event_ports[0]}"
    )
    context.resources.append(source_events)
    context.progress.milestone("source-startup", "starting worker 0", worker_id=0)
    source = context.deps.start_worker(
        context.config,
        0,
        "A",
        verbose=context.verbosity >= 1,
    )
    context.resources.append(source)
    context.deps.wait_for_agent(source)
    context.progress.milestone("source-startup", "worker 0 ready", worker_id=0)

    context.progress.milestone("source-cache", "filling source cache", worker_id=0)
    candidate_tokens = context.deps.tokenize_fill_prompts(context.config.model)
    if len(candidate_tokens) != len(context.deps.fill_prompts):
        raise MockRouterHarnessFailure("fill prompt text/token count mismatch")
    baselines: list[dict[str, Any]] = []
    for index, (prompt_text, token_ids) in enumerate(
        zip(context.deps.fill_prompts, candidate_tokens)
    ):
        baselines.append(
            context.deps.generate(
                source,
                context.config,
                context.deps.validate_generation_response,
                request_id=f"source-fill-{index}",
                input_text=prompt_text,
                token_ids=token_ids,
                seed=request.sampling_seed + index,
            )
        )
    candidate_index, block_hashes = context.deps.select_host_only_candidate(
        source_events,
        candidate_tokens,
        source,
    )
    prompt_text = context.deps.fill_prompts[candidate_index]
    prompt_token_ids = candidate_tokens[candidate_index]
    baseline = baselines[candidate_index]
    context.progress.milestone("source-cache", "host-only prefix ready", worker_id=0)

    target_events = context.deps.kv_event_subscriber_cls(
        f"tcp://127.0.0.1:{context.config.kv_event_ports[1]}"
    )
    context.resources.append(target_events)
    context.progress.milestone("target-startup", "starting worker 1", worker_id=1)
    target = context.deps.start_worker(
        context.config,
        1,
        "B",
        verbose=context.verbosity >= 1,
    )
    context.resources.append(target)
    context.deps.wait_for_agent(target)
    context.progress.milestone("target-startup", "worker 1 ready", worker_id=1)
    context.deps.drain_kv_events(target_events)
    g1_hit_blocks, local_g2_hit_blocks = target_events.state.prefix_hit_blocks(
        block_hashes
    )
    if any(
        target_events.state.is_resident(block_hash, medium)
        for block_hash in block_hashes
        for medium in ("GPU", "CPU")
    ):
        raise MockRouterHarnessFailure("target is not cold before transfer")
    context.progress.milestone("target-cache", "cold target verified", worker_id=1)

    source_endpoint = f"tcp://127.0.0.1:{context.config.control_ports[0]}"
    hint = context.deps.make_router_hint(
        request.request_id,
        source_endpoint,
        block_hashes,
    )
    plan = hint["actions"][0]["payload"]
    context.progress.milestone(
        "execution",
        "starting remote-G2 request",
        request_id=request.request_id,
    )
    try:
        remote = context.deps.generate(
            target,
            context.config,
            context.deps.validate_generation_response,
            request_id=request.request_id,
            input_text=prompt_text,
            token_ids=prompt_token_ids,
            seed=request.sampling_seed,
            kv_transfer_params={"kv_hint": hint},
        )
        observation = collect_transfer_observation(
            source_worker=source,
            target_worker=target,
            source_worker_id=0,
            target_worker_id=1,
            source_endpoint=source_endpoint,
            expected_plan=plan,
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
            source_worker_id=0,
            target_worker_id=1,
            source_worker=source,
            target_worker=target,
            plan=plan,
            parse_probe_records=context.deps.parse_probe_records,
            failed_transfer_metric=context.deps.failed_transfer_metric,
        )
    context.progress.milestone(
        "execution",
        "request completed",
        request_id=request.request_id,
    )
    return ExecutionResult(
        request_id=request.request_id,
        source_worker_id=0,
        target_worker_id=1,
        prompt_token_ids=tuple(prompt_token_ids),
        prompt_text=prompt_text,
        baseline_output_ids=tuple(baseline["output"]["token_ids"]),
        baseline_output_text=baseline["output"]["text"],
        remote_output_ids=tuple(remote["output"]["token_ids"]),
        remote_output_text=remote["output"]["text"],
        finish_reason=remote["finish_reason"],
        token_timestamps_ns=tuple(remote["token_timestamps_ns"]),
        generation_start_ns=remote["generation_start_ns"],
        coordinator_latency_ns=time.monotonic_ns() - coordinator_started,
        completion_latency_ns=observation.completion_latency_ns,
        transfer_start_wall_time_ns=observation.transfer_start_wall_time_ns,
        transfer_completion_wall_time_ns=(observation.transfer_completion_wall_time_ns),
        evidence=observation.evidence,
        cacheable_prompt_blocks=(len(prompt_token_ids) // context.config.block_size),
        g1_hit_blocks=g1_hit_blocks,
        local_g2_hit_blocks=local_g2_hit_blocks,
    )


__all__ = (
    "MockRouterLegacyExecutionContext",
    "execute_legacy_request",
)
