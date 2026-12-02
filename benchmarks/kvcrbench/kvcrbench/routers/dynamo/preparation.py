# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from benchmarks.kvcrbench.kvcrbench.routers.common.errors import HarnessFailure
from benchmarks.kvcrbench.kvcrbench.run.execution import PreparedRequest
from benchmarks.kvcrbench.kvcrbench.run.scenario import ScenarioRequest


@dataclass(frozen=True)
class DynamoPreparationContext:
    config: Any
    benchmark_config: Any
    router: object
    router_worker_ids: Mapping[int, int]
    cache_control_worker_ids: Mapping[int, int]
    deps: Any


def prepare_dynamo_request(
    context: DynamoPreparationContext,
    request: ScenarioRequest,
) -> PreparedRequest:
    started_ns = time.monotonic_ns()
    schedule = request.schedule
    source_runtime_id = context.router_worker_ids[schedule.source_worker_id]
    target_runtime_id = context.router_worker_ids[schedule.target_worker_id]
    prompt = list(request.prompt_token_ids)
    baseline, _, _, _ = context.deps.generate(
        context.config,
        context.router,
        prompt,
        source_runtime_id,
        seed=request.sampling_seed,
    )
    expected_blocks = context.benchmark_config.workload.cacheable_prompt_blocks
    context.deps.clear_worker_cache(
        context.router,
        context.cache_control_worker_ids[schedule.source_worker_id],
    )
    remote_blocks = schedule.remote_block_count
    if remote_blocks:
        _shape_remote_source_cache(
            context,
            request=request,
            prompt=prompt,
            source_runtime_id=source_runtime_id,
            remote_blocks=remote_blocks,
        )
    _validate_cold_target(
        context,
        request_id=request.request_id,
        prompt=prompt,
        target_runtime_id=target_runtime_id,
    )
    full_hashes = context.deps.compute_router_block_hashes(
        prompt,
        context.config.block_size,
    )[:expected_blocks]
    if len(full_hashes) != expected_blocks:
        raise HarnessFailure(
            f"request={request.request_id} exposes {len(full_hashes)} "
            f"router hashes; expected {expected_blocks}"
        )
    return PreparedRequest(
        scenario=request,
        prompt_token_ids=request.prompt_token_ids,
        prompt_text=context.deps.decode_token_ids(context.config.model, prompt),
        baseline_output_ids=baseline,
        baseline_output_text=context.deps.decode_token_ids(
            context.config.model,
            baseline,
        ),
        full_block_hashes=full_hashes,
        remote_block_hashes=full_hashes[:remote_blocks],
        source_control_endpoint=(
            f"tcp://127.0.0.1:{context.config.control_ports[schedule.source_worker_id]}"
        ),
        preparation_latency_ns=time.monotonic_ns() - started_ns,
    )


def validate_dynamo_prepared_batch(
    context: DynamoPreparationContext,
    prepared: Sequence[PreparedRequest],
) -> None:
    for item in prepared:
        schedule = item.scenario.schedule
        scores = context.deps.overlap_scores(
            context.router,
            list(item.prompt_token_ids),
        )
        source = context.deps.worker_overlap(
            scores,
            context.router_worker_ids[schedule.source_worker_id],
        )
        target = context.deps.worker_overlap(
            scores,
            context.router_worker_ids[schedule.target_worker_id],
        )
        remote = len(item.remote_block_hashes)
        if remote and (
            source.get("device_blocks", 0) != 0
            or source.get("host_pinned_extension_blocks", 0) < remote
        ):
            raise HarnessFailure(
                f"request={item.request_id} source host-only chain was lost"
            )
        if (
            target.get("device_blocks", 0) != 0
            or target.get("host_pinned_extension_blocks", 0) != 0
        ):
            raise HarnessFailure(f"request={item.request_id} target is no longer cold")


def _shape_remote_source_cache(
    context: DynamoPreparationContext,
    *,
    request: ScenarioRequest,
    prompt: list[int],
    source_runtime_id: int,
    remote_blocks: int,
) -> None:
    source_prompt = prompt[: remote_blocks * context.config.block_size]
    context.deps.generate(
        context.config,
        context.router,
        source_prompt,
        source_runtime_id,
        seed=request.sampling_seed,
    )
    variant_count = context.deps.eviction_variant_count(
        num_gpu_blocks=context.config.num_gpu_blocks,
        prompt_blocks=remote_blocks,
    )
    for variant in range(variant_count):
        context.deps.generate(
            context.config,
            context.router,
            list(
                context.deps.eviction_prompt_token_ids(
                    tuple(source_prompt),
                    variant,
                )
            ),
            source_runtime_id,
            seed=request.sampling_seed + variant + 1,
        )
    source_overlap = context.deps.wait_for_host_only(
        context.router,
        source_prompt,
        source_runtime_id,
    )
    if source_overlap.get("host_pinned_extension_blocks") < remote_blocks:
        raise HarnessFailure(
            f"request={request.request_id} source host-only overlap "
            f"is smaller than {remote_blocks} blocks"
        )


def _validate_cold_target(
    context: DynamoPreparationContext,
    *,
    request_id: str,
    prompt: list[int],
    target_runtime_id: int,
) -> None:
    scores = context.deps.overlap_scores(context.router, prompt)
    target_overlap = context.deps.worker_overlap(scores, target_runtime_id)
    if (
        target_overlap.get("device_blocks", 0) != 0
        or target_overlap.get("host_pinned_extension_blocks", 0) != 0
    ):
        raise HarnessFailure(f"request={request_id} target is not cold")


__all__ = (
    "DynamoPreparationContext",
    "prepare_dynamo_request",
    "validate_dynamo_prepared_batch",
)
