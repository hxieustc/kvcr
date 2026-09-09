# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import MutableSequence
from dataclasses import dataclass
from typing import Any

from benchmarks.kvccbench.kvccbench.routers.common.errors import HarnessFailure
from benchmarks.kvccbench.kvccbench.run.progress import ProgressReporter


@dataclass(frozen=True)
class DynamoLegacySetupContext:
    config: Any
    environment: Any
    deps: Any
    resources: MutableSequence[object]
    progress: ProgressReporter
    verbosity: int
    request_id: str


@dataclass(frozen=True)
class DynamoLegacyTransferSetup:
    router: object
    source_worker: object
    target_worker: object
    source_worker_id: int
    target_worker_id: int
    prompt: list[int]
    baseline_output_ids: tuple[int, ...]
    g1_hit_blocks: int
    local_g2_hit_blocks: int


def prepare_legacy_dynamo_transfer(
    context: DynamoLegacySetupContext,
) -> DynamoLegacyTransferSetup:
    context.progress.milestone("setup", "starting Dynamo runtime and router")
    context.environment.start()
    context.resources.append(context.environment)
    router = context.deps.build_router(context.config.block_size)
    context.resources.append(router)
    if context.deps.worker_ids(router):
        raise HarnessFailure("router was not empty before worker startup")

    source, source_worker_id = _start_source(context, router)
    prompt, baseline = _fill_source_cache(context, router, source_worker_id)
    target, target_worker_id = _start_target(context, router, source, source_worker_id)
    g1_hit_blocks, local_g2_hit_blocks = _validate_legacy_cache_state(
        context,
        router,
        prompt,
        source_worker_id,
        target_worker_id,
    )
    return DynamoLegacyTransferSetup(
        router=router,
        source_worker=source,
        target_worker=target,
        source_worker_id=source_worker_id,
        target_worker_id=target_worker_id,
        prompt=prompt,
        baseline_output_ids=baseline,
        g1_hit_blocks=g1_hit_blocks,
        local_g2_hit_blocks=local_g2_hit_blocks,
    )


def _start_source(
    context: DynamoLegacySetupContext,
    router: object,
) -> tuple[object, int]:
    context.progress.milestone("source-startup", "starting worker 0", worker_id=0)
    source = context.deps.start_worker(
        context.config,
        0,
        "A",
        verbose=context.verbosity >= 1,
    )
    context.resources.append(source)
    source_ids = context.deps.wait_for_worker_ids(router, 1, (source,))
    if len(source_ids) != 1:
        raise HarnessFailure(f"expected one source worker, got {source_ids}")
    source_worker_id = next(iter(source_ids))
    context.progress.milestone("source-startup", "worker 0 ready", worker_id=0)
    return source, source_worker_id


def _fill_source_cache(
    context: DynamoLegacySetupContext,
    router: object,
    source_worker_id: int,
) -> tuple[list[int], tuple[int, ...]]:
    context.progress.milestone("source-cache", "filling source cache", worker_id=0)
    candidates = context.deps.tokenize_fill_prompts(context.config.model)
    baselines: dict[tuple[int, ...], tuple[int, ...]] = {}
    for candidate in candidates:
        output, _, _, _ = context.deps.generate(
            context.config,
            router,
            candidate,
            source_worker_id,
        )
        baselines[tuple(candidate)] = output
    prompt, _ = context.deps.wait_for_host_only_candidate(
        router,
        candidates,
        source_worker_id,
    )
    baseline = baselines[tuple(prompt)]
    context.progress.milestone("source-cache", "host-only prefix ready", worker_id=0)
    return prompt, baseline


def _start_target(
    context: DynamoLegacySetupContext,
    router: object,
    source: object,
    source_worker_id: int,
) -> tuple[object, int]:
    context.progress.milestone("target-startup", "starting worker 1", worker_id=1)
    target = context.deps.start_worker(
        context.config,
        1,
        "B",
        verbose=context.verbosity >= 1,
    )
    context.resources.append(target)
    worker_set = context.deps.wait_for_worker_ids(router, 2, (source, target))
    targets = worker_set - {source_worker_id}
    if len(targets) != 1:
        raise HarnessFailure(
            f"expected one target distinct from source {source_worker_id}, "
            f"got {worker_set}"
        )
    target_worker_id = next(iter(targets))
    context.progress.milestone("target-startup", "worker 1 ready", worker_id=1)
    return target, target_worker_id


def _validate_legacy_cache_state(
    context: DynamoLegacySetupContext,
    router: object,
    prompt: list[int],
    source_worker_id: int,
    target_worker_id: int,
) -> tuple[int, int]:
    scores = context.deps.overlap_scores(router, prompt)
    source_overlap = context.deps.worker_overlap(scores, source_worker_id)
    target_overlap = context.deps.worker_overlap(scores, target_worker_id)
    g1_hit_blocks, local_g2_hit_blocks = context.deps.target_cache_hit_blocks(
        target_overlap
    )
    if (
        source_overlap.get("device_blocks", 0) != 0
        or source_overlap.get("host_pinned_extension_blocks", 0) <= 0
    ):
        raise HarnessFailure(
            f"request={context.request_id} source={source_worker_id} "
            f"target={target_worker_id}: source is not host-only"
        )
    if (
        target_overlap.get("device_blocks", 0) != 0
        or target_overlap.get("host_pinned_extension_blocks", 0) != 0
    ):
        raise HarnessFailure(
            f"request={context.request_id} source={source_worker_id} "
            f"target={target_worker_id}: target is not cold"
        )
    context.progress.milestone("target-cache", "cold target verified", worker_id=1)
    return g1_hit_blocks, local_g2_hit_blocks


__all__ = (
    "DynamoLegacySetupContext",
    "DynamoLegacyTransferSetup",
    "prepare_legacy_dynamo_transfer",
)
