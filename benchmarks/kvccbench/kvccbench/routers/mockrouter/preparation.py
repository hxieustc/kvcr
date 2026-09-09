# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from benchmarks.kvccbench.kvccbench.config import KVCCBenchConfig
from benchmarks.kvccbench.kvccbench.routers.mockrouter.assignment import (
    local_prefix_prompt_token_ids,
    remote_hash_slice,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.config import (
    MockRouterHarnessConfig,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.dependencies import (
    MockRouterDependencies,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.errors import (
    MockRouterHarnessFailure,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.events import (
    KVEventSubscriber,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.worker import (
    MockRouterWorker,
)
from benchmarks.kvccbench.kvccbench.run.execution import PreparedRequest
from benchmarks.kvccbench.kvccbench.run.scenario import ScenarioRequest


@dataclass(frozen=True)
class MockRouterPreparationContext:
    config: MockRouterHarnessConfig
    benchmark_config: KVCCBenchConfig
    workers: Mapping[int, MockRouterWorker]
    events: Mapping[int, KVEventSubscriber]
    deps: MockRouterDependencies


def prepare_request(
    context: MockRouterPreparationContext,
    request: ScenarioRequest,
) -> PreparedRequest:
    started_ns = time.monotonic_ns()
    schedule = request.schedule
    source = context.workers[schedule.source_worker_id]
    target_events = context.events[schedule.target_worker_id]
    baseline = context.deps.generate(
        source,
        context.config,
        context.deps.validate_generation_response,
        request_id=f"prepare-{request.request_id}",
        input_text="",
        token_ids=list(request.prompt_token_ids),
        seed=request.sampling_seed,
    )
    for variant in range(2):
        context.deps.generate(
            source,
            context.config,
            context.deps.validate_generation_response,
            request_id=f"evict-{variant}-{request.request_id}",
            input_text="",
            token_ids=list(
                context.deps.eviction_prompt_token_ids(
                    request.prompt_token_ids,
                    variant,
                )
            ),
            seed=request.sampling_seed + variant + 1,
        )
    full_hashes = context.deps.wait_for_host_only_prompt(
        context.events[schedule.source_worker_id],
        request.prompt_token_ids,
        source,
        context.benchmark_config.workload.cacheable_prompt_blocks,
    )
    local_prompt = local_prefix_prompt_token_ids(
        request.prompt_token_ids,
        block_size=context.benchmark_config.model.block_size,
        local_blocks=schedule.local_block_count,
    )
    if local_prompt:
        target = context.workers[schedule.target_worker_id]
        context.deps.generate(
            target,
            context.config,
            context.deps.validate_generation_response,
            request_id=f"local-{request.request_id}",
            input_text="",
            token_ids=list(local_prompt),
            seed=request.sampling_seed + 10_000,
        )
        if schedule.local_tier == "local_g2":
            for variant in range(
                local_g2_eviction_variants(
                    g1_capacity_blocks=(
                        context.benchmark_config.cache.num_gpu_blocks_override
                    ),
                    local_blocks=schedule.local_block_count,
                )
            ):
                context.deps.generate(
                    target,
                    context.config,
                    context.deps.validate_generation_response,
                    request_id=f"local-evict-{variant}-{request.request_id}",
                    input_text="",
                    token_ids=list(
                        context.deps.eviction_prompt_token_ids(local_prompt, variant)
                    ),
                    seed=request.sampling_seed + 20_000 + variant,
                )
    context.deps.drain_kv_events(target_events)
    if schedule.local_block_count:
        g1_hit_blocks, local_g2_hit_blocks = target_events.state.prefix_hit_blocks(
            full_hashes
        )
        if schedule.local_tier == "g1" and g1_hit_blocks != schedule.local_block_count:
            raise MockRouterHarnessFailure(
                f"request={request.request_id} expected "
                f"{schedule.local_block_count} G1 local blocks, got {g1_hit_blocks}"
            )
        if (
            schedule.local_tier == "local_g2"
            and local_g2_hit_blocks != schedule.local_block_count
        ):
            raise MockRouterHarnessFailure(
                f"request={request.request_id} expected "
                f"{schedule.local_block_count} local-G2 blocks, got "
                f"{local_g2_hit_blocks}"
            )
    elif not target_events.state.chain_is_cold(full_hashes):
        raise MockRouterHarnessFailure(
            f"request={request.request_id} target="
            f"{schedule.target_worker_id} is not cold"
        )
    remote_hashes = remote_hash_slice(
        full_hashes,
        local_blocks=schedule.local_block_count,
        remote_blocks=schedule.remote_block_count,
    )
    return PreparedRequest(
        scenario=request,
        prompt_token_ids=request.prompt_token_ids,
        prompt_text=baseline["input"]["text"],
        baseline_output_ids=tuple(baseline["output"]["token_ids"]),
        baseline_output_text=baseline["output"]["text"],
        full_block_hashes=full_hashes,
        remote_block_hashes=remote_hashes,
        source_control_endpoint=(
            f"tcp://127.0.0.1:{context.config.control_ports[schedule.source_worker_id]}"
        ),
        preparation_latency_ns=time.monotonic_ns() - started_ns,
    )


def local_g2_eviction_variants(
    *,
    g1_capacity_blocks: int,
    local_blocks: int,
) -> int:
    if g1_capacity_blocks <= 0:
        raise ValueError("g1_capacity_blocks must be positive")
    if local_blocks <= 0:
        raise ValueError("local_blocks must be positive")
    return math.ceil(g1_capacity_blocks / local_blocks)


def validate_prepared_batch(
    context: MockRouterPreparationContext,
    prepared: Sequence[PreparedRequest],
) -> None:
    for item in prepared:
        schedule = item.scenario.schedule
        source_events = context.events[schedule.source_worker_id]
        target_events = context.events[schedule.target_worker_id]
        context.deps.drain_kv_events(source_events)
        context.deps.drain_kv_events(target_events)
        if not source_events.state.chain_is_host_only(item.full_block_hashes):
            raise MockRouterHarnessFailure(
                f"request={item.request_id} source host-only chain was lost"
            )
        if schedule.local_block_count:
            g1_hit_blocks, local_g2_hit_blocks = target_events.state.prefix_hit_blocks(
                item.full_block_hashes
            )
            if (
                schedule.local_tier == "g1"
                and g1_hit_blocks != schedule.local_block_count
            ):
                raise MockRouterHarnessFailure(
                    f"request={item.request_id} expected "
                    f"{schedule.local_block_count} G1 local blocks, got "
                    f"{g1_hit_blocks}"
                )
            if (
                schedule.local_tier == "local_g2"
                and local_g2_hit_blocks != schedule.local_block_count
            ):
                raise MockRouterHarnessFailure(
                    f"request={item.request_id} expected "
                    f"{schedule.local_block_count} local-G2 blocks, got "
                    f"{local_g2_hit_blocks}"
                )
        elif not target_events.state.chain_is_cold(item.full_block_hashes):
            raise MockRouterHarnessFailure(
                f"request={item.request_id} target is no longer cold"
            )


__all__ = (
    "MockRouterPreparationContext",
    "local_g2_eviction_variants",
    "prepare_request",
    "validate_prepared_batch",
)
