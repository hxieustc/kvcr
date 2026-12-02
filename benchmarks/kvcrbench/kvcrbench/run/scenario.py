# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Literal

from benchmarks.kvcrbench.kvcrbench.run.workload import (
    NormalizedRequest,
    build_token_id_pool,
    generate_synthetic_requests,
    replace_prompt_suffix,
)

if TYPE_CHECKING:
    from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig

RequestPhase = Literal["warmup", "measured"]


@dataclass(frozen=True)
class ScheduledRequest:
    request_index: int
    phase: RequestPhase
    source_worker_id: int
    target_worker_id: int
    remote_block_count: int
    local_tier: str = "none"
    local_block_count: int = 0
    remote_block_start: int = 0
    assignment_group_id: str | None = None
    assignment_enabled: bool = False


@dataclass(frozen=True)
class ScenarioRequest(NormalizedRequest):
    schedule: ScheduledRequest

    @classmethod
    def from_request(
        cls,
        request: NormalizedRequest,
        schedule: ScheduledRequest,
    ) -> ScenarioRequest:
        values = {
            field.name: getattr(request, field.name)
            for field in fields(NormalizedRequest)
        }
        return cls(**values, schedule=schedule)

    @property
    def request(self) -> NormalizedRequest:
        values = {
            field.name: getattr(self, field.name) for field in fields(NormalizedRequest)
        }
        return NormalizedRequest(**values)


def remote_block_count(ratio: float, cacheable_blocks: int) -> int:
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("remote_g2_ratio must be between 0 and 1")
    if cacheable_blocks <= 0:
        raise ValueError("cacheable_blocks must be positive")
    exact = ratio * cacheable_blocks
    rounded = round(exact)
    if abs(exact - rounded) > 1e-9:
        raise ValueError("remote_g2_ratio must select a whole cacheable block count")
    return rounded


def assignment_remote_block_count(
    config: KVCRBenchConfig,
) -> int:
    workload = config.workload
    if workload.assignment_remote_blocks is not None:
        return workload.assignment_remote_blocks
    return remote_block_count(
        workload.remote_g2_ratio,
        workload.cacheable_prompt_blocks,
    )


def scenario_prompt_tokens(
    cacheable_prompt_blocks: int,
    block_size: int,
) -> int:
    if cacheable_prompt_blocks <= 0:
        raise ValueError("cacheable_prompt_blocks must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return (cacheable_prompt_blocks + 1) * block_size


def minimum_scenario_gpu_blocks(
    config: KVCRBenchConfig,
) -> int:
    workload = config.workload
    request_blocks = math.ceil((workload.isl + workload.osl) / config.model.block_size)
    return request_blocks + 1


def validate_scenario_config(
    config: KVCRBenchConfig,
) -> KVCRBenchConfig:
    workload = config.workload
    if workload.mode != "synthetic":
        return config

    expected_isl = scenario_prompt_tokens(
        workload.cacheable_prompt_blocks,
        config.model.block_size,
    )
    if workload.isl != expected_isl:
        raise ValueError(f"isl must equal {expected_isl} for scenario geometry")
    if workload.shared_prefix_ratio != 0.0:
        raise ValueError("shared_prefix_ratio must be zero for scenario geometry")
    if workload.concurrency > workload.preparation_batch_size:
        raise ValueError("concurrency must not exceed preparation_batch_size")
    if workload.preparation_batch_size > len(config.workers):
        raise ValueError("preparation_batch_size must not exceed worker count")
    if workload.assignment_enabled:
        worker_ids = {worker.id for worker in config.workers}
        if workload.assignment_source_worker_id not in worker_ids:
            raise ValueError("assignment_source_worker_id must identify a worker")
        if workload.assignment_target_worker_id not in worker_ids:
            raise ValueError("assignment_target_worker_id must identify a worker")
        if workload.assignment_source_worker_id == workload.assignment_target_worker_id:
            raise ValueError("assignment source and target workers must differ")
        remote_blocks = assignment_remote_block_count(config)
        if (
            workload.assignment_local_blocks + remote_blocks
            > workload.cacheable_prompt_blocks
        ):
            raise ValueError(
                "assignment local and remote blocks must not exceed cacheable blocks"
            )

    minimum_blocks = minimum_scenario_gpu_blocks(config)
    configured_blocks = config.cache.num_gpu_blocks_override
    if configured_blocks < minimum_blocks:
        raise ValueError(
            "num_gpu_blocks_override must be at least "
            f"{minimum_blocks} for scenario geometry"
        )
    configured_token_capacity = (configured_blocks - 1) * config.model.block_size
    if config.model.max_model_len > configured_token_capacity:
        raise ValueError("max_model_len must not exceed configured G1 token capacity")
    return config


def ordered_pairs(
    worker_ids: tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    size = len(worker_ids)
    if size < 2:
        raise ValueError("ordered pairs require at least two workers")
    if len(set(worker_ids)) != size:
        raise ValueError("worker IDs must be unique")
    return tuple(
        (
            worker_ids[source_index],
            worker_ids[(source_index + offset) % size],
        )
        for offset in range(1, size)
        for source_index in range(size)
    )


def build_schedule(
    *,
    worker_ids: tuple[int, ...],
    request_count: int,
    phase: RequestPhase,
    remote_g2_ratio: float,
    cacheable_blocks: int,
    request_index_offset: int = 0,
    assignment_enabled: bool = False,
    assignment_source_worker_id: int | None = None,
    assignment_target_worker_id: int | None = None,
    assignment_local_tier: str = "none",
    assignment_local_blocks: int = 0,
    assignment_remote_blocks: int | None = None,
    assignment_group_id: str | None = None,
) -> tuple[ScheduledRequest, ...]:
    if request_count < 0:
        raise ValueError("request_count must be nonnegative")
    if request_index_offset < 0:
        raise ValueError("request_index_offset must be nonnegative")
    if phase not in {"warmup", "measured"}:
        raise ValueError(f"unknown request phase: {phase}")
    remote_blocks = (
        assignment_remote_blocks
        if assignment_enabled and assignment_remote_blocks is not None
        else remote_block_count(remote_g2_ratio, cacheable_blocks)
    )
    if assignment_enabled:
        if assignment_source_worker_id is None or assignment_target_worker_id is None:
            raise ValueError("assignment source and target workers are required")
        return tuple(
            ScheduledRequest(
                request_index=request_index_offset + index,
                phase=phase,
                source_worker_id=assignment_source_worker_id,
                target_worker_id=assignment_target_worker_id,
                remote_block_count=remote_blocks,
                local_tier=assignment_local_tier,
                local_block_count=assignment_local_blocks,
                remote_block_start=assignment_local_blocks,
                assignment_group_id=assignment_group_id,
                assignment_enabled=True,
            )
            for index in range(request_count)
        )
    pairs = ordered_pairs(worker_ids)
    return tuple(
        ScheduledRequest(
            request_index=request_index_offset + index,
            phase=phase,
            source_worker_id=pairs[index % len(pairs)][0],
            target_worker_id=pairs[index % len(pairs)][1],
            remote_block_count=remote_blocks,
        )
        for index in range(request_count)
    )


def preparation_batches(
    schedule: Sequence[ScheduledRequest],
    batch_size: int,
) -> tuple[tuple[ScheduledRequest, ...], ...]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return tuple(
        tuple(schedule[start : start + batch_size])
        for start in range(0, len(schedule), batch_size)
    )


def build_scenario_requests(
    config: KVCRBenchConfig,
    token_ids: Sequence[int] | range,
    *,
    generation_suffix_token_ids: Sequence[int] | None = None,
) -> tuple[ScenarioRequest, ...]:
    workload = config.workload
    if workload.isl + workload.osl > config.model.max_model_len:
        raise ValueError("scenario prompt tokens + osl must be <= max_model_len")
    total = workload.warmup_requests + workload.num_requests
    usable_token_ids = build_token_id_pool(token_ids)
    requests = generate_synthetic_requests(
        num_requests=total,
        isl=workload.isl,
        osl=workload.osl,
        block_size=config.model.block_size,
        token_ids=usable_token_ids,
        seed=config.run.seed,
        shared_prefix_ratio=workload.shared_prefix_ratio,
        replay_policy=workload.replay_policy or "concurrency",
        concurrency=workload.concurrency,
        target_worker_policy=workload.pairing_policy,
        remote_g2_ratio=workload.remote_g2_ratio,
    )
    suffix_source = tuple(generation_suffix_token_ids or usable_token_ids)
    if len(suffix_source) < config.model.block_size:
        raise ValueError("scenario generation suffix is smaller than one block")
    stable_suffix = suffix_source[-config.model.block_size :]
    requests = tuple(
        replace_prompt_suffix(
            request,
            stable_suffix,
            block_size=config.model.block_size,
        )
        for request in requests
    )
    worker_ids = tuple(worker.id for worker in config.workers)
    warmup_schedule = build_schedule(
        worker_ids=worker_ids,
        request_count=workload.warmup_requests,
        phase="warmup",
        remote_g2_ratio=workload.remote_g2_ratio,
        cacheable_blocks=workload.cacheable_prompt_blocks,
        assignment_enabled=workload.assignment_enabled,
        assignment_source_worker_id=workload.assignment_source_worker_id,
        assignment_target_worker_id=workload.assignment_target_worker_id,
        assignment_local_tier=workload.assignment_local_tier,
        assignment_local_blocks=workload.assignment_local_blocks,
        assignment_remote_blocks=workload.assignment_remote_blocks,
        assignment_group_id=workload.assignment_group_id,
    )
    measured_schedule = build_schedule(
        worker_ids=worker_ids,
        request_count=workload.num_requests,
        phase="measured",
        remote_g2_ratio=workload.remote_g2_ratio,
        cacheable_blocks=workload.cacheable_prompt_blocks,
        request_index_offset=workload.warmup_requests,
        assignment_enabled=workload.assignment_enabled,
        assignment_source_worker_id=workload.assignment_source_worker_id,
        assignment_target_worker_id=workload.assignment_target_worker_id,
        assignment_local_tier=workload.assignment_local_tier,
        assignment_local_blocks=workload.assignment_local_blocks,
        assignment_remote_blocks=workload.assignment_remote_blocks,
        assignment_group_id=workload.assignment_group_id,
    )
    scenario_requests = tuple(
        ScenarioRequest.from_request(request, schedule)
        for request, schedule in zip(
            requests,
            warmup_schedule + measured_schedule,
            strict=True,
        )
    )
    _validate_unique_cacheable_hashes(
        scenario_requests,
        workload.cacheable_prompt_blocks,
    )
    return scenario_requests


def _validate_unique_cacheable_hashes(
    requests: Sequence[ScenarioRequest],
    cacheable_blocks: int,
) -> None:
    owners: dict[str, str] = {}
    for scenario_request in requests:
        hashes = scenario_request.logical_hash_ids[:cacheable_blocks]
        if len(hashes) != cacheable_blocks:
            raise ValueError(
                f"{scenario_request.request_id} exposes {len(hashes)} cacheable "
                f"blocks; expected {cacheable_blocks}"
            )
        for block_hash in hashes:
            previous = owners.setdefault(
                block_hash,
                scenario_request.request_id,
            )
            if previous != scenario_request.request_id:
                raise ValueError(
                    "cacheable logical hash repeats across requests: "
                    f"{block_hash} belongs to {previous} and "
                    f"{scenario_request.request_id}"
                )
