# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.routers.common.errors import close_all
from benchmarks.kvcrbench.kvcrbench.routers.common.prompts import (
    eviction_prompt_token_ids,
    eviction_variant_count,
    tokenize_fill_prompts,
)
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.execution import (
    finish_reason,
    target_cache_hit_blocks,
)
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.request_ops import (
    generate,
    wait_for_endpoint_instance_ids,
    wait_for_host_only,
    wait_for_host_only_candidate,
    wait_for_router_plan,
    wait_for_worker_ids,
)
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.router import build_router
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.router_ops import (
    clear_worker_cache,
    compute_router_block_hashes,
    overlap_scores,
    worker_ids,
    worker_overlap,
)
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.runtime import (
    DynamoEnvironment,
    DynamoHarnessConfig,
    start_worker,
)
from benchmarks.kvcrbench.kvcrbench.run.raw_io import decode_token_ids
from benchmarks.kvcrbench.kvcrbench.transfer.evidence import (
    parse_probe_records,
    validate_transfer_evidence,
)
from benchmarks.kvcrbench.kvcrbench.transfer.failures import (
    failed_transfer_metric,
    plan_from_records,
)
from benchmarks.kvcrbench.kvcrbench.transfer.operations import (
    wait_for_operation,
)
from benchmarks.kvcrbench.kvcrbench.transfer.timing import extract_transfer_timing


@dataclass(frozen=True)
class DynamoRouterDependencies:
    harness_config_from_benchmark: Callable[[KVCRBenchConfig, object], Any]
    environment_cls: Any
    build_router: Callable[[int], object]
    worker_ids: Callable[[object], set[int]]
    start_worker: Callable[..., object]
    wait_for_worker_ids: Callable[..., set[int]]
    wait_for_endpoint_instance_ids: Callable[..., set[int]]
    generate: Callable[
        ..., tuple[tuple[int, ...], list[dict[str, object]], tuple[int, ...], int]
    ]
    clear_worker_cache: Callable[[object, int], None]
    eviction_variant_count: Callable[..., int]
    eviction_prompt_token_ids: Callable[[tuple[int, ...], int], tuple[int, ...]]
    wait_for_host_only: Callable[..., dict[str, object]]
    overlap_scores: Callable[..., object]
    worker_overlap: Callable[[object, int], dict[str, object]]
    compute_router_block_hashes: Callable[..., tuple[object, ...]]
    wait_for_router_plan: Callable[..., dict[str, object]]
    wait_for_operation: Callable[..., list[dict[str, object]]]
    parse_probe_records: Callable[[str], list[dict[str, object]]]
    validate_transfer_evidence: Callable[..., object]
    extract_transfer_timing: Callable[..., object]
    tokenize_fill_prompts: Callable[[str], Sequence[list[int]]]
    wait_for_host_only_candidate: Callable[..., tuple[list[int], dict[str, object]]]
    plan_from_records: Callable[[Sequence[dict[str, object]]], dict[str, object] | None]
    failed_transfer_metric: Callable[..., object]
    close_all: Callable[[Sequence[object]], None]
    finish_reason: Callable[[list[dict[str, object]]], str | None]
    target_cache_hit_blocks: Callable[[dict[str, object]], tuple[int, int]]
    decode_token_ids: Callable[[str, Sequence[int]], str]


def default_dynamo_router_dependencies() -> DynamoRouterDependencies:
    return DynamoRouterDependencies(
        harness_config_from_benchmark=DynamoHarnessConfig.from_benchmark,
        environment_cls=DynamoEnvironment,
        build_router=build_router,
        worker_ids=worker_ids,
        start_worker=start_worker,
        wait_for_worker_ids=wait_for_worker_ids,
        wait_for_endpoint_instance_ids=wait_for_endpoint_instance_ids,
        generate=generate,
        clear_worker_cache=clear_worker_cache,
        eviction_variant_count=eviction_variant_count,
        eviction_prompt_token_ids=eviction_prompt_token_ids,
        wait_for_host_only=wait_for_host_only,
        overlap_scores=overlap_scores,
        worker_overlap=worker_overlap,
        compute_router_block_hashes=compute_router_block_hashes,
        wait_for_router_plan=wait_for_router_plan,
        wait_for_operation=wait_for_operation,
        parse_probe_records=parse_probe_records,
        validate_transfer_evidence=validate_transfer_evidence,
        extract_transfer_timing=extract_transfer_timing,
        tokenize_fill_prompts=tokenize_fill_prompts,
        wait_for_host_only_candidate=wait_for_host_only_candidate,
        plan_from_records=plan_from_records,
        failed_transfer_metric=failed_transfer_metric,
        close_all=close_all,
        finish_reason=finish_reason,
        target_cache_hit_blocks=target_cache_hit_blocks,
        decode_token_ids=decode_token_ids,
    )


__all__ = (
    "DynamoRouterDependencies",
    "default_dynamo_router_dependencies",
)
