# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, MutableSequence, Sequence
from dataclasses import dataclass
from typing import Any

from benchmarks.kvcrbench.kvcrbench.routers.common.errors import HarnessFailure
from benchmarks.kvcrbench.kvcrbench.run.progress import ProgressReporter


@dataclass(frozen=True)
class DynamoStartupContext:
    config: Any
    environment: Any
    resources: MutableSequence[object]
    worker_processes: MutableMapping[int, object]
    router_worker_ids: MutableMapping[int, int]
    cache_control_worker_ids: MutableMapping[int, int]
    deps: Any
    progress: ProgressReporter
    verbosity: int


def start_persistent_dynamo_router(context: DynamoStartupContext) -> object:
    context.environment.start()
    context.resources.append(context.environment)
    router = context.deps.build_router(context.config.block_size)
    context.resources.append(router)
    if context.deps.worker_ids(router):
        raise HarnessFailure("router was not empty before worker startup")
    for logical_id in range(len(context.config.gpu_indices)):
        _start_logical_worker(context, router, logical_id)
    return router


def _start_logical_worker(
    context: DynamoStartupContext,
    router: object,
    logical_id: int,
) -> None:
    before = set(context.router_worker_ids.values())
    before_control = set(context.cache_control_worker_ids.values())
    worker = context.deps.start_worker(
        context.config,
        logical_id,
        f"worker-{logical_id}",
        verbose=context.verbosity >= 1,
    )
    context.worker_processes[logical_id] = worker
    context.resources.append(worker)
    registered = context.deps.wait_for_worker_ids(
        router,
        logical_id + 1,
        tuple(context.worker_processes.values()),
    )
    new_ids = registered - before
    if len(new_ids) != 1:
        raise HarnessFailure(
            f"logical worker {logical_id} registered ambiguous "
            f"runtime IDs: {sorted(new_ids)}"
        )
    context.router_worker_ids[logical_id] = new_ids.pop()
    control_ids = context.deps.wait_for_endpoint_instance_ids(
        router,
        "dynamo.backend.clear_kv_blocks",
        logical_id + 1,
        tuple(context.worker_processes.values()),
    )
    new_control_ids = control_ids - before_control
    if len(new_control_ids) != 1:
        raise HarnessFailure(
            f"logical worker {logical_id} registered ambiguous "
            f"cache-control IDs: {sorted(new_control_ids)}"
        )
    context.cache_control_worker_ids[logical_id] = new_control_ids.pop()
    context.progress.milestone(
        "worker-startup",
        f"worker {logical_id} ready",
        worker_id=logical_id,
    )


def is_persistent_dynamo_router_healthy(
    *,
    started: bool,
    start_failed: bool,
    closed: bool,
    router: object | None,
    worker_processes: Mapping[int, object],
    router_worker_ids: Mapping[int, int],
    deps: Any,
) -> bool:
    if not started or start_failed or closed or router is None:
        return False
    if any(worker.process.poll() is not None for worker in worker_processes.values()):
        return False
    try:
        registered = deps.worker_ids(router)
    except BaseException:
        return False
    return set(router_worker_ids.values()) <= registered


def close_persistent_dynamo_router(
    *,
    resources: Sequence[object],
    worker_processes: MutableMapping[int, object],
    router_worker_ids: MutableMapping[int, int],
    cache_control_worker_ids: MutableMapping[int, int],
    close_all: Callable[[Sequence[object]], None],
) -> None:
    try:
        close_all(resources)
    finally:
        worker_processes.clear()
        router_worker_ids.clear()
        cache_control_worker_ids.clear()


__all__ = (
    "close_persistent_dynamo_router",
    "DynamoStartupContext",
    "is_persistent_dynamo_router_healthy",
    "start_persistent_dynamo_router",
)
