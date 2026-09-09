# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import concurrent.futures
import time
from collections.abc import Iterable
from typing import Any

from benchmarks.kvccbench.kvccbench.routers.common.errors import HarnessFailure
from benchmarks.kvccbench.kvccbench.routers.dynamo.router import RouterContext
from benchmarks.kvccbench.kvccbench.routers.dynamo.router_ops import (
    endpoint_instance_ids,
    overlap_scores,
    worker_ids,
    worker_overlap,
)
from benchmarks.kvccbench.kvccbench.routers.dynamo.runtime import (
    DynamoHarnessConfig,
    WorkerProcess,
)
from benchmarks.kvccbench.kvccbench.transfer.evidence import (
    parse_probe_records,
)
from benchmarks.kvccbench.kvccbench.transfer.operations import wait_for_operation


def wait_for_endpoint_instance_ids(
    router: RouterContext,
    endpoint_name: str,
    expected_count: int,
    workers: Iterable[WorkerProcess],
    timeout_s: float = 180.0,
) -> set[int]:
    deadline = time.monotonic() + timeout_s
    workers = tuple(workers)
    last_ids: set[int] = set()
    while time.monotonic() < deadline:
        for worker in workers:
            if worker.process.poll() is not None:
                raise HarnessFailure(
                    f"worker {worker.label} exited with "
                    f"{worker.process.returncode}:\n{worker.tail()}"
                )
        remaining = deadline - time.monotonic()
        try:
            last_ids = endpoint_instance_ids(
                router,
                endpoint_name,
                timeout_s=min(30.0, remaining),
            )
        except concurrent.futures.TimeoutError:
            break
        if len(last_ids) >= expected_count:
            return last_ids
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    raise HarnessFailure(
        f"endpoint {endpoint_name} exposed {sorted(last_ids)}; "
        f"expected {expected_count} instances"
    )


def wait_for_worker_ids(
    router: RouterContext,
    expected_count: int,
    workers: Iterable[WorkerProcess],
    timeout_s: float = 180.0,
) -> set[int]:
    deadline = time.monotonic() + timeout_s
    workers = tuple(workers)
    last_ids: set[int] = set()
    while time.monotonic() < deadline:
        for worker in workers:
            if worker.process.poll() is not None:
                raise HarnessFailure(
                    f"worker {worker.label} exited with "
                    f"{worker.process.returncode}:\n{worker.tail()}"
                )
        remaining = deadline - time.monotonic()
        try:
            last_ids = worker_ids(router, timeout_s=min(30.0, remaining))
        except concurrent.futures.TimeoutError:
            break
        if len(last_ids) >= expected_count:
            return last_ids
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    diagnostics = "\n\n".join(
        f"worker {worker.label}:\n{worker.tail()}" for worker in workers
    )
    raise HarnessFailure(
        f"only workers {sorted(last_ids)} registered after {timeout_s}s\n{diagnostics}"
    )


def wait_for_host_only(
    router: RouterContext,
    token_ids: list[int],
    worker_id: int,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    scores: dict[str, Any] = {}
    while time.monotonic() < deadline:
        scores = overlap_scores(router, token_ids)
        row = worker_overlap(scores, worker_id)
        if (
            row.get("device_blocks", 0) == 0
            and row.get("host_pinned_extension_blocks", 0) > 0
        ):
            return row
        time.sleep(1.0)
    raise HarnessFailure(
        f"worker {worker_id} did not expose a host-only prefix: {scores}"
    )


def wait_for_host_only_candidate(
    router: RouterContext,
    candidates: Iterable[list[int]],
    worker_id: int,
    timeout_s: float = 120.0,
) -> tuple[list[int], dict[str, Any]]:
    candidate_list = list(candidates)
    deadline = time.monotonic() + timeout_s
    last_scores: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        last_scores = []
        for token_ids in candidate_list:
            scores = overlap_scores(router, token_ids)
            last_scores.append(scores)
            row = worker_overlap(scores, worker_id)
            if (
                row.get("device_blocks", 0) == 0
                and row.get("host_pinned_extension_blocks", 0) > 0
            ):
                return token_ids, row
        time.sleep(1.0)
    raise HarnessFailure(
        f"worker {worker_id} did not expose a host-only filled prefix: {last_scores}"
    )


def generate(
    config: DynamoHarnessConfig,
    router: RouterContext,
    token_ids: list[int],
    worker_id: int,
    *,
    extra_args: dict[str, Any] | None = None,
    seed: int = 0,
) -> tuple[tuple[int, ...], list[dict[str, Any]], tuple[int, ...], int]:
    chunks: list[dict[str, Any]] = []
    timestamps: list[int] = []
    generation_start_ns = time.monotonic_ns()
    sampling_options = {"temperature": 0.0, "seed": seed}
    request_extra_args = dict(extra_args or {})
    request_extra_args["sampling_options"] = sampling_options

    async def consume() -> None:
        stream = await router.router.generate(
            token_ids=token_ids,
            model=config.model,
            stop_conditions={
                "max_tokens": config.max_output_tokens,
                "ignore_eos": True,
            },
            sampling_options=sampling_options,
            worker_id=worker_id,
            extra_args=request_extra_args,
            response_buffer_size=0,
        )
        async for chunk in stream:
            if not isinstance(chunk, dict):
                raise HarnessFailure("router returned a non-object chunk")
            chunks.append(chunk)
            received_ns = time.monotonic_ns()
            token_ids_in_chunk = chunk.get("token_ids", ())
            if not isinstance(token_ids_in_chunk, list):
                raise HarnessFailure("router returned invalid token IDs")
            timestamps.extend(received_ns for _ in token_ids_in_chunk)

    router.run(consume(), timeout_s=180.0)
    output = tuple(token for chunk in chunks for token in chunk.get("token_ids", ()))
    return (
        output,
        chunks,
        tuple(timestamps),
        generation_start_ns,
    )


def wait_for_router_plan(
    worker: WorkerProcess,
    *,
    benchmark_request_id: str,
    source_endpoint: str,
    expected_blocks: int,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if worker.process.poll() is not None:
            raise HarnessFailure(
                f"worker {worker.label} exited while waiting for router plan:\n"
                f"{worker.tail()}"
            )
        for record in reversed(parse_probe_records(worker.log_text())):
            if (
                record.get("operation") != "router_decision"
                or record.get("benchmark_request_id") != benchmark_request_id
            ):
                continue
            plan = record.get("plan")
            hashes = plan.get("block_hashes") if isinstance(plan, dict) else None
            if (
                isinstance(hashes, list)
                and len(hashes) == expected_blocks
                and plan.get("source_control_endpoint") == source_endpoint
            ):
                return plan
        time.sleep(0.1)
    raise HarnessFailure(
        f"worker {worker.label} did not emit the expected router plan for "
        f"{benchmark_request_id}:\n{worker.tail()}"
    )


__all__ = (
    "generate",
    "wait_for_endpoint_instance_ids",
    "wait_for_host_only",
    "wait_for_host_only_candidate",
    "wait_for_operation",
    "wait_for_router_plan",
    "wait_for_worker_ids",
)
