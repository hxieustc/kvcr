# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from typing import Any

from benchmarks.kvcrbench.kvcrbench.routers.common.errors import HarnessFailure
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.router import RouterContext


def worker_ids(router: RouterContext, timeout_s: float = 30.0) -> set[int]:
    async def get_ids() -> set[int]:
        tokens = list(range(100, 100 + 16))
        rows = await router.router.get_potential_loads(tokens)
        return {row["worker_id"] for row in rows}

    return router.run(get_ids(), timeout_s=timeout_s)


def endpoint_instance_ids(
    router: RouterContext,
    endpoint_name: str,
    timeout_s: float = 30.0,
) -> set[int]:
    async def get_ids() -> set[int]:
        endpoint = router.runtime.endpoint(endpoint_name)
        client = await endpoint.client()
        return set(client.instance_ids())

    return router.run(get_ids(), timeout_s=timeout_s)


def clear_worker_cache(
    router: RouterContext,
    worker_id: int,
    timeout_s: float = 30.0,
) -> None:
    async def clear() -> None:
        endpoint = router.runtime.endpoint("dynamo.backend.clear_kv_blocks")
        client = await endpoint.client()
        response_stream = await client.direct({}, worker_id)
        responses = []
        async for response in response_stream:
            data = response.data()
            if isinstance(data, str):
                data = json.loads(data)
            responses.append(data)
        if not responses or any(
            not isinstance(response, dict) or response.get("status") != "success"
            for response in responses
        ):
            raise HarnessFailure(f"worker {worker_id} cache clear failed: {responses}")

    router.run(clear(), timeout_s=timeout_s)


def overlap_scores(
    router: RouterContext,
    token_ids: list[int],
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    async def query() -> dict[str, Any]:
        return await router.router.get_overlap_scores(token_ids, include_shared=False)

    return router.run(query(), timeout_s=timeout_s)


def worker_overlap(scores: dict[str, Any], worker_id: int) -> dict[str, Any]:
    try:
        return next(
            row
            for row in scores.get("workers", [])
            if row.get("worker_id") == worker_id
        )
    except StopIteration as error:
        raise HarnessFailure(
            f"router overlap response omitted worker {worker_id}: {scores}"
        ) from error


def compute_router_block_hashes(
    token_ids: list[int],
    block_size: int,
) -> tuple[int, ...]:
    from dynamo._core import compute_block_hash_for_seq

    return tuple(compute_block_hash_for_seq(token_ids, block_size))


__all__ = (
    "clear_worker_cache",
    "compute_router_block_hashes",
    "endpoint_instance_ids",
    "overlap_scores",
    "worker_ids",
    "worker_overlap",
)
