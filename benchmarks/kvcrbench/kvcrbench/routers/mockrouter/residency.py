# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from collections.abc import Sequence

from vllm.v1.core.kv_cache_utils import ExternalBlockHash

from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.errors import (
    MockRouterHarnessFailure,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.events import (
    KVEventSubscriber,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    MockRouterWorker,
)


def select_host_only_candidate(
    subscriber: KVEventSubscriber,
    candidates: tuple[list[int], ...],
    worker: MockRouterWorker,
    timeout_s: float = 120.0,
) -> tuple[int, tuple[ExternalBlockHash, ...]]:
    deadline = time.monotonic() + timeout_s
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        if worker.process.poll() is not None:
            raise MockRouterHarnessFailure(
                f"worker {worker.label} exited while waiting for host-only state:\n"
                f"{worker.tail()}"
            )
        subscriber.poll(min(500, max(0, int((deadline - time.monotonic()) * 1000))))
        for index, token_ids in enumerate(candidates):
            try:
                hashes = subscriber.state.host_only_prompt_hashes(token_ids)
            except ValueError as error:
                last_error = error
                continue
            return index, hashes
    raise MockRouterHarnessFailure(
        f"source did not expose a host-only prompt: {last_error}"
    )


def wait_for_host_only_prompt(
    subscriber: KVEventSubscriber,
    token_ids: Sequence[int],
    worker: MockRouterWorker,
    expected_blocks: int,
    timeout_s: float = 120.0,
) -> tuple[ExternalBlockHash, ...]:
    deadline = time.monotonic() + timeout_s
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        if worker.process.poll() is not None:
            raise MockRouterHarnessFailure(
                f"worker {worker.label} exited while waiting for host-only state:\n"
                f"{worker.tail()}"
            )
        subscriber.poll(min(500, max(0, int((deadline - time.monotonic()) * 1000))))
        try:
            hashes = subscriber.state.host_only_prompt_hashes(token_ids)
        except ValueError as error:
            last_error = error
            continue
        if len(hashes) >= expected_blocks:
            return hashes[:expected_blocks]
        last_error = ValueError(
            f"expected {expected_blocks} host-only blocks, got {len(hashes)}"
        )
    raise MockRouterHarnessFailure(
        f"source did not expose the complete host-only prompt: {last_error}"
    )


def drain_kv_events(
    subscriber: KVEventSubscriber,
    timeout_s: float = 1.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    while (remaining_s := deadline - time.monotonic()) > 0:
        if not subscriber.poll(max(1, int(remaining_s * 1000))):
            return


__all__ = (
    "drain_kv_events",
    "select_host_only_candidate",
    "wait_for_host_only_prompt",
)
