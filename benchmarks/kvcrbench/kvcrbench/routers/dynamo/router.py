# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Coroutine


async def _drain_loop(runtime: Any | None) -> None:
    loop = asyncio.get_running_loop()
    try:
        current = asyncio.current_task()
        tasks = [
            task
            for task in asyncio.all_tasks()
            if task is not current and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await loop.shutdown_asyncgens()
        if runtime is not None:
            runtime.shutdown()
    finally:
        loop.call_soon(loop.stop)


def _close_loop(
    loop: asyncio.AbstractEventLoop,
    thread: threading.Thread,
    runtime: Any | None,
    timeout_s: float = 10.0,
) -> None:
    cleanup_error: BaseException | None = None
    try:
        cleanup = asyncio.run_coroutine_threadsafe(_drain_loop(runtime), loop)
        cleanup.result(timeout=timeout_s)
    except BaseException as error:
        cleanup_error = error
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=timeout_s)
    if thread.is_alive():
        raise RuntimeError("router event-loop thread did not stop") from cleanup_error
    if not loop.is_closed():
        loop.close()
    if cleanup_error is not None:
        raise cleanup_error


class RouterContext:
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        thread: threading.Thread,
        runtime: Any,
        router: Any,
    ) -> None:
        self.loop = loop
        self.thread = thread
        self.runtime = runtime
        self.router = router

    def run(
        self,
        coroutine: Coroutine[Any, Any, Any],
        timeout_s: float = 60.0,
    ) -> Any:
        acknowledged = threading.Event()

        async def run_and_acknowledge() -> Any:
            try:
                return await coroutine
            finally:
                acknowledged.set()

        future = asyncio.run_coroutine_threadsafe(run_and_acknowledge(), self.loop)
        try:
            return future.result(timeout_s)
        except concurrent.futures.TimeoutError:
            future.cancel()
            acknowledged.wait(timeout=1.0)
            raise

    def close(self) -> None:
        _close_loop(self.loop, self.thread, self.runtime)


def build_router(block_size: int, timeout_s: float = 60.0) -> RouterContext:
    from dynamo.llm import KvRouter, KvRouterConfig
    from dynamo.runtime import DistributedRuntime

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    state: dict[str, Any] = {}

    async def boot() -> tuple[Any, Any]:
        runtime = DistributedRuntime(
            loop,
            os.environ.get("DYN_DISCOVERY_BACKEND", "file"),
            os.environ.get("DYN_REQUEST_PLANE", "tcp"),
            event_plane=os.environ.get("DYN_EVENT_PLANE", "zmq"),
        )
        state["runtime"] = runtime
        try:
            endpoint = runtime.endpoint("dynamo.backend.generate")
            router = KvRouter(
                endpoint=endpoint,
                block_size=block_size,
                kv_router_config=KvRouterConfig(
                    use_kv_events=True,
                    router_assume_kv_reuse=False,
                ),
            )
            return runtime, router
        except BaseException:
            state["cleanup_in_boot"] = True
            await _drain_loop(runtime)
            raise

    future = asyncio.run_coroutine_threadsafe(boot(), loop)
    thread.start()
    try:
        runtime, router = future.result(timeout=timeout_s)
    except BaseException as error:
        future.cancel()
        if state.get("cleanup_in_boot"):
            thread.join(timeout=10.0)
            if thread.is_alive():
                raise RuntimeError("router event-loop thread did not stop") from error
            if not loop.is_closed():
                loop.close()
        else:
            _close_loop(loop, thread, state.get("runtime"))
        raise
    return RouterContext(loop, thread, runtime, router)


__all__ = (
    "RouterContext",
    "_close_loop",
    "_drain_loop",
    "build_router",
)
