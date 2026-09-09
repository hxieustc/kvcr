# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace


def test_dynamo_lifecycle_module_owns_persistent_startup() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import lifecycle

    assert lifecycle.DynamoStartupContext.__module__.endswith(
        ".routers.dynamo.lifecycle"
    )
    assert lifecycle.start_persistent_dynamo_router.__module__.endswith(
        ".routers.dynamo.lifecycle"
    )
    assert lifecycle.is_persistent_dynamo_router_healthy.__module__.endswith(
        ".routers.dynamo.lifecycle"
    )
    assert lifecycle.close_persistent_dynamo_router.__module__.endswith(
        ".routers.dynamo.lifecycle"
    )


def test_dynamo_persistent_startup_populates_runtime_state() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo.lifecycle import (
        DynamoStartupContext,
        start_persistent_dynamo_router,
    )

    calls: list[tuple[object, ...]] = []
    resources: list[object] = []
    worker_processes: dict[int, object] = {}
    router_worker_ids: dict[int, int] = {}
    cache_control_worker_ids: dict[int, int] = {}
    runtime_ids = (101, 202)
    control_ids = (301, 402)
    config = SimpleNamespace(block_size=16, gpu_indices=(0, 1))
    environment = SimpleNamespace(start=lambda: calls.append(("environment",)))
    router = SimpleNamespace()

    def start_worker(config, worker_id, label, *, verbose=False):
        calls.append(("worker", worker_id, label, verbose))
        return SimpleNamespace(label=label)

    def build_router(block_size):
        calls.append(("router", block_size))
        return router

    context = DynamoStartupContext(
        config=config,
        environment=environment,
        resources=resources,
        worker_processes=worker_processes,
        router_worker_ids=router_worker_ids,
        cache_control_worker_ids=cache_control_worker_ids,
        deps=SimpleNamespace(
            build_router=build_router,
            worker_ids=lambda current_router: set(),
            start_worker=start_worker,
            wait_for_worker_ids=lambda current_router, count, workers: set(
                runtime_ids[:count]
            ),
            wait_for_endpoint_instance_ids=(
                lambda current_router, endpoint, count, workers: set(
                    control_ids[:count]
                )
            ),
        ),
        progress=SimpleNamespace(
            milestone=lambda *args, **kwargs: calls.append(("milestone", args, kwargs))
        ),
        verbosity=1,
    )

    assert start_persistent_dynamo_router(context) is router
    assert resources == [
        environment,
        router,
        worker_processes[0],
        worker_processes[1],
    ]
    assert router_worker_ids == {0: 101, 1: 202}
    assert cache_control_worker_ids == {0: 301, 1: 402}
    assert calls[:4] == [
        ("environment",),
        ("router", 16),
        ("worker", 0, "worker-0", True),
        (
            "milestone",
            ("worker-startup", "worker 0 ready"),
            {"worker_id": 0},
        ),
    ]


def test_dynamo_lifecycle_health_checks_workers_and_router_registry() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo.lifecycle import (
        is_persistent_dynamo_router_healthy,
    )

    router = SimpleNamespace()
    worker_processes = {
        0: SimpleNamespace(process=SimpleNamespace(poll=lambda: None)),
        1: SimpleNamespace(process=SimpleNamespace(poll=lambda: None)),
    }
    router_worker_ids = {0: 101, 1: 202}
    deps = SimpleNamespace(worker_ids=lambda current_router: {101, 202, 303})

    assert is_persistent_dynamo_router_healthy(
        started=True,
        start_failed=False,
        closed=False,
        router=router,
        worker_processes=worker_processes,
        router_worker_ids=router_worker_ids,
        deps=deps,
    )
    assert not is_persistent_dynamo_router_healthy(
        started=True,
        start_failed=False,
        closed=False,
        router=router,
        worker_processes=worker_processes,
        router_worker_ids={0: 101, 1: 404},
        deps=deps,
    )
    assert not is_persistent_dynamo_router_healthy(
        started=True,
        start_failed=False,
        closed=False,
        router=router,
        worker_processes={
            0: SimpleNamespace(process=SimpleNamespace(poll=lambda: 1)),
        },
        router_worker_ids={0: 101},
        deps=deps,
    )


def test_dynamo_lifecycle_close_clears_state_after_cleanup_failure() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo.lifecycle import (
        close_persistent_dynamo_router,
    )

    resources = [object()]
    worker_processes = {0: object()}
    router_worker_ids = {0: 101}
    cache_control_worker_ids = {0: 201}
    cleanup_error = RuntimeError("cleanup failed")

    try:
        close_persistent_dynamo_router(
            resources=resources,
            worker_processes=worker_processes,
            router_worker_ids=router_worker_ids,
            cache_control_worker_ids=cache_control_worker_ids,
            close_all=lambda current_resources: (_ for _ in ()).throw(cleanup_error),
        )
    except RuntimeError as error:
        assert error is cleanup_error
    else:
        raise AssertionError("cleanup error was not raised")

    assert worker_processes == {}
    assert router_worker_ids == {}
    assert cache_control_worker_ids == {}


def test_dynamo_router_start_delegates_persistent_lifecycle() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvccbench/kvccbench/routers/dynamo/execution_router.py"
    )
    function = _find_function(ast.parse(router_path.read_text()), "start")
    names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    direct_calls = {
        node.func.attr
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    assert "start_persistent_dynamo_router" in names
    assert "_startup_context" in direct_calls
    assert "DynamoStartupContext" not in names
    assert "build_router" not in direct_calls
    assert "start_worker" not in direct_calls
    assert "wait_for_worker_ids" not in direct_calls
    assert "wait_for_endpoint_instance_ids" not in direct_calls


def test_dynamo_router_health_and_close_delegate_lifecycle() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvccbench/kvccbench/routers/dynamo/execution_router.py"
    )
    tree = ast.parse(router_path.read_text())

    health = _find_function(tree, "is_healthy")
    health_names = {node.id for node in ast.walk(health) if isinstance(node, ast.Name)}
    health_direct_calls = {
        node.func.attr
        for node in ast.walk(health)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "is_persistent_dynamo_router_healthy" in health_names
    assert "worker_ids" not in health_direct_calls
    assert "poll" not in health_direct_calls

    close = _find_function(tree, "close")
    close_names = {node.id for node in ast.walk(close) if isinstance(node, ast.Name)}
    close_direct_calls = {
        node.func.attr
        for node in ast.walk(close)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "close_persistent_dynamo_router" in close_names
    assert "close_all" not in close_direct_calls


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")
