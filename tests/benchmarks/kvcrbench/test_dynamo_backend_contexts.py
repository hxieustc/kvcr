# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace


def test_dynamo_router_context_builders_return_current_state() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.execution_router import (
        DynamoExecutionRouter,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.legacy_execution import (
        DynamoLegacyExecutionContext,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.lifecycle import (
        DynamoStartupContext,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.preparation import (
        DynamoPreparationContext,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.prepared_execution import (
        DynamoPreparedExecutionContext,
    )

    router = DynamoExecutionRouter.__new__(DynamoExecutionRouter)
    router.config = SimpleNamespace()
    router.benchmark_config = SimpleNamespace()
    router.environment = SimpleNamespace()
    router.resources = []
    router.worker_processes = {0: SimpleNamespace()}
    router.router_worker_ids = {0: 101}
    router.cache_control_worker_ids = {0: 201}
    router.deps = SimpleNamespace()
    router.progress = SimpleNamespace()
    router.verbosity = 2
    router.router = SimpleNamespace()

    startup = router._startup_context()
    assert isinstance(startup, DynamoStartupContext)
    assert startup.config is router.config
    assert startup.environment is router.environment
    assert startup.resources is router.resources
    assert startup.worker_processes is router.worker_processes
    assert startup.router_worker_ids is router.router_worker_ids
    assert startup.cache_control_worker_ids is router.cache_control_worker_ids
    assert startup.deps is router.deps
    assert startup.progress is router.progress
    assert startup.verbosity == 2

    preparation = router._preparation_context()
    assert isinstance(preparation, DynamoPreparationContext)
    assert preparation.config is router.config
    assert preparation.benchmark_config is router.benchmark_config
    assert preparation.router is router.router
    assert preparation.router_worker_ids is router.router_worker_ids
    assert preparation.cache_control_worker_ids is router.cache_control_worker_ids
    assert preparation.deps is router.deps

    prepared_execution = router._prepared_execution_context()
    assert isinstance(prepared_execution, DynamoPreparedExecutionContext)
    assert prepared_execution.config is router.config
    assert prepared_execution.router is router.router
    assert prepared_execution.worker_processes is router.worker_processes
    assert prepared_execution.router_worker_ids is router.router_worker_ids
    assert prepared_execution.deps is router.deps

    legacy_execution = router._legacy_execution_context()
    assert isinstance(legacy_execution, DynamoLegacyExecutionContext)
    assert legacy_execution.config is router.config
    assert legacy_execution.environment is router.environment
    assert legacy_execution.resources is router.resources
    assert legacy_execution.deps is router.deps
    assert legacy_execution.progress is router.progress
    assert legacy_execution.verbosity == 2


def test_dynamo_router_context_builders_own_context_construction() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvcrbench/kvcrbench/routers/dynamo/execution_router.py"
    )
    tree = ast.parse(router_path.read_text())

    dispatch_checks = {
        "start": ("_startup_context", "DynamoStartupContext"),
        "prepare": ("_preparation_context", "DynamoPreparationContext"),
        "validate_prepared_batch": (
            "_preparation_context",
            "DynamoPreparationContext",
        ),
        "_execute_prepared": (
            "_prepared_execution_context",
            "DynamoPreparedExecutionContext",
        ),
        "_execute_legacy": (
            "_legacy_execution_context",
            "DynamoLegacyExecutionContext",
        ),
    }
    for function_name, (builder_name, context_name) in dispatch_checks.items():
        function = _find_function(tree, function_name)
        names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
        direct_call_attrs = _direct_call_attrs(function)

        assert builder_name in direct_call_attrs
        assert context_name not in names

    builder_checks = {
        "_startup_context": "DynamoStartupContext",
        "_preparation_context": "DynamoPreparationContext",
        "_prepared_execution_context": "DynamoPreparedExecutionContext",
        "_legacy_execution_context": "DynamoLegacyExecutionContext",
    }
    for builder_name, context_name in builder_checks.items():
        builder = _find_function(tree, builder_name)
        names = {node.id for node in ast.walk(builder) if isinstance(node, ast.Name)}
        assert context_name in names


def _direct_call_attrs(function: ast.FunctionDef) -> set[str]:
    return {
        node.func.attr
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")
