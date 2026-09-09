# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace


def test_dynamo_legacy_module_owns_one_shot_setup() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import legacy

    assert legacy.DynamoLegacySetupContext.__module__.endswith(".routers.dynamo.legacy")
    assert legacy.DynamoLegacyTransferSetup.__module__.endswith(
        ".routers.dynamo.legacy"
    )
    assert legacy.prepare_legacy_dynamo_transfer.__module__.endswith(
        ".routers.dynamo.legacy"
    )


def test_prepare_legacy_dynamo_transfer_returns_setup_state() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo.legacy import (
        DynamoLegacySetupContext,
        prepare_legacy_dynamo_transfer,
    )

    calls: list[tuple[object, ...]] = []
    resources: list[object] = []
    config = SimpleNamespace(model="model", block_size=16)
    environment = SimpleNamespace(start=lambda: calls.append(("environment",)))
    router = SimpleNamespace()
    source = SimpleNamespace(label="source")
    target = SimpleNamespace(label="target")
    prompt = [1, 2, 3]
    baseline = (7, 8)

    def start_worker(config, worker_index, label, *, verbose=False):
        calls.append(("worker", worker_index, label, verbose))
        return source if worker_index == 0 else target

    def build_router(block_size):
        calls.append(("router", block_size))
        return router

    deps = SimpleNamespace(
        build_router=build_router,
        worker_ids=lambda current_router: set(),
        start_worker=start_worker,
        wait_for_worker_ids=lambda current_router, count, workers: (
            {101} if count == 1 else {101, 202}
        ),
        tokenize_fill_prompts=lambda model: (prompt,),
        generate=lambda config, router, candidate, worker_id: (
            baseline,
            [],
            (),
            0,
        ),
        wait_for_host_only_candidate=lambda current_router, candidates, worker_id: (
            prompt,
            {},
        ),
        overlap_scores=lambda current_router, candidate: {
            "workers": [
                {
                    "worker_id": 101,
                    "device_blocks": 0,
                    "host_pinned_extension_blocks": 3,
                },
                {
                    "worker_id": 202,
                    "device_blocks": 0,
                    "host_pinned_extension_blocks": 0,
                },
            ]
        },
        worker_overlap=lambda scores, worker_id: next(
            row for row in scores["workers"] if row["worker_id"] == worker_id
        ),
        target_cache_hit_blocks=lambda row: (
            row["device_blocks"],
            row["host_pinned_extension_blocks"],
        ),
    )
    progress = SimpleNamespace(
        milestone=lambda *args, **kwargs: calls.append(("milestone", args, kwargs))
    )

    setup = prepare_legacy_dynamo_transfer(
        DynamoLegacySetupContext(
            config=config,
            environment=environment,
            deps=deps,
            resources=resources,
            progress=progress,
            verbosity=1,
            request_id="request",
        )
    )

    assert setup.router is router
    assert setup.source_worker is source
    assert setup.target_worker is target
    assert setup.source_worker_id == 101
    assert setup.target_worker_id == 202
    assert setup.prompt == prompt
    assert setup.baseline_output_ids == baseline
    assert setup.g1_hit_blocks == 0
    assert setup.local_g2_hit_blocks == 0
    assert resources == [environment, router, source, target]
    assert ("worker", 0, "A", True) in calls
    assert ("worker", 1, "B", True) in calls


def test_dynamo_legacy_execution_module_delegates_setup() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvccbench/kvccbench/routers/dynamo/legacy_execution.py"
    )
    function = _find_function(
        ast.parse(router_path.read_text()),
        "execute_legacy_dynamo_request",
    )
    names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    direct_calls = {
        node.func.attr
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    assert "DynamoLegacySetupContext" in names
    assert "prepare_legacy_dynamo_transfer" in names
    assert "build_router" not in direct_calls
    assert "start_worker" not in direct_calls
    assert "wait_for_worker_ids" not in direct_calls
    assert "wait_for_host_only_candidate" not in direct_calls
    assert "worker_overlap" not in direct_calls


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")
