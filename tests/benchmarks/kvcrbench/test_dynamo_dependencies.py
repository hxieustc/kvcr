# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path


def test_dynamo_dependencies_module_owns_router_dependency_bundle() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo import (
        dependencies,
        execution_router,
    )

    assert dependencies.DynamoRouterDependencies.__module__.endswith(
        ".routers.dynamo.dependencies"
    )
    assert dependencies.default_dynamo_router_dependencies.__module__.endswith(
        ".routers.dynamo.dependencies"
    )
    assert (
        execution_router.DynamoRouterDependencies
        is dependencies.DynamoRouterDependencies
    )
    assert (
        execution_router.default_dynamo_router_dependencies
        is dependencies.default_dynamo_router_dependencies
    )


def test_dynamo_router_imports_dependencies_from_dependency_module() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvcrbench/kvcrbench/routers/dynamo/execution_router.py"
    )
    imports = _imported_names_by_module(ast.parse(router_path.read_text()))

    assert imports["benchmarks.kvcrbench.kvcrbench.routers.dynamo.dependencies"] >= {
        "DynamoRouterDependencies",
        "default_dynamo_router_dependencies",
    }
    forbidden_modules = {
        "benchmarks.kvcrbench.kvcrbench.routers.common.evidence",
        "benchmarks.kvcrbench.kvcrbench.routers.common.operations",
        "benchmarks.kvcrbench.kvcrbench.routers.common.prompts",
        "benchmarks.kvcrbench.kvcrbench.routers.dynamo.request_ops",
        "benchmarks.kvcrbench.kvcrbench.routers.dynamo.router",
        "benchmarks.kvcrbench.kvcrbench.routers.dynamo.router_ops",
        "benchmarks.kvcrbench.kvcrbench.routers.dynamo.runtime",
        "benchmarks.kvcrbench.kvcrbench.run.raw_io",
        "benchmarks.kvcrbench.kvcrbench.transfer_failure",
        "benchmarks.kvcrbench.kvcrbench.transfer_timing",
    }

    assert forbidden_modules.isdisjoint(imports)


def test_default_dynamo_router_dependencies_wire_production_functions() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.common import (
        evidence,
        operations,
        prompts,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo import (
        dependencies,
        request_ops,
        router,
        router_ops,
        runtime,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.execution import (
        finish_reason,
        target_cache_hit_blocks,
    )
    from benchmarks.kvcrbench.kvcrbench.run.raw_io import decode_token_ids
    from benchmarks.kvcrbench.kvcrbench.transfer.failures import (
        failed_transfer_metric,
        plan_from_records,
    )
    from benchmarks.kvcrbench.kvcrbench.transfer.timing import extract_transfer_timing

    deps = dependencies.default_dynamo_router_dependencies()

    assert deps.environment_cls is runtime.DynamoEnvironment
    assert deps.harness_config_from_benchmark.__self__ is runtime.DynamoHarnessConfig
    assert (
        deps.harness_config_from_benchmark.__func__
        is runtime.DynamoHarnessConfig.from_benchmark.__func__
    )
    assert deps.build_router is router.build_router
    assert deps.worker_ids is router_ops.worker_ids
    assert deps.start_worker is runtime.start_worker
    assert deps.wait_for_worker_ids is request_ops.wait_for_worker_ids
    assert (
        deps.wait_for_endpoint_instance_ids
        is request_ops.wait_for_endpoint_instance_ids
    )
    assert deps.generate is request_ops.generate
    assert deps.clear_worker_cache is router_ops.clear_worker_cache
    assert deps.wait_for_operation is operations.wait_for_operation
    assert deps.parse_probe_records is evidence.parse_probe_records
    assert deps.validate_transfer_evidence is evidence.validate_transfer_evidence
    assert deps.extract_transfer_timing is extract_transfer_timing
    assert deps.tokenize_fill_prompts is prompts.tokenize_fill_prompts
    assert deps.plan_from_records is plan_from_records
    assert deps.failed_transfer_metric is failed_transfer_metric
    assert deps.finish_reason is finish_reason
    assert deps.target_cache_hit_blocks is target_cache_hit_blocks
    assert deps.decode_token_ids is decode_token_ids


def _imported_names_by_module(tree: ast.AST) -> dict[str, set[str]]:
    imports: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.setdefault(node.module, set()).update(
                alias.name for alias in node.names
            )
    return imports
