# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.kvcrbench.kvcrbench.routers.common.errors import HarnessFailure
from benchmarks.kvcrbench.kvcrbench.run.scenario import (
    ScenarioRequest,
    ScheduledRequest,
)


def _scenario(remote_blocks: int = 2) -> ScenarioRequest:
    return ScenarioRequest(
        schema_version=1,
        request_id="request-0",
        session_id=None,
        arrival_time_ms=0.0,
        isl=16,
        osl=2,
        logical_hash_ids=("a", "b"),
        prompt_token_ids=tuple(range(16)),
        target_worker_policy="fixed_pair",
        remote_g2_ratio=0.5,
        sampling_seed=5,
        replay_policy="concurrency",
        client_slot=0,
        temperature=0.0,
        ignore_eos=True,
        max_tokens=2,
        schedule=ScheduledRequest(
            request_index=0,
            phase="measured",
            source_worker_id=0,
            target_worker_id=1,
            remote_block_count=remote_blocks,
        ),
    )


def test_dynamo_preparation_module_owns_prepared_request_workflow() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo import preparation

    assert preparation.DynamoPreparationContext.__module__.endswith(
        ".routers.dynamo.preparation"
    )
    assert preparation.prepare_dynamo_request.__module__.endswith(
        ".routers.dynamo.preparation"
    )
    assert preparation.validate_dynamo_prepared_batch.__module__.endswith(
        ".routers.dynamo.preparation"
    )


def test_prepare_dynamo_request_shapes_cache_and_builds_prepared_request() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.preparation import (
        DynamoPreparationContext,
        prepare_dynamo_request,
    )

    calls: list[tuple[object, ...]] = []
    router = SimpleNamespace()
    request = _scenario()
    config = SimpleNamespace(
        model="model",
        block_size=4,
        num_gpu_blocks=12,
        control_ports=(23280, 23281),
    )
    benchmark_config = SimpleNamespace(
        workload=SimpleNamespace(cacheable_prompt_blocks=3)
    )

    def generate(config, router, token_ids, worker_id, *, seed=0, extra_args=None):
        calls.append(("generate", tuple(token_ids), worker_id, seed, extra_args))
        return (90, 91), [], (), 0

    deps = SimpleNamespace(
        generate=generate,
        clear_worker_cache=lambda router, worker_id: calls.append(("clear", worker_id)),
        eviction_variant_count=lambda **kwargs: 2,
        eviction_prompt_token_ids=lambda token_ids, variant: (
            variant + 100,
            *token_ids[1:],
        ),
        wait_for_host_only=lambda router, token_ids, worker_id: {
            "host_pinned_extension_blocks": 2,
        },
        overlap_scores=lambda router, token_ids: "scores",
        worker_overlap=lambda scores, worker_id: {
            "device_blocks": 0,
            "host_pinned_extension_blocks": 0,
        },
        compute_router_block_hashes=lambda token_ids, block_size: (11, 12, 13),
        decode_token_ids=lambda model, token_ids: f"decoded:{tuple(token_ids)}",
    )

    prepared = prepare_dynamo_request(
        DynamoPreparationContext(
            config=config,
            benchmark_config=benchmark_config,
            router=router,
            router_worker_ids={0: 101, 1: 202},
            cache_control_worker_ids={0: 301, 1: 302},
            deps=deps,
        ),
        request,
    )

    assert prepared.request_id == "request-0"
    assert prepared.baseline_output_ids == (90, 91)
    assert prepared.full_block_hashes == (11, 12, 13)
    assert prepared.remote_block_hashes == (11, 12)
    assert prepared.source_control_endpoint == "tcp://127.0.0.1:23280"
    assert ("clear", 301) in calls
    assert (
        "generate",
        tuple(range(8)),
        101,
        5,
        None,
    ) in calls


def test_validate_dynamo_prepared_batch_fails_on_lost_source_chain() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.preparation import (
        DynamoPreparationContext,
        prepare_dynamo_request,
        validate_dynamo_prepared_batch,
    )

    router = SimpleNamespace()
    request = _scenario()
    config = SimpleNamespace(
        model="model",
        block_size=4,
        num_gpu_blocks=12,
        control_ports=(23280, 23281),
    )
    benchmark_config = SimpleNamespace(
        workload=SimpleNamespace(cacheable_prompt_blocks=3)
    )
    source_is_lost = False

    def worker_overlap(scores, worker_id):
        if worker_id == 101:
            return {
                "device_blocks": 0,
                "host_pinned_extension_blocks": 1 if source_is_lost else 2,
            }
        return {"device_blocks": 0, "host_pinned_extension_blocks": 0}

    deps = SimpleNamespace(
        generate=lambda *args, **kwargs: ((90, 91), [], (), 0),
        clear_worker_cache=lambda *args, **kwargs: None,
        eviction_variant_count=lambda **kwargs: 0,
        eviction_prompt_token_ids=lambda token_ids, variant: token_ids,
        wait_for_host_only=lambda *args, **kwargs: {
            "host_pinned_extension_blocks": 2,
        },
        overlap_scores=lambda *args, **kwargs: "scores",
        worker_overlap=worker_overlap,
        compute_router_block_hashes=lambda token_ids, block_size: (11, 12, 13),
        decode_token_ids=lambda model, token_ids: "decoded",
    )
    context = DynamoPreparationContext(
        config=config,
        benchmark_config=benchmark_config,
        router=router,
        router_worker_ids={0: 101, 1: 202},
        cache_control_worker_ids={0: 301, 1: 302},
        deps=deps,
    )
    prepared = prepare_dynamo_request(context, request)

    validate_dynamo_prepared_batch(context, (prepared,))
    source_is_lost = True
    with pytest.raises(HarnessFailure, match="source host-only chain was lost"):
        validate_dynamo_prepared_batch(context, (prepared,))


def test_dynamo_router_preparation_methods_delegate() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvcrbench/kvcrbench/routers/dynamo/execution_router.py"
    )
    tree = ast.parse(router_path.read_text())

    prepare = _find_function(tree, "prepare")
    prepare_names = {
        node.id for node in ast.walk(prepare) if isinstance(node, ast.Name)
    }
    prepare_direct_calls = _direct_call_attrs(prepare)
    assert "prepare_dynamo_request" in prepare_names
    assert "_preparation_context" in prepare_direct_calls
    assert "DynamoPreparationContext" not in prepare_names
    assert "generate" not in prepare_direct_calls
    assert "clear_worker_cache" not in prepare_direct_calls
    assert "compute_router_block_hashes" not in prepare_direct_calls

    validate = _find_function(tree, "validate_prepared_batch")
    validate_names = {
        node.id for node in ast.walk(validate) if isinstance(node, ast.Name)
    }
    validate_direct_calls = _direct_call_attrs(validate)
    assert "validate_dynamo_prepared_batch" in validate_names
    assert "_preparation_context" in validate_direct_calls
    assert "DynamoPreparationContext" not in validate_names
    assert "overlap_scores" not in validate_direct_calls
    assert "worker_overlap" not in validate_direct_calls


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
