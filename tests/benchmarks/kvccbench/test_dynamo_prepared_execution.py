# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from benchmarks.kvccbench.kvccbench.routers.common.evidence import TransferEvidence
from benchmarks.kvccbench.kvccbench.run.execution import PreparedRequest
from benchmarks.kvccbench.kvccbench.run.scenario import (
    ScenarioRequest,
    ScheduledRequest,
)
from benchmarks.kvccbench.kvccbench.transfer.timing import TransferTiming


def _scenario() -> ScenarioRequest:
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
        sampling_seed=7,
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
            remote_block_count=2,
        ),
    )


def _prepared() -> PreparedRequest:
    scenario = _scenario()
    return PreparedRequest(
        scenario=scenario,
        prompt_token_ids=scenario.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=(1, 2),
        baseline_output_text="baseline",
        full_block_hashes=(11, 12, 13),
        remote_block_hashes=(11, 12),
        source_control_endpoint="tcp://source",
        preparation_latency_ns=99,
    )


def test_dynamo_prepared_execution_module_owns_prepared_path() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import prepared_execution

    assert prepared_execution.DynamoPreparedExecutionContext.__module__.endswith(
        ".routers.dynamo.prepared_execution"
    )
    assert prepared_execution.execute_prepared_dynamo_request.__module__.endswith(
        ".routers.dynamo.prepared_execution"
    )


def test_execute_prepared_dynamo_request_builds_plan_and_result() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo.prepared_execution import (
        DynamoPreparedExecutionContext,
        execute_prepared_dynamo_request,
    )

    prepared = _prepared()
    router = SimpleNamespace()
    source = SimpleNamespace(log_text=lambda: "source")
    target = SimpleNamespace(log_text=lambda: "target")
    evidence = TransferEvidence(
        "engine-request",
        planned_blocks=2,
        completed_blocks=2,
        transferred_bytes=64,
        checksums_match=True,
        plan={"block_hashes": [11, 12]},
    )
    generate_calls: list[tuple[object, ...]] = []
    validate_calls: list[dict[str, object]] = []

    def generate(config, router, token_ids, worker_id, *, extra_args=None, seed=0):
        generate_calls.append((tuple(token_ids), worker_id, extra_args, seed))
        return (7, 8), [{"finish_reason": "length"}], (100, 130), 90

    def wait_for_router_plan(worker, **kwargs):
        return {
            "source_control_endpoint": kwargs["source_endpoint"],
            "block_hashes": [11, 12],
            "target_cached_prefix_blocks": 0,
        }

    def validate_transfer_evidence(*args: object, **kwargs: object):
        validate_calls.append(kwargs)
        return evidence

    deps = SimpleNamespace(
        overlap_scores=lambda router, token_ids: "scores",
        worker_overlap=lambda scores, worker_id: {
            "device_blocks": 0,
            "host_pinned_extension_blocks": 0,
        },
        target_cache_hit_blocks=lambda row: (0, 0),
        generate=generate,
        wait_for_router_plan=wait_for_router_plan,
        wait_for_operation=lambda *args, **kwargs: [
            {
                "operation": "deliver",
                "request_id": "engine-request",
                "ts_ns": 10,
                "wall_time_ns": 100,
            },
            {
                "operation": "poll_completed",
                "ts_ns": 20,
                "wall_time_ns": 120,
            },
        ],
        parse_probe_records=lambda text: [],
        validate_transfer_evidence=validate_transfer_evidence,
        extract_transfer_timing=lambda records, **kwargs: TransferTiming(10, 100, 120),
        decode_token_ids=lambda model, token_ids: f"decoded:{tuple(token_ids)}",
        finish_reason=lambda chunks: "length",
    )

    result = execute_prepared_dynamo_request(
        DynamoPreparedExecutionContext(
            config=SimpleNamespace(
                model="model",
                checksum="sample",
                checksum_sample_blocks=2,
            ),
            router=router,
            worker_processes={0: source, 1: target},
            router_worker_ids={0: 101, 1: 202},
            deps=deps,
        ),
        prepared,
    )

    assert result.request_id == "request-0"
    assert result.remote_output_ids == (7, 8)
    assert result.remote_output_text == "decoded:(7, 8)"
    assert result.finish_reason == "length"
    assert result.evidence is evidence
    assert result.completion_latency_ns == 10
    assert result.prepared is prepared
    assert generate_calls == [
        (
            tuple(range(16)),
            202,
            {
                "kvccbench_request_id": "request-0",
                "kv_transfer_params": {
                    "router_hint": {
                        "source_control_endpoint": "tcp://source",
                        "block_hashes": [11, 12],
                        "target_cached_prefix_blocks": 0,
                    }
                },
            },
            7,
        )
    ]
    assert validate_calls[-1]["checksum"] == "sample"
    assert validate_calls[-1]["checksum_sample_blocks"] == 2


def test_dynamo_router_prepared_execution_delegates() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvccbench/kvccbench/routers/dynamo/execution_router.py"
    )
    function = _find_function(ast.parse(router_path.read_text()), "_execute_prepared")
    names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    direct_calls = {
        node.func.attr
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    assert "execute_prepared_dynamo_request" in names
    assert "_prepared_execution_context" in direct_calls
    assert "DynamoPreparedExecutionContext" not in names
    assert "generate" not in direct_calls
    assert "wait_for_router_plan" not in direct_calls
    assert "target_cache_hit_blocks" not in direct_calls
    assert "collect_transfer_observation" not in names


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")
