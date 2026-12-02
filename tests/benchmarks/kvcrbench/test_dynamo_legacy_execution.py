# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.kvcrbench.kvcrbench.routers.common.evidence import TransferEvidence
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.legacy import (
    DynamoLegacyTransferSetup,
)
from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest
from benchmarks.kvcrbench.kvcrbench.transfer.timing import TransferTiming


def _request() -> NormalizedRequest:
    return NormalizedRequest(
        schema_version=1,
        request_id="request-0",
        session_id=None,
        arrival_time_ms=0.0,
        isl=4,
        osl=2,
        logical_hash_ids=("a",),
        prompt_token_ids=(1, 2, 3, 4),
        target_worker_policy="fixed_pair",
        remote_g2_ratio=1.0,
        sampling_seed=7,
        replay_policy="concurrency",
        client_slot=0,
        temperature=0.0,
        ignore_eos=True,
        max_tokens=2,
    )


def test_dynamo_legacy_execution_module_owns_legacy_path() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo import legacy_execution

    assert legacy_execution.DynamoLegacyExecutionContext.__module__.endswith(
        ".routers.dynamo.legacy_execution"
    )
    assert legacy_execution.execute_legacy_dynamo_request.__module__.endswith(
        ".routers.dynamo.legacy_execution"
    )


def test_execute_legacy_dynamo_request_uses_setup_and_returns_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo import legacy_execution
    from benchmarks.kvcrbench.kvcrbench.routers.dynamo.legacy_execution import (
        DynamoLegacyExecutionContext,
        execute_legacy_dynamo_request,
    )

    calls: list[tuple[object, ...]] = []
    router = SimpleNamespace()
    source = SimpleNamespace(log_text=lambda: "source-log")
    target = SimpleNamespace(log_text=lambda: "target-log")
    setup = DynamoLegacyTransferSetup(
        router=router,
        source_worker=source,
        target_worker=target,
        source_worker_id=101,
        target_worker_id=202,
        prompt=[1, 2, 3, 4],
        baseline_output_ids=(5, 6),
        g1_hit_blocks=1,
        local_g2_hit_blocks=0,
    )
    evidence = TransferEvidence(
        request_id="engine-request",
        planned_blocks=1,
        completed_blocks=1,
        transferred_bytes=64,
        checksums_match=True,
        plan={"block_hashes": [11]},
    )

    def prepare_legacy_dynamo_transfer(setup_context):
        calls.append(("prepare", setup_context.request_id, setup_context.verbosity))
        return setup

    def generate(config, current_router, token_ids, worker_id):
        calls.append(("generate", current_router, tuple(token_ids), worker_id))
        return (7, 8), [{"finish_reason": "length"}], (100, 130), 90

    monkeypatch.setattr(
        legacy_execution,
        "prepare_legacy_dynamo_transfer",
        prepare_legacy_dynamo_transfer,
    )
    context = DynamoLegacyExecutionContext(
        config=SimpleNamespace(
            model="model",
            block_size=2,
            control_ports=(23280,),
            checksum="off",
            checksum_sample_blocks=1,
        ),
        environment=SimpleNamespace(),
        deps=SimpleNamespace(
            generate=generate,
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
            validate_transfer_evidence=lambda *args, **kwargs: evidence,
            extract_transfer_timing=lambda records, **kwargs: TransferTiming(
                10,
                100,
                120,
            ),
            failed_transfer_metric=lambda **kwargs: None,
            plan_from_records=lambda records: None,
            decode_token_ids=lambda model, token_ids: f"decoded:{tuple(token_ids)}",
            finish_reason=lambda chunks: "length",
        ),
        resources=[],
        progress=SimpleNamespace(
            milestone=lambda *args, **kwargs: calls.append(("milestone", args, kwargs))
        ),
        verbosity=1,
    )

    result = execute_legacy_dynamo_request(context, _request())

    assert result.request_id == "request-0"
    assert result.source_worker_id == 101
    assert result.target_worker_id == 202
    assert result.prompt_token_ids == (1, 2, 3, 4)
    assert result.prompt_text == "decoded:(1, 2, 3, 4)"
    assert result.baseline_output_ids == (5, 6)
    assert result.remote_output_ids == (7, 8)
    assert result.remote_output_text == "decoded:(7, 8)"
    assert result.finish_reason == "length"
    assert result.completion_latency_ns == 10
    assert result.transfer_start_wall_time_ns == 100
    assert result.transfer_completion_wall_time_ns == 120
    assert result.evidence is evidence
    assert result.cacheable_prompt_blocks == 2
    assert result.g1_hit_blocks == 1
    assert result.local_g2_hit_blocks == 0
    assert ("prepare", "request-0", 1) in calls
    assert ("generate", router, (1, 2, 3, 4), 202) in calls


def test_dynamo_router_legacy_execution_delegates() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvcrbench/kvcrbench/routers/dynamo/execution_router.py"
    )
    function = _find_function(ast.parse(router_path.read_text()), "_execute_legacy")
    names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    direct_call_attrs = {
        node.func.attr
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    assert "execute_legacy_dynamo_request" in names
    assert "_legacy_execution_context" in direct_call_attrs
    assert "DynamoLegacyExecutionContext" not in names
    assert "DynamoLegacySetupContext" not in names
    assert "prepare_legacy_dynamo_transfer" not in names
    assert "collect_transfer_observation" not in names
    assert "raise_transfer_execution_failure" not in names
    assert "generate" not in direct_call_attrs
    assert "wait_for_operation" not in direct_call_attrs
    assert "parse_probe_records" not in direct_call_attrs
    assert "validate_transfer_evidence" not in direct_call_attrs
    assert "extract_transfer_timing" not in direct_call_attrs
    assert "decode_token_ids" not in direct_call_attrs


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")
