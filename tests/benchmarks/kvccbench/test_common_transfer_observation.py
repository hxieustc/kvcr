# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from benchmarks.kvccbench.kvccbench.routers.common.evidence import TransferEvidence
from benchmarks.kvccbench.kvccbench.transfer.timing import TransferTiming


def test_transfer_observation_helper_collects_evidence_and_timing() -> None:
    from benchmarks.kvccbench.kvccbench.routers.common.transfer_observation import (
        collect_transfer_observation,
    )

    source = SimpleNamespace(log_text=lambda: "source-log")
    target = SimpleNamespace(log_text=lambda: "target-log")
    target_records: list[dict[str, object]] = [
        {"operation": "deliver", "request_id": "engine-request"}
    ]
    source_records: list[dict[str, object]] = [{"operation": "source_checksum"}]
    evidence = TransferEvidence(
        request_id="engine-request",
        planned_blocks=2,
        completed_blocks=2,
        transferred_bytes=16,
        checksums_match=True,
        plan={"block_hashes": [1, 2]},
    )
    calls: list[tuple[str, object]] = []

    def wait_for_operation(
        *args: object,
        **kwargs: object,
    ) -> list[dict[str, object]]:
        calls.append(("wait", (args, kwargs)))
        return target_records

    def validate_transfer_evidence(*args: object, **kwargs: object):
        calls.append(("validate", (args, kwargs)))
        return evidence

    def extract_transfer_timing(
        records: list[dict[str, object]],
        **kwargs: object,
    ) -> TransferTiming:
        calls.append(("timing", (records, kwargs)))
        return TransferTiming(5, 10, 15)

    observation = collect_transfer_observation(
        source_worker=source,
        target_worker=target,
        source_worker_id=0,
        target_worker_id=1,
        source_endpoint="tcp://source",
        expected_plan={"block_hashes": [1, 2]},
        wait_for_operation=wait_for_operation,
        parse_probe_records=lambda text: (
            source_records if text == "source-log" else []
        ),
        validate_transfer_evidence=validate_transfer_evidence,
        extract_transfer_timing=extract_transfer_timing,
        use_evidence_request_id_for_timing=True,
        checksum="sample",
        checksum_sample_blocks=2,
    )

    assert observation.evidence is evidence
    assert observation.target_records == target_records
    assert observation.completion_latency_ns == 5
    assert observation.transfer_start_wall_time_ns == 10
    assert observation.transfer_completion_wall_time_ns == 15
    assert calls[0] == (
        "wait",
        ((target, "poll_completed"), {"expected_plan": {"block_hashes": [1, 2]}}),
    )
    assert calls[1] == (
        "validate",
        (
            (source_records, target_records),
            {
                "source_worker_id": 0,
                "target_worker_id": 1,
                "source_endpoint": "tcp://source",
                "expected_plan": {"block_hashes": [1, 2]},
                "checksum": "sample",
                "checksum_sample_blocks": 2,
            },
        ),
    )
    assert calls[2] == (
        "timing",
        (target_records, {"request_id": "engine-request"}),
    )


def test_transfer_observation_helper_omits_optional_kwargs() -> None:
    from benchmarks.kvccbench.kvccbench.routers.common.transfer_observation import (
        collect_transfer_observation,
    )

    source = SimpleNamespace(log_text=lambda: "source")
    target = SimpleNamespace(log_text=lambda: "target")
    calls: list[tuple[str, dict[str, object]]] = []

    def wait_for_operation(*args: object, **kwargs: object) -> list[dict[str, object]]:
        calls.append(("wait", kwargs))
        return []

    def extract_transfer_timing(
        records: list[dict[str, object]],
        **kwargs: object,
    ) -> TransferTiming:
        calls.append(("timing", kwargs))
        return TransferTiming(None, None, None)

    collect_transfer_observation(
        source_worker=source,
        target_worker=target,
        source_worker_id=10,
        target_worker_id=20,
        source_endpoint="tcp://source",
        expected_plan=None,
        wait_for_operation=wait_for_operation,
        parse_probe_records=lambda text: [],
        validate_transfer_evidence=lambda *args, **kwargs: TransferEvidence(
            "request", 1, 1, 1, True, {"block_hashes": [1]}
        ),
        extract_transfer_timing=extract_transfer_timing,
        use_evidence_request_id_for_timing=False,
    )

    assert calls == [("wait", {}), ("timing", {})]


def test_execution_paths_delegate_transfer_observation_collection() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench"
    checks = (
        (
            package_root / "routers/mockrouter/prepared_execution.py",
            "execute_prepared_request",
        ),
        (
            package_root / "routers/mockrouter/legacy_execution.py",
            "execute_legacy_request",
        ),
        (
            package_root / "routers/dynamo/prepared_execution.py",
            "execute_prepared_dynamo_request",
        ),
        (
            package_root / "routers/dynamo/legacy_execution.py",
            "execute_legacy_dynamo_request",
        ),
    )
    forbidden_attrs = {
        "validate_transfer_evidence",
        "extract_transfer_timing",
    }

    for path, function_name in checks:
        function = _find_function(ast.parse(path.read_text()), function_name)
        direct_call_attrs = {
            node.func.attr
            for node in ast.walk(function)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}

        assert "collect_transfer_observation" in names
        assert direct_call_attrs.isdisjoint(forbidden_attrs)


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")
