# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path


def test_transfer_package_owns_shared_transfer_modules() -> None:
    from benchmarks.kvcrbench.kvcrbench.transfer import (
        evidence,
        failure_evidence,
        failures,
        observation,
        operations,
        protocol,
        timing,
    )

    assert evidence.TransferEvidence.__module__.endswith(".transfer.evidence")
    assert evidence.parse_probe_records.__module__.endswith(".transfer.evidence")
    assert failures.TransferExecutionFailure.__module__.endswith(".transfer.failures")
    assert failures.failed_transfer_metric.__module__.endswith(".transfer.failures")
    assert failure_evidence.raise_transfer_execution_failure.__module__.endswith(
        ".transfer.failure_evidence"
    )
    assert observation.collect_transfer_observation.__module__.endswith(
        ".transfer.observation"
    )
    assert operations.wait_for_operation.__module__.endswith(".transfer.operations")
    assert timing.TransferTiming.__module__.endswith(".transfer.timing")
    assert protocol.PROBE_PREFIX == "KVCRBENCH_EVENT "


def test_common_router_transfer_shims_remain_compatible() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.common import (
        evidence as common_evidence,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.common import (
        failure_evidence as common_failure_evidence,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.common import (
        operations as common_operations,
    )
    from benchmarks.kvcrbench.kvcrbench.routers.common import (
        transfer_observation as common_observation,
    )
    from benchmarks.kvcrbench.kvcrbench.transfer import (
        evidence,
        failure_evidence,
        observation,
        operations,
        protocol,
    )

    assert common_evidence.TransferEvidence is evidence.TransferEvidence
    assert common_evidence.parse_probe_records is evidence.parse_probe_records
    assert (
        common_failure_evidence.raise_transfer_execution_failure
        is failure_evidence.raise_transfer_execution_failure
    )
    assert (
        common_observation.collect_transfer_observation
        is observation.collect_transfer_observation
    )
    assert common_operations.wait_for_operation is operations.wait_for_operation
    assert protocol.PROBE_PREFIX == "KVCRBENCH_EVENT "


def test_production_code_imports_canonical_transfer_package() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks/kvcrbench/kvcrbench"
    forbidden_modules = {
        "benchmarks.kvcrbench.kvcrbench.routers.common.evidence",
        "benchmarks.kvcrbench.kvcrbench.routers.common.failure_evidence",
        "benchmarks.kvcrbench.kvcrbench.routers.common.operations",
        "benchmarks.kvcrbench.kvcrbench.routers.common.transfer_observation",
        "benchmarks.kvcrbench.kvcrbench.probe_protocol",
        "benchmarks.kvcrbench.kvcrbench.transfer_failure",
        "benchmarks.kvcrbench.kvcrbench.transfer_timing",
    }
    compatibility_shims = {
        package_root / "routers/common/evidence.py",
        package_root / "routers/common/failure_evidence.py",
        package_root / "routers/common/operations.py",
        package_root / "routers/common/transfer_observation.py",
    }

    imports: dict[Path, set[str]] = {}
    for path in package_root.rglob("*.py"):
        if path in compatibility_shims:
            continue
        imported_modules = _imported_modules(ast.parse(path.read_text()))
        forbidden = imported_modules & forbidden_modules
        if forbidden:
            imports[path.relative_to(package_root)] = forbidden

    assert imports == {}


def _imported_modules(tree: ast.AST) -> set[str]:
    return {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
