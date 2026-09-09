# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path


def test_worker_package_owns_entrypoint_and_logging_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.worker import entrypoint, logging

    assert entrypoint.install_benchmark_probes.__module__.endswith(".worker.entrypoint")
    assert entrypoint.ObservableKVCC.__module__.endswith(".worker.entrypoint")
    assert entrypoint.ObservableControlChannel.__module__.endswith(".worker.entrypoint")
    assert logging.WorkerLogCapture.__module__.endswith(".worker.logging")
    assert logging.start_logged_process.__module__.endswith(".worker.logging")


def test_worker_entrypoint_script_remains_as_executable_shim() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench"

    assert (package_root / "worker_entrypoint.py").is_file()
    assert not (package_root / "worker_logging.py").exists()


def test_production_code_imports_canonical_worker_package() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench"
    forbidden_modules = {
        "benchmarks.kvccbench.kvccbench.worker_entrypoint",
        "benchmarks.kvccbench.kvccbench.worker_logging",
    }
    compatibility_shims = {
        package_root / "worker_entrypoint.py",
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
