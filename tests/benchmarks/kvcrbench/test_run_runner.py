# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_run_package_owns_runner_api() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks/kvcrbench/kvcrbench"

    assert importlib.util.find_spec("benchmarks.kvcrbench.kvcrbench.run.runner")
    assert not (package_root / "dynamo_runner.py").exists()


def test_run_package_exports_runner_api() -> None:
    from benchmarks.kvcrbench.kvcrbench import run

    assert run.run_benchmark.__module__.endswith(".run.runner")
    assert run.RunEventLifecycle.__module__.endswith(".run.runner")
    assert run.DynamoRunResult is run.RunResult
