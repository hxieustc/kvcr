# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from pathlib import Path


def test_kvcrbench_package_matches_target_shape() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks" / "kvcrbench" / "kvcrbench"

    expected_dirs = {
        "analysis",
        "artifacts",
        "commands",
        "config",
        "metrics",
        "reporting",
        "routers",
        "run",
        "transfer",
        "worker",
    }
    implementation_files = {
        path.name
        for path in package_root.iterdir()
        if path.is_file() and path.suffix == ".py"
    }

    assert expected_dirs <= {
        path.name for path in package_root.iterdir() if path.is_dir()
    }
    assert implementation_files <= {
        "__init__.py",
        "__main__.py",
        "cli.py",
        "sitecustomize.py",
        "worker_entrypoint.py",
    }
