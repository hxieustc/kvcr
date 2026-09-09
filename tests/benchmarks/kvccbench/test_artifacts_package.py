# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from pathlib import Path


def test_artifacts_package_owns_paths_results_and_run_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.artifacts import paths, results, run

    assert paths.RunArtifacts.__module__.endswith(".artifacts.paths")
    assert paths.build_manifest.__module__.endswith(".artifacts.paths")
    assert results.finalize_result_artifacts.__module__.endswith(".artifacts.results")
    assert run.write_run_metadata.__module__.endswith(".artifacts.run")
    assert run.CloseErrorCapture.__module__.endswith(".artifacts.run")


def test_artifacts_package_reexports_stable_public_api() -> None:
    from benchmarks.kvccbench.kvccbench.artifacts import (
        RunArtifacts,
        build_manifest,
        finalize_result_artifacts,
        paths,
        results,
    )

    assert RunArtifacts is paths.RunArtifacts
    assert build_manifest is paths.build_manifest
    assert finalize_result_artifacts is results.finalize_result_artifacts


def test_production_code_imports_canonical_artifact_package() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks" / "kvccbench" / "kvccbench"
    forbidden = (
        "benchmarks.kvccbench.kvccbench.result_artifacts",
        "benchmarks.kvccbench.kvccbench.run.artifacts",
    )

    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for module in forbidden:
            if module in text:
                offenders.append(f"{path.relative_to(package_root)} imports {module}")

    assert offenders == []
