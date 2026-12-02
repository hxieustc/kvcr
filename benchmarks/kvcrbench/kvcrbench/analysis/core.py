# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from pathlib import Path

from benchmarks.kvcrbench.kvcrbench.analysis import assignment, experiments


def analyze_runs(
    runs_file: str | Path,
    output_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict[str, object]:
    return experiments.analyze_runs(runs_file, output_dir, dry_run=dry_run)


def analyze_assignment_runs(
    run_dirs: object,
    output_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict[str, object]:
    return assignment.analyze_assignment_runs(run_dirs, output_dir, dry_run=dry_run)
