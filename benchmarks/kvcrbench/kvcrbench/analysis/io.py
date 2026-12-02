# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from pathlib import Path

from benchmarks.kvcrbench.kvcrbench.analysis import experiments


def load_run_paths(runs_file: str | Path) -> tuple[Path, ...]:
    return experiments.load_run_paths(runs_file)
