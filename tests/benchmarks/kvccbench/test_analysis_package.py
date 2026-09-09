# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations


def test_analysis_package_owns_public_entrypoints() -> None:
    from benchmarks.kvccbench.kvccbench.analysis import core, io, rendering, stats

    assert core.analyze_runs.__module__.endswith(".analysis.core")
    assert io.load_run_paths.__module__.endswith(".analysis.io")
    assert rendering.render_compact_table.__module__.endswith(".analysis.rendering")
    assert stats.reduction_percent.__module__.endswith(".analysis.stats")
    assert stats.pearson.__module__.endswith(".analysis.stats")


def test_analysis_package_reexports_stable_public_api() -> None:
    from benchmarks.kvccbench.kvccbench.analysis import (
        analyze_runs,
        core,
        io,
        load_run_paths,
        pearson,
        reduction_percent,
        render_compact_table,
        rendering,
        stats,
    )

    assert analyze_runs is core.analyze_runs
    assert load_run_paths is io.load_run_paths
    assert render_compact_table is rendering.render_compact_table
    assert reduction_percent is stats.reduction_percent
    assert pearson is stats.pearson
