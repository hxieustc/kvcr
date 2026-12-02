# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations


def test_reporting_package_owns_rendering_modules() -> None:
    from benchmarks.kvcrbench.kvcrbench.reporting import (
        cache,
        details,
        startup,
        summary,
        tables,
    )

    assert tables.render_table.__module__.endswith(".reporting.tables")
    assert summary.render_summary.__module__.endswith(".reporting.summary")
    assert cache.derive_cache_capacity.__module__.endswith(".reporting.cache")
    assert startup.render_startup.__module__.endswith(".reporting.startup")
    assert details.render_details.__module__.endswith(".reporting.details")


def test_reporting_package_reexports_stable_public_api() -> None:
    from benchmarks.kvcrbench.kvcrbench.reporting import (
        cache,
        derive_cache_capacity,
        details,
        render_details,
        render_startup,
        render_summary,
        render_table,
        startup,
        summary,
        tables,
    )

    assert render_table is tables.render_table
    assert render_summary is summary.render_summary
    assert derive_cache_capacity is cache.derive_cache_capacity
    assert render_startup is startup.render_startup
    assert render_details is details.render_details
