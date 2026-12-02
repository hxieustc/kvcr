# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Mapping

from benchmarks.kvcrbench.kvcrbench.analysis import experiments


def render_compact_table(result: Mapping[str, object]) -> str:
    return experiments.render_compact_table(result)
