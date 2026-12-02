# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.kvcrbench.kvcrbench.analysis import experiments


def reduction_percent(baseline: float, tested: float) -> float:
    return experiments.reduction_percent(baseline, tested)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    return experiments.pearson(xs, ys)


def average_ranks(values: Sequence[float]) -> list[float]:
    return experiments.average_ranks(values)


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    return experiments.spearman(xs, ys)
