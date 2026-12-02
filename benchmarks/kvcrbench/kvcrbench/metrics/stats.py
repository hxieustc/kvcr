# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import fmean
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from benchmarks.kvcrbench.kvcrbench.artifacts.events import EventRecord


def duration_ns(start: EventRecord, end: EventRecord) -> int | None:
    if (start.process_id, start.clock_id) != (end.process_id, end.clock_id):
        return None
    value = end.ts_ns - start.ts_ns
    return value if value >= 0 else None


def distribution_stats(values: Sequence[int | float]) -> dict[str, int | float | None]:
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) for value in ordered):
        raise ValueError("distribution values must be finite")
    if not ordered:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p90": None,
            "p99": None,
        }
    return {
        "count": len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": fmean(ordered),
        "p50": _percentile(ordered, 0.50),
        "p90": _percentile(ordered, 0.90),
        "p99": _percentile(ordered, 0.99),
    }


def metric_distribution(
    values: Sequence[int | float], scale: float = 1.0
) -> dict[str, int | float | None]:
    stats = distribution_stats([value / scale for value in values])
    return {
        "count": stats["count"],
        "avg": stats["mean"],
        "p50": stats["p50"],
        "p90": stats["p90"],
        "p99": stats["p99"],
    }


def hit_rate(hit_blocks: int, cacheable_prompt_blocks: int) -> float | None:
    if cacheable_prompt_blocks <= 0:
        return None
    return hit_blocks / cacheable_prompt_blocks


def cache_hit_metrics(
    hit_blocks: int, cacheable_prompt_blocks: int
) -> dict[str, int | float | None]:
    return {
        "hit_blocks": hit_blocks,
        "hit_rate": hit_rate(hit_blocks, cacheable_prompt_blocks),
    }


def _percentile(ordered: Sequence[float], quantile: float) -> float:
    rank = (len(ordered) - 1) * quantile
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
