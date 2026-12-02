# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import tomllib

from benchmarks.kvcrbench.kvcrbench.metrics import distribution_stats

_EXPECTED_REPETITIONS = 3
_RATIO_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ExperimentRun:
    run_dir: Path
    router: str
    worker_count: int
    requested_ratio: float
    summary: dict[str, object]
    requests: tuple[dict[str, object], ...]
    fingerprint: tuple[object, ...]


def reduction_percent(baseline: float, tested: float) -> float:
    if baseline <= 0:
        raise ValueError("TTFT baseline must be positive")
    return (baseline - tested) / baseline * 100.0


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys):
        raise ValueError("correlation inputs must have equal length")
    if len(xs) < 2:
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_delta = [value - x_mean for value in xs]
    y_delta = [value - y_mean for value in ys]
    denominator = math.sqrt(
        sum(value * value for value in x_delta)
        * sum(value * value for value in y_delta)
    )
    if denominator == 0.0:
        return None
    return (
        sum(
            x_value * y_value for x_value, y_value in zip(x_delta, y_delta, strict=True)
        )
        / denominator
    )


def average_ranks(values: Sequence[float]) -> list[float]:
    ranks = [0.0] * len(values)
    ordered = sorted(range(len(values)), key=values.__getitem__)
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and values[ordered[stop]] == values[ordered[start]]:
            stop += 1
        average = (start + 1 + stop) / 2.0
        for index in ordered[start:stop]:
            ranks[index] = average
        start = stop
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys):
        raise ValueError("correlation inputs must have equal length")
    return pearson(average_ranks(xs), average_ranks(ys))


def load_run_paths(runs_file: str | Path) -> tuple[Path, ...]:
    path = Path(runs_file)
    base = path.resolve().parent
    result = []
    seen = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = base / candidate
        candidate = candidate.resolve()
        if candidate in seen:
            raise ValueError(f"duplicate run path at line {line_number}: {candidate}")
        seen.add(candidate)
        result.append(candidate)
    if not result:
        raise ValueError("runs file contains no run directories")
    return tuple(result)


def analyze_runs(
    runs_file: str | Path,
    output_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict[str, object]:
    paths = load_run_paths(runs_file)
    valid = []
    invalid = []
    for path in paths:
        try:
            valid.append(_load_run(path))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            json.JSONDecodeError,
        ) as error:
            invalid.append({"run_dir": str(path), "reason": str(error)})

    valid, incompatible = _select_compatible_runs(valid)
    invalid.extend(incompatible)
    cells, request_rows, warnings = _build_cells(valid)
    ratio_reductions = _ratio_reductions(cells)
    worker_reductions = _worker_reductions(cells)
    correlations = _correlations(cells)
    warnings.extend(_trend_warnings(cells))
    warnings.extend(_remote_cost_warnings(ratio_reductions))
    result: dict[str, object] = {
        "schema_version": 1,
        "valid_run_count": len(valid),
        "invalid_runs": sorted(invalid, key=lambda item: item["run_dir"]),
        "warnings": sorted(set(warnings)),
        "cells": cells,
        "ratio_reductions": ratio_reductions,
        "worker_reductions": worker_reductions,
        "correlations": correlations,
    }
    if not dry_run:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        _atomic_json(output / "experiment_summary.json", result)
        _atomic_csv(output / "experiment_cells.csv", _cell_csv_rows(cells))
        _atomic_csv(output / "experiment_requests.csv", request_rows)
        _atomic_text(output / "analysis.md", _render_markdown(result))
    return result


def render_compact_table(result: Mapping[str, object]) -> str:
    cells = result.get("cells")
    if not isinstance(cells, list) or not cells:
        return "No valid experiment cells."
    headers = ("Router", "Workers", "Ratio", "Runs", "TTFT avg", "TTFT p99")
    rows = [headers]
    for cell in cells:
        assert isinstance(cell, Mapping)
        ttft = _mapping(cell.get("ttft_ms"))
        rows.append(
            (
                str(cell["router"]),
                str(cell["worker_count"]),
                f"{float(cell['requested_ratio']):.2f}",
                str(cell["repetitions"]),
                _format_optional(ttft.get("avg")),
                _format_optional(ttft.get("p99")),
            )
        )
    widths = [max(len(row[index]) for row in rows) for index in range(len(headers))]
    return "\n".join(
        "  ".join(
            value.rjust(widths[index]) if index else value.ljust(widths[index])
            for index, value in enumerate(row)
        )
        for row in rows
    )


def _load_run(run_dir: Path) -> ExperimentRun:
    if not run_dir.is_dir():
        raise ValueError("run directory does not exist")
    config = _read_toml(run_dir / "config.effective.toml")
    summary = _read_json(run_dir / "summary.json")
    transfer_payload = _read_json(run_dir / "transfer_metrics.json")
    requests = _read_request_rows(run_dir / "request_metrics.csv")

    correctness = _mapping(summary.get("correctness"))
    if correctness.get("passed") is not True:
        raise ValueError("correctness verdict is not passed")
    run_config = _mapping(config.get("run"))
    workload = _mapping(config.get("workload"))
    workers = config.get("workers")
    if not isinstance(workers, list) or not workers:
        raise ValueError("worker configuration is missing")
    router = _required_string(run_config, "router")
    worker_count = len(workers)
    requested_ratio = _required_float(workload, "remote_g2_ratio")
    expected_count = _required_int(workload, "num_requests")
    expected_warmups = _required_int(workload, "warmup_requests")
    if len(requests) != expected_count:
        raise ValueError(
            f"expected {expected_count} measured request rows, got {len(requests)}"
        )
    _validate_requests(requests, requested_ratio)
    outcome = _mapping(summary.get("run_outcome"))
    warmups = _mapping(outcome.get("warmups"))
    if (
        _required_int(warmups, "expected") != expected_warmups
        or _required_int(warmups, "completed") != expected_warmups
    ):
        raise ValueError("warmup outcome does not match configuration")
    request_outcome = _mapping(outcome.get("requests"))
    if (
        _required_int(request_outcome, "expected") != expected_count
        or _required_int(request_outcome, "completed") != expected_count
    ):
        raise ValueError("measured request outcome does not match configuration")
    _validate_balance(summary, expected_count)
    remote = _mapping(summary.get("remote_g2"))
    if not math.isclose(
        _required_float(remote, "requested_ratio"),
        requested_ratio,
        abs_tol=_RATIO_TOLERANCE,
    ):
        raise ValueError("summary requested ratio does not match configuration")
    aggregate = transfer_payload.get("aggregate")
    if not _strict_equal(aggregate, summary.get("transfers")):
        raise ValueError("transfer aggregate does not match summary")
    fingerprint = _fingerprint(config, run_dir)
    return ExperimentRun(
        run_dir=run_dir,
        router=router,
        worker_count=worker_count,
        requested_ratio=requested_ratio,
        summary=summary,
        requests=requests,
        fingerprint=fingerprint,
    )


def _fingerprint(
    config: Mapping[str, object],
    run_dir: Path,
) -> tuple[object, ...]:
    model = _mapping(config.get("model"))
    workload = _mapping(config.get("workload"))
    workers = config.get("workers")
    assert isinstance(workers, list)
    gpu_count = sum(
        len(gpus)
        for worker in workers
        if isinstance(worker, Mapping)
        and isinstance((gpus := worker.get("gpus")), list)
    )
    gpu_models: tuple[str, ...] = ()
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        hardware = _mapping(manifest.get("hardware"))
        gpus = hardware.get("gpus")
        if isinstance(gpus, list):
            gpu_models = tuple(
                sorted(
                    {
                        str(gpu.get("name"))
                        for gpu in gpus
                        if isinstance(gpu, Mapping) and gpu.get("name") is not None
                    }
                )
            )
    return (
        model.get("name"),
        model.get("revision"),
        model.get("dtype"),
        model.get("block_size"),
        workload.get("cacheable_prompt_blocks"),
        workload.get("osl"),
        workload.get("concurrency"),
        workload.get("pairing_policy"),
        workload.get("num_requests"),
        workload.get("warmup_requests"),
        gpu_models,
        gpu_count,
    )


def _select_compatible_runs(
    runs: Sequence[ExperimentRun],
) -> tuple[list[ExperimentRun], list[dict[str, str]]]:
    if not runs:
        return [], []
    cohorts: dict[tuple[object, ...], list[ExperimentRun]] = {}
    for run in runs:
        cohorts.setdefault(run.fingerprint[:-1], []).append(run)
    canonical = min(
        cohorts,
        key=lambda key: (-len(cohorts[key]), repr(key)),
    )
    valid = sorted(cohorts[canonical], key=lambda run: str(run.run_dir))
    incompatible = [
        {
            "run_dir": str(run.run_dir),
            "reason": "incompatible experiment fingerprint",
        }
        for fingerprint, cohort in cohorts.items()
        if fingerprint != canonical
        for run in cohort
    ]
    return valid, incompatible


def _build_cells(
    runs: Sequence[ExperimentRun],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    grouped: dict[tuple[str, int, float], list[ExperimentRun]] = {}
    for run in runs:
        grouped.setdefault(
            (run.router, run.worker_count, run.requested_ratio),
            [],
        ).append(run)
    cells = []
    request_rows = []
    warnings = []
    for key, repetitions in sorted(grouped.items()):
        router, worker_count, ratio = key
        repetitions.sort(key=lambda run: str(run.run_dir))
        ttft_by_run = [
            [_row_ns(row, "worker_ttft_ns") / 1_000_000 for row in run.requests]
            for run in repetitions
        ]
        tpot_by_run = [
            [
                value / 1_000_000
                for row in run.requests
                if (value := _optional_float(row, "tpot_ns")) is not None
            ]
            for run in repetitions
        ]
        ttft = _pooled_stats(ttft_by_run)
        tpot = _pooled_stats(tpot_by_run)
        achieved = statistics.fmean(
            _required_float(row, "achieved_remote_ratio")
            for run in repetitions
            for row in run.requests
        )
        repetition_metrics = [
            {
                "run_dir": str(run.run_dir),
                "repetition": repetition,
                "ttft_ms": _simple_stats(ttft_samples),
                "tpot_ms": _simple_stats(tpot_samples),
            }
            for repetition, (run, ttft_samples, tpot_samples) in enumerate(
                zip(
                    repetitions,
                    ttft_by_run,
                    tpot_by_run,
                    strict=True,
                ),
                1,
            )
        ]
        cell = {
            "router": router,
            "worker_count": worker_count,
            "requested_ratio": ratio,
            "achieved_ratio": achieved,
            "repetitions": len(repetitions),
            "request_samples": sum(len(run.requests) for run in repetitions),
            "run_dirs": [str(run.run_dir) for run in repetitions],
            "repetition_metrics": repetition_metrics,
            "ttft_ms": ttft,
            "tpot_ms": tpot,
            "cache_hits": _pooled_cache_hits(repetitions),
            "transfer": {
                "planned_blocks": _summary_sum(
                    repetitions,
                    "transfers",
                    "blocks",
                    "planned",
                ),
                "completed_blocks": _summary_sum(
                    repetitions,
                    "transfers",
                    "blocks",
                    "completed",
                ),
                "transferred_bytes": _summary_sum(
                    repetitions,
                    "transfers",
                    "transferred_bytes",
                ),
            },
            "online_requests_per_second": _summary_mean(
                repetitions,
                "timing",
                "online_requests_per_second",
            ),
            "scenario_requests_per_second": _summary_mean(
                repetitions,
                "timing",
                "scenario_requests_per_second",
            ),
            "worker_assigned_min": _balance_extreme(repetitions, "worker_metrics", min),
            "worker_assigned_max": _balance_extreme(repetitions, "worker_metrics", max),
            "pair_assigned_min": _balance_extreme(repetitions, "pair_metrics", min),
            "pair_assigned_max": _balance_extreme(repetitions, "pair_metrics", max),
            "effective_wall_bandwidth_bytes_per_second": _summary_mean(
                repetitions,
                "transfers",
                "effective_wall_bandwidth_bytes_per_second",
            ),
            "transfer_span_to_ttft": _summary_mean(
                repetitions,
                "metrics",
                "bottleneck_indicators",
                "transfer_span_to_ttft",
            ),
        }
        cells.append(cell)
        if len(repetitions) != _EXPECTED_REPETITIONS:
            warnings.append(
                f"{router}/{worker_count}/{ratio}: expected "
                f"{_EXPECTED_REPETITIONS} repetitions, got {len(repetitions)}"
            )
        for metric_name in ("ttft_ms", "tpot_ms"):
            metric = _mapping(cell[metric_name])
            for statistic_name, value in _mapping(metric.get("repetition_cv")).items():
                if isinstance(value, (int, float)) and value > 0.10:
                    warnings.append(
                        f"{router}/{worker_count}/{ratio}: "
                        f"{metric_name} {statistic_name} CV exceeds 10%"
                    )
        _append_balance_warnings(cell, warnings)
        for repetition, run in enumerate(repetitions, 1):
            for row in run.requests:
                request_rows.append(
                    {
                        "run_dir": str(run.run_dir),
                        "repetition": repetition,
                        "router": router,
                        "worker_count": worker_count,
                        "requested_ratio": ratio,
                        **row,
                    }
                )
    return cells, request_rows, warnings


def _pooled_stats(
    samples_by_repetition: Sequence[Sequence[float]],
) -> dict[str, object]:
    pooled = [value for samples in samples_by_repetition for value in samples]
    pooled_stats = distribution_stats(pooled)
    result: dict[str, object] = {
        "count": pooled_stats["count"],
        "avg": pooled_stats["mean"],
        "p50": pooled_stats["p50"],
        "p90": pooled_stats["p90"],
        "p99": pooled_stats["p99"],
    }
    repetition_values: dict[str, list[float]] = {
        name: [] for name in ("avg", "p50", "p90", "p99")
    }
    for samples in samples_by_repetition:
        stats = distribution_stats(samples)
        for output_name, source_name in (
            ("avg", "mean"),
            ("p50", "p50"),
            ("p90", "p90"),
            ("p99", "p99"),
        ):
            value = stats[source_name]
            if isinstance(value, (int, float)):
                repetition_values[output_name].append(float(value))
    result["repetition_stddev"] = {
        name: statistics.stdev(values) if len(values) >= 2 else None
        for name, values in repetition_values.items()
    }
    result["repetition_cv"] = {
        name: (
            statistics.stdev(values) / statistics.fmean(values)
            if len(values) >= 2 and statistics.fmean(values) != 0
            else None
        )
        for name, values in repetition_values.items()
    }
    return result


def _simple_stats(samples: Sequence[float]) -> dict[str, int | float | None]:
    stats = distribution_stats(samples)
    return {
        "count": stats["count"],
        "avg": stats["mean"],
        "p50": stats["p50"],
        "p90": stats["p90"],
        "p99": stats["p99"],
    }


def _ratio_reductions(
    cells: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    indexed = {
        (cell["router"], cell["worker_count"], cell["requested_ratio"]): cell
        for cell in cells
    }
    result = []
    for cell in cells:
        ratio = float(cell["requested_ratio"])
        if ratio == 0.0:
            continue
        baseline = indexed.get((cell["router"], cell["worker_count"], 0.0))
        if baseline is None:
            continue
        row: dict[str, object] = {
            "router": cell["router"],
            "worker_count": cell["worker_count"],
            "requested_ratio": ratio,
        }
        for statistic_name in ("avg", "p50", "p90", "p99"):
            row[f"ttft_{statistic_name}_percent"] = reduction_percent(
                float(_mapping(baseline["ttft_ms"])[statistic_name]),
                float(_mapping(cell["ttft_ms"])[statistic_name]),
            )
        result.append(row)
    return result


def _worker_reductions(
    cells: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    indexed = {
        (cell["router"], cell["worker_count"], cell["requested_ratio"]): cell
        for cell in cells
    }
    result = []
    for cell in cells:
        workers = int(cell["worker_count"])
        if workers == 2:
            continue
        baseline = indexed.get((cell["router"], 2, cell["requested_ratio"]))
        if baseline is None:
            continue
        row: dict[str, object] = {
            "router": cell["router"],
            "worker_count": workers,
            "requested_ratio": cell["requested_ratio"],
        }
        for statistic_name in ("avg", "p50", "p90", "p99"):
            row[f"ttft_{statistic_name}_percent"] = reduction_percent(
                float(_mapping(baseline["ttft_ms"])[statistic_name]),
                float(_mapping(cell["ttft_ms"])[statistic_name]),
            )
        result.append(row)
    return result


def _correlations(
    cells: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    groups: dict[tuple[object, object], list[Mapping[str, object]]] = {}
    for cell in cells:
        groups.setdefault(
            (cell["router"], cell["worker_count"]),
            [],
        ).append(cell)
    result = []
    for (router, workers), group in sorted(groups.items()):
        group.sort(key=lambda cell: float(cell["requested_ratio"]))
        xs = [float(cell["achieved_ratio"]) for cell in group]
        row: dict[str, object] = {
            "router": router,
            "worker_count": workers,
            "points": len(group),
        }
        for statistic_name in ("avg", "p50", "p90", "p99"):
            ys = [float(_mapping(cell["ttft_ms"])[statistic_name]) for cell in group]
            row[f"ttft_{statistic_name}_pearson"] = pearson(xs, ys)
            row[f"ttft_{statistic_name}_spearman"] = spearman(xs, ys)
        result.append(row)
    return result


def _trend_warnings(cells: Sequence[Mapping[str, object]]) -> list[str]:
    groups: dict[tuple[object, object], list[Mapping[str, object]]] = {}
    for cell in cells:
        groups.setdefault(
            (cell["router"], cell["worker_count"]),
            [],
        ).append(cell)
    warnings = []
    for (router, workers), group in sorted(groups.items()):
        group.sort(key=lambda cell: float(cell["requested_ratio"]))
        ttft = [float(_mapping(cell["ttft_ms"])["avg"]) for cell in group]
        if any(right > left for left, right in zip(ttft, ttft[1:])):
            warnings.append(
                f"{router}/{workers}: TTFT is non-monotonic with remote ratio"
            )
    by_ratio: dict[tuple[object, object], list[Mapping[str, object]]] = {}
    for cell in cells:
        by_ratio.setdefault(
            (cell["router"], cell["requested_ratio"]),
            [],
        ).append(cell)
        transfer_span = cell.get("transfer_span_to_ttft")
        if isinstance(transfer_span, (int, float)) and transfer_span >= 0.8:
            warnings.append(
                f"{cell['router']}/{cell['worker_count']}/"
                f"{cell['requested_ratio']}: transfer span approaches or "
                "exceeds TTFT"
            )
    for (router, ratio), group in sorted(by_ratio.items()):
        group.sort(key=lambda cell: int(cell["worker_count"]))
        bandwidths = [
            cell.get("effective_wall_bandwidth_bytes_per_second") for cell in group
        ]
        for left, right in zip(bandwidths, bandwidths[1:]):
            if (
                isinstance(left, (int, float))
                and isinstance(right, (int, float))
                and left > 0
                and right < left * 0.9
            ):
                warnings.append(
                    f"{router}/{ratio}: transfer bandwidth drops more than "
                    "10% as worker count grows"
                )
                break
    return warnings


def _remote_cost_warnings(
    reductions: Sequence[Mapping[str, object]],
) -> list[str]:
    return [
        f"{row['router']}/{row['worker_count']}/"
        f"{row['requested_ratio']}: remote transfer cost exceeds observed "
        "recomputation savings"
        for row in reductions
        if isinstance(row.get("ttft_avg_percent"), (int, float))
        and float(row["ttft_avg_percent"]) < 0
    ]


def _append_balance_warnings(
    cell: Mapping[str, object],
    warnings: list[str],
) -> None:
    prefix = f"{cell['router']}/{cell['worker_count']}/{cell['requested_ratio']}"
    for name in ("worker", "pair"):
        minimum = cell.get(f"{name}_assigned_min")
        maximum = cell.get(f"{name}_assigned_max")
        if (
            isinstance(minimum, int)
            and isinstance(maximum, int)
            and maximum - minimum > 1
        ):
            warnings.append(f"{prefix}: {name} request imbalance exceeds one")


def _summary_mean(
    runs: Sequence[ExperimentRun],
    *path: str,
) -> float | None:
    values = []
    for run in runs:
        value: object = run.summary
        for key in path:
            value = _mapping(value).get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return statistics.fmean(values) if values else None


def _summary_sum(
    runs: Sequence[ExperimentRun],
    *path: str,
) -> int | float | None:
    values = []
    for run in runs:
        value: object = run.summary
        for key in path:
            value = _mapping(value).get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(value)
    return sum(values) if values else None


def _pooled_cache_hits(
    runs: Sequence[ExperimentRun],
) -> dict[str, object]:
    denominator = _summary_sum(
        runs,
        "metrics",
        "cache_hits",
        "cacheable_prompt_blocks",
    )
    result: dict[str, object] = {
        "cacheable_prompt_blocks": denominator,
    }
    for tier in (
        "g1",
        "local_g2",
        "remote_g2",
        "aggregated_g2",
        "any_cache",
        "misses",
    ):
        hits = _summary_sum(
            runs,
            "metrics",
            "cache_hits",
            tier,
            "hit_blocks",
        )
        result[tier] = {
            "hit_blocks": hits,
            "hit_rate": (
                hits / denominator
                if isinstance(hits, (int, float))
                and isinstance(denominator, (int, float))
                and denominator > 0
                else None
            ),
        }
    return result


def _balance_extreme(
    runs: Sequence[ExperimentRun],
    section: str,
    function,
) -> int | None:
    values = []
    for run in runs:
        groups = _mapping(run.summary.get(section))
        for group in groups.values():
            assigned = _mapping(group).get("assigned_requests")
            if isinstance(assigned, int) and not isinstance(assigned, bool):
                values.append(assigned)
    return function(values) if values else None


def _cell_csv_rows(
    cells: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    rows = []
    for cell in cells:
        repetitions = cell["repetition_metrics"]
        assert isinstance(repetitions, list)
        for repetition in repetitions:
            assert isinstance(repetition, Mapping)
            repetition_ttft = _mapping(repetition["ttft_ms"])
            repetition_tpot = _mapping(repetition["tpot_ms"])
            rows.append(
                {
                    "run_dir": repetition["run_dir"],
                    "repetition": repetition["repetition"],
                    "router": cell["router"],
                    "worker_count": cell["worker_count"],
                    "requested_ratio": cell["requested_ratio"],
                    "achieved_ratio": cell["achieved_ratio"],
                    "cell_repetitions": cell["repetitions"],
                    "cell_request_samples": cell["request_samples"],
                    "ttft_avg_ms": repetition_ttft["avg"],
                    "ttft_p50_ms": repetition_ttft["p50"],
                    "ttft_p90_ms": repetition_ttft["p90"],
                    "ttft_p99_ms": repetition_ttft["p99"],
                    "tpot_avg_ms": repetition_tpot["avg"],
                    "pooled_ttft_avg_ms": _mapping(cell["ttft_ms"])["avg"],
                    "pooled_ttft_p99_ms": _mapping(cell["ttft_ms"])["p99"],
                    "remote_g2_hit_rate": _mapping(
                        _mapping(cell["cache_hits"])["remote_g2"]
                    )["hit_rate"],
                    "cache_miss_rate": _mapping(_mapping(cell["cache_hits"])["misses"])[
                        "hit_rate"
                    ],
                    "completed_remote_blocks": _mapping(cell["transfer"])[
                        "completed_blocks"
                    ],
                    "transferred_bytes": _mapping(cell["transfer"])[
                        "transferred_bytes"
                    ],
                    "online_requests_per_second": cell["online_requests_per_second"],
                    "scenario_requests_per_second": cell[
                        "scenario_requests_per_second"
                    ],
                    "worker_assigned_min": cell["worker_assigned_min"],
                    "worker_assigned_max": cell["worker_assigned_max"],
                    "pair_assigned_min": cell["pair_assigned_min"],
                    "pair_assigned_max": cell["pair_assigned_max"],
                    "effective_wall_bandwidth_bytes_per_second": cell[
                        "effective_wall_bandwidth_bytes_per_second"
                    ],
                    "transfer_span_to_ttft": cell["transfer_span_to_ttft"],
                }
            )
    return rows


def _render_markdown(result: Mapping[str, object]) -> str:
    lines = [
        "# KVCRBench experiment analysis",
        "",
        f"Valid runs: {result['valid_run_count']}",
        f"Invalid runs: {len(result['invalid_runs'])}",
        "",
        "## Cells",
        "",
        "```text",
        render_compact_table(result),
        "```",
        "",
        "## Remote-ratio TTFT reductions",
        "",
    ]
    for row in result["ratio_reductions"]:
        lines.append(
            f"- {row['router']} {row['worker_count']} workers, "
            f"ratio {row['requested_ratio']}: "
            f"average {row['ttft_avg_percent']:.2f}%"
        )
    lines.extend(("", "## Worker-count TTFT reductions", ""))
    for row in result["worker_reductions"]:
        lines.append(
            f"- {row['router']} {row['worker_count']} workers, "
            f"ratio {row['requested_ratio']}: "
            f"average {row['ttft_avg_percent']:.2f}%"
        )
    lines.extend(("", "## Correlations", ""))
    for row in result["correlations"]:
        lines.append(
            f"- {row['router']} {row['worker_count']} workers: "
            f"Pearson={_format_optional(row['ttft_avg_pearson'])}, "
            f"Spearman={_format_optional(row['ttft_avg_spearman'])}"
        )
    lines.extend(("", "## Warnings and interpretation", ""))
    warnings = result["warnings"]
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- No variability, monotonicity, or balance warnings.")
    lines.extend(
        (
            "- Positive reduction means lower TTFT than the matched baseline.",
            (
                "- Negative ratio/TTFT correlation means greater remote reuse "
                "accompanies lower TTFT; correlation is not causal."
            ),
            (
                "- Transfer bandwidth and transfer-span/TTFT values are retained "
                "in the cell CSV and JSON for hotspot diagnosis."
            ),
            "",
            "## Invalid runs",
            "",
        )
    )
    invalid = result["invalid_runs"]
    if invalid:
        lines.extend(f"- `{item['run_dir']}`: {item['reason']}" for item in invalid)
    else:
        lines.append("- None.")
    return "\n".join(lines) + "\n"


def _validate_requests(
    requests: Sequence[Mapping[str, object]],
    requested_ratio: float,
) -> None:
    for index, row in enumerate(requests, 1):
        phase = row.get("phase")
        if phase != "measured":
            raise ValueError(f"request row {index} is not measured")
        row_ratio = _required_float(row, "requested_remote_ratio")
        if not math.isclose(
            row_ratio,
            requested_ratio,
            abs_tol=_RATIO_TOLERANCE,
        ):
            raise ValueError(f"request row {index} requested ratio mismatch")
        achieved = _required_float(row, "achieved_remote_ratio")
        if not 0.0 <= achieved <= 1.0:
            raise ValueError(f"request row {index} achieved ratio is invalid")
        _row_ns(row, "worker_ttft_ns")
    achieved = statistics.fmean(
        _required_float(row, "achieved_remote_ratio") for row in requests
    )
    if not math.isclose(
        achieved,
        requested_ratio,
        abs_tol=_RATIO_TOLERANCE,
    ):
        raise ValueError("achieved remote ratio does not match requested ratio")


def _validate_balance(
    summary: Mapping[str, object],
    expected_count: int,
) -> None:
    for section in ("worker_metrics", "pair_metrics"):
        groups = _mapping(summary.get(section))
        if not groups:
            raise ValueError(f"{section} is missing")
        assigned = completed = failed = 0
        counts = []
        for group in groups.values():
            metrics = _mapping(group)
            group_assigned = _required_int(metrics, "assigned_requests")
            assigned += group_assigned
            completed += _required_int(metrics, "completed_requests")
            failed += _required_int(metrics, "failed_requests")
            counts.append(group_assigned)
        if assigned != expected_count or completed != expected_count or failed:
            raise ValueError(f"{section} does not reconcile with run totals")
        if max(counts) - min(counts) > 1:
            raise ValueError(f"{section} assignment imbalance exceeds one")


def _read_request_rows(path: Path) -> tuple[dict[str, object], ...]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = tuple(dict(row) for row in csv.DictReader(stream))
    if not rows:
        raise ValueError("request metrics contain no rows")
    return rows


def _read_toml(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        value = tomllib.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a table")
    return value


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def _required_string(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"missing string field: {key}")
    return value


def _required_int(mapping: Mapping[str, object], key: str) -> int:
    value = mapping.get(key)
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            raise ValueError(f"missing integer field: {key}") from None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"missing integer field: {key}")
    return value


def _required_float(mapping: Mapping[str, object], key: str) -> float:
    value = mapping.get(key)
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"missing numeric field: {key}") from None
    if not math.isfinite(result):
        raise ValueError(f"non-finite numeric field: {key}")
    return result


def _optional_float(
    mapping: Mapping[str, object],
    key: str,
) -> float | None:
    value = mapping.get(key)
    if value in (None, ""):
        return None
    return _required_float(mapping, key)


def _row_ns(mapping: Mapping[str, object], key: str) -> float:
    value = _required_float(mapping, key)
    if value < 0:
        raise ValueError(f"negative timing field: {key}")
    return value


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _strict_equal(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _strict_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _format_optional(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def _atomic_json(path: Path, value: object) -> None:
    _atomic_text(
        path,
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
    )


def _atomic_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        if fieldnames:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _atomic_text(path: Path, value: str) -> None:
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
