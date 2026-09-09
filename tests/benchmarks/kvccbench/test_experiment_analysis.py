# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from benchmarks.kvccbench.kvccbench.analysis import (
    analyze_runs,
    average_ranks,
    load_run_paths,
    pearson,
    reduction_percent,
    spearman,
)


def test_reduction_percent_requires_positive_baseline() -> None:
    assert reduction_percent(100.0, 75.0) == 25.0
    with pytest.raises(ValueError, match="baseline must be positive"):
        reduction_percent(0.0, 1.0)


@pytest.mark.parametrize(
    ("xs", "ys", "expected"),
    [
        ([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], 1.0),
        ([1.0, 2.0, 3.0], [6.0, 4.0, 2.0], -1.0),
        ([1.0], [2.0], None),
        ([1.0, 1.0], [2.0, 3.0], None),
    ],
)
def test_pearson(xs, ys, expected) -> None:
    actual = pearson(xs, ys)
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def test_correlations_validate_lengths_and_rank_ties() -> None:
    assert average_ranks([10.0, 20.0, 20.0, 30.0]) == [1.0, 2.5, 2.5, 4.0]
    assert spearman([1.0, 2.0, 2.0, 3.0], [4.0, 3.0, 3.0, 1.0]) == -1.0
    with pytest.raises(ValueError, match="equal length"):
        pearson([1.0], [])
    with pytest.raises(ValueError, match="equal length"):
        spearman([1.0], [])


def test_run_list_ignores_comments_and_rejects_duplicates(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    runs_file = tmp_path / "runs.txt"
    runs_file.write_text(f"# comment\n\n{run}\n", encoding="utf-8")

    assert load_run_paths(runs_file) == (run.resolve(),)

    runs_file.write_text(f"{run}\n{run.resolve()}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate run path"):
        load_run_paths(runs_file)


def _write_run(
    root: Path,
    *,
    name: str,
    ratio: float,
    worker_count: int,
    ttft_ms: float,
    passed: bool = True,
) -> Path:
    run = root / name
    run.mkdir()
    workers = "\n".join(
        f"[[workers]]\nid = {worker}\ngpus = [{worker}]\ntensor_parallel_size = 1\n"
        for worker in range(worker_count)
    )
    run.joinpath("config.effective.toml").write_text(
        f"""
[run]
router = "mockrouter"
[model]
name = "model"
revision = "revision"
dtype = "auto"
block_size = 16
[cache]
cpu_bytes_to_use = 1000000000
[workload]
osl = 8
concurrency = 8
pairing_policy = "all_ordered_pairs"
cacheable_prompt_blocks = 16
num_requests = 2
warmup_requests = 1
remote_g2_ratio = {ratio}
{workers}
""",
        encoding="utf-8",
    )
    summary = {
        "correctness": {"passed": passed, "failures": [] if passed else ["bad"]},
        "run_outcome": {
            "requests": {"expected": 2, "completed": 2},
            "warmups": {"expected": 1, "completed": 1},
        },
        "remote_g2": {"requested_ratio": ratio, "achieved_ratio": ratio},
        "timing": {
            "online_requests_per_second": 2.0,
            "scenario_requests_per_second": 1.5,
        },
        "worker_metrics": {
            str(worker): {
                "assigned_requests": 1 if worker < 2 else 0,
                "completed_requests": 1 if worker < 2 else 0,
                "failed_requests": 0,
            }
            for worker in range(worker_count)
        },
        "pair_metrics": {
            f"{source}->{target}": {
                "assigned_requests": 1 if index < 2 else 0,
                "completed_requests": 1 if index < 2 else 0,
                "failed_requests": 0,
            }
            for index, (source, target) in enumerate(
                (source, target)
                for source in range(worker_count)
                for target in range(worker_count)
                if source != target
            )
        },
        "transfers": {
            "effective_wall_bandwidth_bytes_per_second": 1000.0,
            "service_to_span_ratio": 0.5,
            "blocks": {"planned": int(ratio * 32), "completed": int(ratio * 32)},
            "transferred_bytes": int(ratio * 3200),
        },
        "metrics": {
            "bottleneck_indicators": {"transfer_span_to_ttft": 0.25},
            "cache_hits": {
                "cacheable_prompt_blocks": 32,
                "g1": {"hit_blocks": 0, "hit_rate": 0.0},
                "local_g2": {"hit_blocks": 0, "hit_rate": 0.0},
                "remote_g2": {
                    "hit_blocks": int(ratio * 32),
                    "hit_rate": ratio,
                },
                "aggregated_g2": {
                    "hit_blocks": int(ratio * 32),
                    "hit_rate": ratio,
                },
                "any_cache": {
                    "hit_blocks": int(ratio * 32),
                    "hit_rate": ratio,
                },
                "misses": {
                    "hit_blocks": int((1.0 - ratio) * 32),
                    "hit_rate": 1.0 - ratio,
                },
            },
        },
    }
    run.joinpath("summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )
    with run.joinpath("request_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "request_id",
                "phase",
                "requested_remote_ratio",
                "achieved_remote_ratio",
                "worker_ttft_ns",
                "tpot_ns",
                "source_worker_id",
                "target_worker_id",
            ),
        )
        writer.writeheader()
        for index in range(2):
            writer.writerow(
                {
                    "request_id": f"request-{index}",
                    "phase": "measured",
                    "requested_remote_ratio": ratio,
                    "achieved_remote_ratio": ratio,
                    "worker_ttft_ns": ttft_ms * 1_000_000,
                    "tpot_ns": 2_000_000,
                    "source_worker_id": 0,
                    "target_worker_id": 1,
                }
            )
    run.joinpath("transfer_metrics.json").write_text(
        json.dumps({"aggregate": summary["transfers"], "transfers": []}),
        encoding="utf-8",
    )
    return run


def test_analyzer_writes_deterministic_outputs_and_invalid_runs(
    tmp_path: Path,
) -> None:
    runs = []
    for repetition in range(3):
        runs.append(
            _write_run(
                tmp_path,
                name=f"zero-{repetition}",
                ratio=0.0,
                worker_count=2,
                ttft_ms=100.0,
            )
        )
        runs.append(
            _write_run(
                tmp_path,
                name=f"full-{repetition}",
                ratio=1.0,
                worker_count=2,
                ttft_ms=75.0,
            )
        )
    runs.append(
        _write_run(
            tmp_path,
            name="failed",
            ratio=1.0,
            worker_count=2,
            ttft_ms=75.0,
            passed=False,
        )
    )
    runs_file = tmp_path / "runs.txt"
    runs_file.write_text(
        "\n".join(str(run) for run in reversed(runs)),
        encoding="utf-8",
    )
    output = tmp_path / "analysis"

    result = analyze_runs(runs_file, output)

    assert len(result["invalid_runs"]) == 1
    assert result["ratio_reductions"][0]["ttft_avg_percent"] == 25.0
    assert result["cells"][1]["cache_hits"]["remote_g2"]["hit_rate"] == 1.0
    assert result["cells"][1]["transfer"]["completed_blocks"] == 96
    assert (output / "experiment_summary.json").is_file()
    assert (output / "experiment_cells.csv").is_file()
    assert (output / "experiment_requests.csv").is_file()
    assert (
        len((output / "experiment_cells.csv").read_text(encoding="utf-8").splitlines())
        == 7
    )
    report = (output / "analysis.md").read_text(encoding="utf-8")
    assert "Remote-ratio TTFT reductions" in report
    assert "Pearson" in report
    payload = json.loads(
        (output / "experiment_summary.json").read_text(encoding="utf-8")
    )
    assert payload == result


def test_analyzer_dry_run_does_not_create_output(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path,
        name="run",
        ratio=0.0,
        worker_count=2,
        ttft_ms=100.0,
    )
    runs_file = tmp_path / "runs.txt"
    runs_file.write_text(str(run), encoding="utf-8")
    output = tmp_path / "analysis"

    result = analyze_runs(runs_file, output, dry_run=True)

    assert result["valid_run_count"] == 1
    assert not output.exists()


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("wrong_model", "incompatible experiment fingerprint"),
        ("missing_rows", "expected 2 measured request rows"),
        ("ratio_mismatch", "achieved remote ratio"),
        ("malformed_json", "Expecting"),
        ("transfer_mismatch", "transfer aggregate"),
        ("warmup_mismatch", "warmup outcome"),
        ("balance_mismatch", "worker_metrics"),
    ],
)
def test_analyzer_excludes_invalid_and_incompatible_runs(
    tmp_path: Path,
    case: str,
    reason: str,
) -> None:
    good = _write_run(
        tmp_path,
        name="good",
        ratio=0.0,
        worker_count=2,
        ttft_ms=100.0,
    )
    bad = _write_run(
        tmp_path,
        name="bad",
        ratio=0.0,
        worker_count=2,
        ttft_ms=100.0,
    )
    if case == "wrong_model":
        config = bad.joinpath("config.effective.toml")
        config.write_text(
            config.read_text(encoding="utf-8").replace(
                'name = "model"',
                'name = "wrong"',
            ),
            encoding="utf-8",
        )
    elif case == "missing_rows":
        metrics = bad.joinpath("request_metrics.csv")
        lines = metrics.read_text(encoding="utf-8").splitlines()
        metrics.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    elif case == "ratio_mismatch":
        metrics = bad.joinpath("request_metrics.csv")
        metrics.write_text(
            metrics.read_text(encoding="utf-8").replace(",0.0,0.0,", ",0.0,0.5,"),
            encoding="utf-8",
        )
    elif case == "malformed_json":
        bad.joinpath("summary.json").write_text("{", encoding="utf-8")
    elif case == "transfer_mismatch":
        payload = json.loads(
            bad.joinpath("transfer_metrics.json").read_text(encoding="utf-8")
        )
        payload["aggregate"]["service_to_span_ratio"] = 0.75
        bad.joinpath("transfer_metrics.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )
    elif case == "warmup_mismatch":
        summary = json.loads(bad.joinpath("summary.json").read_text(encoding="utf-8"))
        summary["run_outcome"]["warmups"]["completed"] = 0
        bad.joinpath("summary.json").write_text(
            json.dumps(summary),
            encoding="utf-8",
        )
    else:
        summary = json.loads(bad.joinpath("summary.json").read_text(encoding="utf-8"))
        summary["worker_metrics"]["0"]["assigned_requests"] = 2
        bad.joinpath("summary.json").write_text(
            json.dumps(summary),
            encoding="utf-8",
        )
    runs_file = tmp_path / "runs.txt"
    runs_file.write_text(f"{good}\n{bad}\n", encoding="utf-8")

    result = analyze_runs(runs_file, tmp_path / "analysis", dry_run=True)

    assert result["valid_run_count"] == 1
    assert reason in result["invalid_runs"][0]["reason"]


def test_worker_count_is_a_comparison_dimension(tmp_path: Path) -> None:
    two = _write_run(
        tmp_path,
        name="two",
        ratio=0.0,
        worker_count=2,
        ttft_ms=100.0,
    )
    three = _write_run(
        tmp_path,
        name="three",
        ratio=0.0,
        worker_count=3,
        ttft_ms=90.0,
    )
    runs_file = tmp_path / "runs.txt"
    runs_file.write_text(f"{two}\n{three}\n", encoding="utf-8")

    result = analyze_runs(runs_file, tmp_path / "analysis", dry_run=True)

    assert result["valid_run_count"] == 2
    assert result["worker_reductions"][0]["ttft_avg_percent"] == 10.0
