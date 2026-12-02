# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from benchmarks.kvcrbench.kvcrbench.config import resolve_config
from benchmarks.kvcrbench.kvcrbench.metrics import (
    RequestMetrics,
    TransferMetrics,
    empty_metrics,
)
from benchmarks.kvcrbench.kvcrbench.reporting import (
    derive_cache_capacity,
    render_details,
    render_startup,
    render_summary,
    render_table,
)
from benchmarks.kvcrbench.kvcrbench.worker.hardware import GPUInfo, HardwareInventory


def _request_metric(**overrides: object) -> RequestMetrics:
    values = {
        "request_id": "request-000000",
        "source_worker_id": 101,
        "target_worker_id": 202,
        "worker_ttft_ns": 12_340_000,
        "coordinator_latency_ns": 20_000_000,
        "inter_token_latencies_ns": (3_000_000, 5_000_000),
        "prompt_tokens": 64,
        "output_tokens": 3,
        "expected_output_tokens": 3,
        "completion_reason": "length",
        "outputs_match": True,
        "remote_blocks_planned": 3,
        "remote_blocks_completed": 3,
        "transfer_bytes": 5_505_024,
        "status": "completed",
        "cacheable_prompt_blocks": 4,
        "g1_hit_blocks": 1,
        "local_g2_hit_blocks": 0,
    }
    values.update(overrides)
    return RequestMetrics(**values)


def _transfer_metric(**overrides: object) -> TransferMetrics:
    values = {
        "plan_id": "plan-0",
        "request_id": "request-000000",
        "source_worker_id": 101,
        "target_worker_id": 202,
        "remote_blocks_planned": 3,
        "remote_blocks_completed": 3,
        "transfer_bytes": 5_505_024,
        "start_wall_time_ns": 1_000_000_000,
        "completion_wall_time_ns": 1_087_500_000,
        "completion_latency_ns": 87_500_000,
        "checksum_matches": True,
        "status": "completed",
    }
    values.update(overrides)
    return TransferMetrics(**values)


def _populated_summary() -> dict[str, object]:
    mib = 1024 * 1024
    return {
        "correctness": {"passed": True, "failures": []},
        "run_outcome": {
            "requests": {"completed": 2, "expected": 2},
            "transfers": {"completed": 2, "total": 2},
            "output_tokens": {"completed": 8, "expected": 8},
        },
        "remote_g2": {
            "requested_ratio": 1.0,
            "planned_blocks": 3,
            "completed_blocks": 3,
            "achieved_ratio": 1.0,
            "success_rate": 1.0,
        },
        "transfers": {
            "transfer_count": {"completed": 2, "total": 2, "failed": 0},
            "blocks": {"completed": 3, "planned": 3},
            "transferred_bytes": 5_505_024,
            "service_time_ns": 87_500_000,
            "makespan_ns": 70_000_000,
            "service_to_span_ratio": 1.25,
            "service_bandwidth_bytes_per_second": 60 * mib,
            "effective_wall_bandwidth_bytes_per_second": 75 * mib,
            "completion_latency_ns": {
                "count": 2,
                "avg": 43_750_000,
                "p50": 40_000_000,
                "p90": 50_000_000,
                "p99": 55_000_000,
            },
            "bandwidth_bytes_per_second": {
                "count": 2,
                "avg": 64 * mib,
                "p50": 60 * mib,
                "p90": 70 * mib,
                "p99": 72 * mib,
            },
        },
        "metrics": {
            "target_generation": {
                "request_latency_ms": {
                    "count": 2,
                    "avg": 20.0,
                    "p50": 18.0,
                    "p90": 25.0,
                    "p99": 29.0,
                },
                "output_rate_tokens_per_second": {
                    "count": 2,
                    "avg": 200.0,
                    "p50": 180.0,
                    "p90": 250.0,
                    "p99": 290.0,
                },
            },
            "ttft_ms": {
                "count": 2,
                "avg": 12.345,
                "p50": 10.0,
                "p90": 15.0,
                "p99": 17.5,
            },
            "tpot_ms": {
                "count": 2,
                "avg": 3.5,
                "p50": 3.0,
                "p90": 4.0,
                "p99": 4.5,
            },
            "cache_hits": {
                "cacheable_prompt_blocks": 10,
                "g1": {"hit_blocks": 2, "hit_rate": 0.2},
                "local_g2": {"hit_blocks": 1, "hit_rate": 0.1},
                "remote_g2": {"hit_blocks": 4, "hit_rate": 0.4},
                "aggregated_g2": {"hit_blocks": 5, "hit_rate": 0.5},
                "any_cache": {"hit_blocks": 7, "hit_rate": 0.7},
                "misses": {"hit_blocks": 3, "hit_rate": 0.3},
            },
            "remote_g2_transfer": {
                "completed_blocks": 3,
                "transferred_bytes": 5_505_024,
                "bandwidth_bytes_per_second": {
                    "count": 2,
                    "avg": 64 * mib,
                    "p50": 60 * mib,
                    "p90": 70 * mib,
                    "p99": 72 * mib,
                },
            },
            "bottleneck_indicators": {
                "ttft_to_request_latency": 0.5,
                "transfer_span_to_ttft": 0.4,
                "remote_to_all_g2_hits": 0.8,
                "cache_miss_rate": 0.3,
            },
        },
    }


def test_render_summary_shows_scaling_balance_and_throughput() -> None:
    summary = _populated_summary()
    group = {
        "assigned_requests": 1,
        "completed_requests": 1,
        "failed_requests": 0,
        "ttft_ms": {},
        "tpot_ms": {},
        "request_latency_ms": {},
        "requested_remote_blocks": 3,
        "completed_remote_blocks": 3,
        "transferred_bytes": 5_505_024,
        "cache_hits": {},
    }
    summary["worker_metrics"] = {"0": group, "1": group}
    summary["pair_metrics"] = {"0->1": group, "1->0": group}
    summary["timing"] = {
        "online_execution_time_ns": 2_000_000_000,
        "preparation_time_ns": 500_000_000,
        "scenario_time_ns": 2_500_000_000,
        "online_requests_per_second": 1.0,
        "scenario_requests_per_second": 0.8,
    }

    output = render_summary(Path("/tmp/run"), summary)

    assert "WORKER BALANCE" in output
    assert "PAIR BALANCE" in output
    assert "EXECUTION THROUGHPUT" in output
    assert "1.00 req/s" in output


def _dashboard_data_row(output: str, title: str) -> str:
    lines = output.splitlines()
    return lines[lines.index(title) + 3]


def test_render_table_preserves_order_and_aligns_columns() -> None:
    output = render_table(
        "Example",
        ("Name", "Value"),
        (("Beta", "2"), ("A", "10")),
        right_aligned=(1,),
    )

    assert output == "Example\nName  Value\nBeta      2\nA        10"
    assert all(not line.endswith(" ") for line in output.splitlines())


def test_render_startup_uses_fixed_width_dashboard() -> None:
    config = resolve_config(
        cli={
            "router": "mockrouter",
            "model": "test/model",
            "isl": 4096,
            "osl": 8,
            "num_requests": 1,
            "warmup_requests": 0,
            "concurrency": 1,
            "remote_g2_ratio": 1.0,
        },
        environ={},
    )
    inventory = HardwareInventory(
        gpus=(
            GPUInfo(0, "NVIDIA L40S", 46068 * 1024 * 1024),
            GPUInfo(1, "NVIDIA L40S", 46068 * 1024 * 1024),
        ),
        available=True,
    )

    output = render_startup(
        config,
        Path("/tmp/run"),
        inventory,
        configured_g1_blocks=6,
    )

    assert (
        output
        == """\
KVCRBENCH RUN
================================================================================================
Run directory:
  /tmp/run
Model:
  test/model

Router   mockrouter  Revision     n/a
Dtype    auto        KV block     16 tokens
Workers  2           Tensor par.  1 per worker

WORKLOAD
------------------------------------------------------------------------------------------------
Requests  ISL (tokens)  OSL (tokens)  Concurrency  Remote G2
       1          4096             8            1     100.0%

WORKERS AND CONFIGURED CACHE
------------------------------------------------------------------------------------------------
Role    ID  GPUs  TP  GPU               VRAM        G1  GPU budget   G2 pinned
Source   0  0      1  NVIDIA L40S  44.99 GiB  6 blocks       10.0%  953.67 MiB
Target   1  1      1  NVIDIA L40S  44.99 GiB  6 blocks       10.0%  953.67 MiB
================================================================================================"""
    )
    assert max(map(len, output.splitlines())) <= 100


def test_render_startup_uses_ascii_marker_for_missing_hardware() -> None:
    config = resolve_config(environ={})
    inventory = HardwareInventory(gpus=(), available=False)

    output = render_startup(
        config,
        Path("/tmp/run"),
        inventory,
        configured_g1_blocks=6,
    )

    assert output.count("n/a") >= 4
    assert output.isascii()


def test_cache_capacity_derives_block_size_and_whole_block_capacities() -> None:
    config = resolve_config(environ={})

    capacity = derive_cache_capacity(
        config,
        (_transfer_metric(),),
        configured_g1_blocks=6,
    )

    assert capacity == {
        "resolved_bytes_per_block": 1_835_008,
        "workers": [
            {
                "worker_id": 0,
                "configured_g1_blocks": 6,
                "gpu_memory_utilization": 0.1,
                "resolved_g1_bytes": 11_010_048,
                "configured_g2_bytes": 1_000_000_000,
                "resolved_g2_usable_blocks": 544,
                "resolved_g2_usable_bytes": 998_244_352,
            },
            {
                "worker_id": 1,
                "configured_g1_blocks": 6,
                "gpu_memory_utilization": 0.1,
                "resolved_g1_bytes": 11_010_048,
                "configured_g2_bytes": 1_000_000_000,
                "resolved_g2_usable_blocks": 544,
                "resolved_g2_usable_bytes": 998_244_352,
            },
        ],
    }
    summary = _populated_summary()
    summary["cache_capacity"] = capacity
    output = render_summary(Path("/tmp/run"), summary)
    assert "RESOLVED CACHE CAPACITY" in output
    assert output.count("1.75 MiB") == 2
    assert output.count("10.50 MiB") == 2
    assert output.count("952.00 MiB / 544 blocks") == 2
    assert output.index("REMOTE G2 TRANSFER") < output.index("RESOLVED CACHE CAPACITY")
    assert output.splitlines()[-1] == "=" * 96


@pytest.mark.parametrize(
    "transfer",
    [
        (),
        (_transfer_metric(status="failed"),),
        (_transfer_metric(remote_blocks_completed=0),),
        (_transfer_metric(transfer_bytes=5_505_025),),
    ],
)
def test_cache_capacity_keeps_configured_values_when_resolution_is_unavailable(
    transfer: tuple[TransferMetrics, ...],
) -> None:
    config = resolve_config(environ={})

    capacity = derive_cache_capacity(config, transfer, configured_g1_blocks=6)

    assert capacity["resolved_bytes_per_block"] is None
    workers = capacity["workers"]
    assert isinstance(workers, list)
    assert workers[0]["configured_g1_blocks"] == 6
    assert workers[0]["configured_g2_bytes"] == 1_000_000_000
    assert workers[0]["resolved_g1_bytes"] is None
    assert workers[0]["resolved_g2_usable_blocks"] is None
    assert workers[0]["resolved_g2_usable_bytes"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("remote_blocks_completed", True),
        ("remote_blocks_completed", 3.0),
        ("remote_blocks_completed", "3"),
        ("transfer_bytes", True),
        ("transfer_bytes", 5_505_024.0),
        ("transfer_bytes", "5505024"),
    ),
)
def test_cache_capacity_rejects_malformed_transfer_integers(
    field: str,
    value: object,
) -> None:
    config = resolve_config(environ={})

    capacity = derive_cache_capacity(
        config,
        (_transfer_metric(**{field: value}),),
        configured_g1_blocks=6,
    )

    assert capacity["resolved_bytes_per_block"] is None


@pytest.mark.parametrize("invalid", (True, 1.5, -1, 10**1000))
def test_render_summary_rejects_malformed_capacity_block_fields(
    invalid: object,
) -> None:
    config = resolve_config(environ={})
    capacity = derive_cache_capacity(
        config,
        (_transfer_metric(),),
        configured_g1_blocks=6,
    )
    workers = capacity["workers"]
    assert isinstance(workers, list)
    workers[0]["configured_g1_blocks"] = invalid
    workers[0]["resolved_g2_usable_blocks"] = invalid
    summary = _populated_summary()
    summary["cache_capacity"] = capacity

    output = render_summary(Path("/tmp/run"), summary)
    capacity_row = _dashboard_data_row(output, "RESOLVED CACHE CAPACITY")

    assert capacity_row.split()[3] == "n/a"
    assert capacity_row.endswith("n/a")


def test_render_summary_uses_stable_sections_and_human_units() -> None:
    output = render_summary(Path("/tmp/run"), _populated_summary())
    sections = (
        "RUN OUTCOME",
        "TARGET GENERATION",
        "CACHE EFFECTIVENESS",
        "REMOTE G2 TRANSFER",
        "BOTTLENECK INDICATORS",
    )
    assert [output.index(section) for section in sections] == sorted(
        output.index(section) for section in sections
    )
    assert "Requests completed / expected       2 / 2" in output
    assert "Transfers completed / total         2 / 2" in output
    assert "Output tokens completed / expected  8 / 8" in output
    assert "Metric           Unit   Samples  Average     P50     P90     P99" in output
    assert "Request latency  ms           2    20.00   18.00   25.00   29.00" in output
    assert "TTFT             ms           2    12.35   10.00   15.00   17.50" in output
    assert "TPOT             ms           2     3.50    3.00    4.00    4.50" in output
    assert "Output rate      tok/s        2   200.00  180.00  250.00  290.00" in output
    assert "Any cache            7 / 10     70.0%" in output
    assert "Misses               3 / 10     30.0%" in output
    assert "TTFT / request latency  50.0%" in output
    assert "Transfer span / TTFT    40.0%" in output
    assert "Remote / all G2 hits    80.0%" in output
    assert "Cache miss rate         30.0%" in output
    assert all(not line.endswith(" ") for line in output.splitlines())
    assert output.isascii()
    assert max(map(len, output.splitlines())) <= 100


def test_render_summary_shows_transfer_timing_distributions_and_bandwidth() -> None:
    output = render_summary(Path("/tmp/run"), _populated_summary())

    assert (
        "Transfers  Blocks      Data  Service time  Makespan  Service / span" in output
    )
    assert (
        "    2 / 2   3 / 3  5.25 MiB      87.50 ms  70.00 ms           1.25x"
    ) in output
    assert "Transfer latency    ms           2    43.75  40.00  50.00  55.00" in output
    assert "Transfer bandwidth  MiB/s        2    64.00  60.00  70.00  72.00" in output
    assert "Aggregate bandwidth  Service-based  Effective wall" in output
    assert "MiB/s                        60.00           75.00" in output


def test_render_summary_rejects_fractional_transfer_byte_count() -> None:
    summary = _populated_summary()
    transfers = summary["transfers"]
    assert isinstance(transfers, dict)
    transfers["transferred_bytes"] = 1.5

    output = render_summary(Path("/tmp/run"), summary)
    transfer_row = _dashboard_data_row(output, "REMOTE G2 TRANSFER")

    assert transfer_row.split()[6] == "n/a"
    assert "2 B" not in transfer_row


def test_render_summary_rejects_invalid_transfer_values_and_indicators() -> None:
    summary = _populated_summary()
    transfers = summary["transfers"]
    metrics = summary["metrics"]
    assert isinstance(transfers, dict)
    assert isinstance(metrics, dict)
    transfers.update(
        {
            "service_time_ns": -1,
            "makespan_ns": math.nan,
            "service_to_span_ratio": -0.1,
            "service_bandwidth_bytes_per_second": True,
            "effective_wall_bandwidth_bytes_per_second": 1e308,
        }
    )
    latency = transfers["completion_latency_ns"]
    bandwidth = transfers["bandwidth_bytes_per_second"]
    assert isinstance(latency, dict)
    assert isinstance(bandwidth, dict)
    latency["avg"] = -1
    bandwidth["p99"] = False
    indicators = metrics["bottleneck_indicators"]
    assert isinstance(indicators, dict)
    indicators.update(
        {
            "ttft_to_request_latency": 1.1,
            "transfer_span_to_ttft": -0.1,
            "remote_to_all_g2_hits": math.inf,
            "cache_miss_rate": True,
        }
    )

    output = render_summary(Path("/tmp/run"), summary)
    lines = output.splitlines()
    transfer_row = _dashboard_data_row(output, "REMOTE G2 TRANSFER")
    latency_row = next(line for line in lines if line.startswith("Transfer latency"))
    bandwidth_row = next(
        line for line in lines if line.startswith("Transfer bandwidth")
    )
    aggregate_row = next(line for line in lines if line.startswith("MiB/s"))
    indicator_start = lines.index("BOTTLENECK INDICATORS") + 3

    assert transfer_row.count("n/a") == 3
    assert latency_row.split()[4] == "n/a"
    assert bandwidth_row.split()[-1] == "n/a"
    assert aggregate_row.split() == ["MiB/s", "n/a", "n/a"]
    assert all(
        line.endswith("n/a") for line in lines[indicator_start : indicator_start + 4]
    )
    assert "1e+308" not in output


def test_render_summary_allows_transfer_span_ratio_above_one() -> None:
    summary = _populated_summary()
    metrics = summary["metrics"]
    assert isinstance(metrics, dict)
    indicators = metrics["bottleneck_indicators"]
    assert isinstance(indicators, dict)
    indicators["transfer_span_to_ttft"] = 1.25

    output = render_summary(Path("/tmp/run"), summary)
    transfer_span = next(
        line for line in output.splitlines() if line.startswith("Transfer span / TTFT")
    )

    assert transfer_span.endswith("125.0%")


def test_render_summary_compacts_large_finite_dashboard_metrics() -> None:
    summary = _populated_summary()
    metrics = summary["metrics"]
    transfers = summary["transfers"]
    assert isinstance(metrics, dict)
    assert isinstance(transfers, dict)
    boundary = 10**18
    distributions = [
        metrics["ttft_ms"],
        metrics["tpot_ms"],
        metrics["target_generation"]["request_latency_ms"],
        metrics["target_generation"]["output_rate_tokens_per_second"],
        transfers["completion_latency_ns"],
        transfers["bandwidth_bytes_per_second"],
    ]
    for distribution in distributions:
        assert isinstance(distribution, dict)
        distribution.update(
            {
                "count": boundary,
                "avg": boundary,
                "p50": boundary,
                "p90": boundary,
                "p99": boundary,
            }
        )
    transfers.update(
        {
            "transfer_count": {
                "completed": boundary,
                "total": boundary,
                "failed": 0,
            },
            "blocks": {"completed": boundary, "planned": boundary},
            "service_time_ns": boundary,
            "makespan_ns": boundary,
            "service_to_span_ratio": boundary,
            "service_bandwidth_bytes_per_second": boundary,
            "effective_wall_bandwidth_bytes_per_second": boundary,
        }
    )

    output = render_summary(Path("/tmp/run"), summary)
    transfer_row = _dashboard_data_row(output, "REMOTE G2 TRANSFER")

    assert "1.00e+18" in output
    assert "1.00e+12 ms" in output
    assert "9.54e+11" in output
    assert "1000000000000000000.00" not in output
    assert transfer_row.count("1e+18 / 1e+18") == 2
    assert len(transfer_row) <= 100
    assert all(len(line) <= 100 for line in output.splitlines())


@pytest.mark.parametrize(
    ("count", "expected_pair"),
    (
        (999_999, "999999 / 999999"),
        (1_000_000, "1e+06 / 1e+06"),
        (999_999_999, "1e+09 / 1e+09"),
        (999_999_999_999, "1e+12 / 1e+12"),
    ),
)
def test_render_summary_compacts_transfer_pairs_above_six_digits(
    count: int,
    expected_pair: str,
) -> None:
    summary = _populated_summary()
    transfers = summary["transfers"]
    assert isinstance(transfers, dict)
    transfers["transfer_count"] = {
        "completed": count,
        "total": count,
        "failed": 0,
    }
    transfers["blocks"] = {"completed": count, "planned": count}

    output = render_summary(Path("/tmp/run"), summary)
    transfer_row = _dashboard_data_row(output, "REMOTE G2 TRANSFER")

    assert transfer_row.count(expected_pair) == 2
    assert len(transfer_row) <= 100
    assert all(len(line) <= 100 for line in output.splitlines())


@pytest.mark.parametrize(
    ("field", "cell_index"),
    (("service_time_ns", 8), ("makespan_ns", 10)),
)
def test_render_summary_rejects_zero_run_transfer_timing(
    field: str,
    cell_index: int,
) -> None:
    summary = _populated_summary()
    transfers = summary["transfers"]
    assert isinstance(transfers, dict)
    transfers[field] = 0

    output = render_summary(Path("/tmp/run"), summary)
    transfer_row = _dashboard_data_row(output, "REMOTE G2 TRANSFER")

    assert transfer_row.split()[cell_index] == "n/a"
    assert " 0.00 ms" not in transfer_row


def test_render_summary_handles_failed_empty_metrics() -> None:
    summary = {
        "correctness": {
            "passed": False,
            "failures": ["worker failed", "timeout"],
        },
        "metrics": empty_metrics(),
    }

    output = render_summary(Path("/tmp/failed"), summary)

    assert output.startswith("KVCRBENCH RESULT: FAILED\n" + "=" * 96)
    assert ("FAILURES (2)\n" + "-" * 96 + "\n1. worker failed\n2. timeout") in output
    assert "n/a" in output
    assert "None" not in output
    assert "null" not in output
    assert output.splitlines()[-1] == "=" * 96


def test_render_summary_wraps_failures_without_truncation() -> None:
    message = "x" * 140
    summary = {
        "correctness": {"passed": False, "failures": [message, False]},
        "metrics": empty_metrics(),
    }

    output = render_summary(Path("/tmp/failed"), summary)
    lines = output.splitlines()
    first = lines.index("FAILURES (2)") + 2

    assert lines[first].startswith("1. ")
    assert lines[first + 1].startswith("   ")
    assert "".join((lines[first][3:], lines[first + 1][3:])) == message
    assert lines[first + 2] == "2. n/a"
    assert max(map(len, lines)) <= 100
    assert output.isascii()


@pytest.mark.parametrize("message", ("", "   "))
def test_render_summary_numbers_blank_failures_as_unavailable(message: str) -> None:
    summary = {
        "correctness": {"passed": False, "failures": [message]},
        "metrics": empty_metrics(),
    }

    output = render_summary(Path("/tmp/failed"), summary)

    assert f"FAILURES (1)\n{'-' * 96}\n1. n/a" in output


def test_render_summary_does_not_mutate_structured_input() -> None:
    summary = _populated_summary()
    original = copy.deepcopy(summary)

    render_summary(Path("/tmp/run"), summary)

    assert summary == original
    metrics = summary["metrics"]
    assert isinstance(metrics, dict)
    cache_hits = metrics["cache_hits"]
    assert isinstance(cache_hits, dict)
    assert "aggregated_g2" in cache_hits


def test_render_summary_replaces_malformed_values() -> None:
    summary = {
        "correctness": {"passed": "yes", "failures": [False]},
        "metrics": {
            "ttft_ms": {
                "count": True,
                "avg": math.inf,
                "p50": "fast",
                "p90": None,
                "p99": 10**1000,
            },
            "tpot_ms": [],
            "cache_hits": {
                "cacheable_prompt_blocks": False,
                "g1": {"hit_blocks": math.nan, "hit_rate": "all"},
                "local_g2": None,
            },
            "remote_g2_transfer": {
                "completed_blocks": {},
                "transferred_bytes": True,
                "bandwidth_bytes_per_second": "unknown",
            },
        },
    }

    output = render_summary(Path("/tmp/malformed"), summary)

    assert output.startswith("KVCRBENCH RESULT: FAILED\n" + "=" * 96)
    assert output.count("n/a") >= 20
    tokens = output.split()
    for malformed in ("inf", "nan", "fast", "unknown", "None", "null"):
        assert malformed not in tokens
    assert next(line for line in output.splitlines() if line.startswith("G1")).endswith(
        "n/a"
    )


@pytest.mark.parametrize("invalid_count", (-1, 1.5))
def test_render_summary_rejects_invalid_distribution_sample_counts(
    invalid_count: object,
) -> None:
    summary = _populated_summary()
    metrics = summary["metrics"]
    assert isinstance(metrics, dict)
    for key in ("ttft_ms", "tpot_ms"):
        distribution = metrics[key]
        assert isinstance(distribution, dict)
        distribution["count"] = invalid_count
    transfers = summary["transfers"]
    assert isinstance(transfers, dict)
    bandwidth = transfers["bandwidth_bytes_per_second"]
    assert isinstance(bandwidth, dict)
    bandwidth["count"] = invalid_count

    output = render_summary(Path("/tmp/invalid-counts"), summary)
    lines = output.splitlines()
    ttft_row = next(line for line in lines if line.startswith("TTFT"))
    tpot_row = next(line for line in lines if line.startswith("TPOT"))
    transfer_row = next(line for line in lines if line.startswith("Transfer bandwidth"))

    assert ttft_row.split()[2] == "n/a"
    assert tpot_row.split()[2] == "n/a"
    assert transfer_row.split()[3] == "n/a"


@pytest.mark.parametrize("invalid_rate", (-0.1, 1.1, math.inf, math.nan))
def test_render_summary_rejects_invalid_cache_hit_rates(
    invalid_rate: object,
) -> None:
    summary = _populated_summary()
    metrics = summary["metrics"]
    assert isinstance(metrics, dict)
    cache_hits = metrics["cache_hits"]
    assert isinstance(cache_hits, dict)
    for key in ("g1", "local_g2", "remote_g2", "aggregated_g2"):
        tier = cache_hits[key]
        assert isinstance(tier, dict)
        tier["hit_rate"] = invalid_rate

    output = render_summary(Path("/tmp/invalid-rates"), summary)
    lines = output.splitlines()
    first_row = lines.index("CACHE EFFECTIVENESS") + 3
    cache_rows = lines[first_row : first_row + 4]

    assert all(row.endswith("n/a") for row in cache_rows)
    assert "-10.0%" not in output
    assert "110.0%" not in output


def test_render_summary_rejects_finite_values_too_large_to_format_safely() -> None:
    summary = _populated_summary()
    metrics = summary["metrics"]
    assert isinstance(metrics, dict)
    ttft = metrics["ttft_ms"]
    cache_hits = metrics["cache_hits"]
    transfers = summary["transfers"]
    assert isinstance(ttft, dict)
    assert isinstance(cache_hits, dict)
    assert isinstance(transfers, dict)
    g1 = cache_hits["g1"]
    bandwidth = transfers["bandwidth_bytes_per_second"]
    assert isinstance(g1, dict)
    assert isinstance(bandwidth, dict)

    oversized = 1e308
    ttft["avg"] = oversized
    g1["hit_rate"] = oversized
    transfers["transferred_bytes"] = oversized
    bandwidth["avg"] = oversized

    lines = render_summary(Path("/tmp/oversized"), summary).splitlines()

    ttft_row = next(line for line in lines if line.startswith("TTFT"))
    g1_row = next(line for line in lines if line.startswith("G1"))
    assert ttft_row.split() == [
        "TTFT",
        "ms",
        "2",
        "n/a",
        "10.00",
        "15.00",
        "17.50",
    ]
    assert g1_row.split() == ["G1", "2", "/", "10", "n/a"]
    transfer_row = _dashboard_data_row("\n".join(lines), "REMOTE G2 TRANSFER")
    assert transfer_row.split()[6] == "n/a"
    bandwidth_row = next(
        line for line in lines if line.startswith("Transfer bandwidth")
    )
    assert bandwidth_row.split()[4] == "n/a"
    assert lines[-1] == "=" * 96
    assert all(len(line) <= 100 for line in lines)


def test_render_summary_never_presents_booleans_as_numbers() -> None:
    boolean_distribution = {
        "count": True,
        "avg": True,
        "p50": True,
        "p90": True,
        "p99": True,
    }
    boolean_tier = {"hit_blocks": True, "hit_rate": True}
    summary = {
        "correctness": {"passed": True, "failures": []},
        "run_outcome": {
            "requests": {"completed": True, "expected": True},
            "transfers": {"completed": True, "total": True},
            "output_tokens": {"completed": True, "expected": True},
        },
        "transfers": {
            "transfer_count": {"completed": True, "total": True},
            "blocks": {"completed": True, "planned": True},
            "transferred_bytes": True,
            "service_time_ns": True,
            "makespan_ns": True,
            "service_to_span_ratio": True,
            "service_bandwidth_bytes_per_second": True,
            "effective_wall_bandwidth_bytes_per_second": True,
            "completion_latency_ns": boolean_distribution,
            "bandwidth_bytes_per_second": boolean_distribution,
        },
        "metrics": {
            "ttft_ms": boolean_distribution,
            "tpot_ms": boolean_distribution,
            "target_generation": {
                "request_latency_ms": boolean_distribution,
                "output_rate_tokens_per_second": boolean_distribution,
            },
            "cache_hits": {
                "cacheable_prompt_blocks": True,
                "g1": boolean_tier,
                "local_g2": boolean_tier,
                "remote_g2": boolean_tier,
                "aggregated_g2": boolean_tier,
            },
            "bottleneck_indicators": boolean_distribution,
        },
    }

    lines = render_summary(Path("/tmp/booleans"), summary).splitlines()

    ttft_row = next(line for line in lines if line.startswith("TTFT"))
    g1_row = next(line for line in lines if line.startswith("G1"))
    assert ttft_row.split() == [
        "TTFT",
        "ms",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
    ]
    assert g1_row.split() == ["G1", "n/a", "n/a"]
    transfer_row = _dashboard_data_row("\n".join(lines), "REMOTE G2 TRANSFER")
    assert transfer_row.split() == ["n/a"] * 6
    assert lines[-1] == "=" * 96
    assert "True" not in "\n".join(lines)
    assert "False" not in "\n".join(lines)


@pytest.mark.parametrize(
    ("completed", "planned"),
    ((-1, 3), (1.5, 3), (3, -1), (3, 1.5)),
)
def test_render_summary_rejects_invalid_block_counts(
    completed: object,
    planned: object,
) -> None:
    summary = _populated_summary()
    transfers = summary["transfers"]
    assert isinstance(transfers, dict)
    blocks = transfers["blocks"]
    assert isinstance(blocks, dict)
    blocks["planned"] = planned
    blocks["completed"] = completed

    lines = render_summary(Path("/tmp/invalid-blocks"), summary).splitlines()
    transfer_row = _dashboard_data_row(
        "\n".join(lines),
        "REMOTE G2 TRANSFER",
    )

    assert transfer_row.split()[3] == "n/a"


def test_render_details_uses_stable_section_and_column_order() -> None:
    output = render_details((_request_metric(),), (_transfer_metric(),))
    lines = output.splitlines()

    assert output.index("Requests") < output.index("Transfers")
    request_headers = [
        "Request ID",
        "Source",
        "Target",
        "Status",
        "Prompt",
        "Output",
        "TTFT ms",
        "TPOT ms",
        "G1",
        "Local G2",
        "Remote G2",
        "Bytes",
    ]
    assert [lines[1].index(header) for header in request_headers] == sorted(
        lines[1].index(header) for header in request_headers
    )
    assert "request-000000" in output
    assert "12.34" in output
    assert "4.00" in output
    assert "5.25 MiB" in output
    transfer_header = lines[lines.index("Transfers") + 1]
    assert transfer_header.split() == [
        "Plan",
        "ID",
        "Request",
        "ID",
        "Source",
        "Target",
        "Status",
        "Blocks",
        "Latency",
        "ms",
        "Bandwidth",
        "MiB/s",
        "Checksum",
    ]
    assert "3/3" in output
    assert "60.00" in output
    assert "passed" in output


def test_render_details_returns_empty_string_without_records() -> None:
    assert render_details((), ()) == ""


def test_render_details_displays_unavailable_timings_and_unchecked_checksum() -> None:
    request = _request_metric(
        worker_ttft_ns=None,
        output_tokens=1,
        inter_token_latencies_ns=(),
    )
    transfer = _transfer_metric(
        completion_latency_ns=None,
        checksum_matches=None,
    )

    output = render_details((request,), (transfer,))
    request_row = next(line for line in output.splitlines() if "request-000000" in line)
    transfer_row = [line for line in output.splitlines() if "request-000000" in line][1]

    assert request_row.split()[6:8] == ["n/a", "n/a"]
    assert transfer_row.split()[6:8] == ["n/a", "n/a"]
    assert transfer_row.endswith("not checked")


def test_render_details_does_not_truncate_identifiers() -> None:
    long_request_id = "request-" + "x" * 120
    long_plan_id = "plan-" + "y" * 120

    output = render_details(
        (_request_metric(request_id=long_request_id),),
        (_transfer_metric(plan_id=long_plan_id, request_id=long_request_id),),
    )

    assert output.count(long_request_id) == 2
    assert long_plan_id in output


def test_render_details_preserves_uint64_worker_ids_above_metric_limit() -> None:
    source_worker_id = 2**63 + 1
    target_worker_id = 2**64 - 1

    output = render_details(
        (
            _request_metric(
                source_worker_id=source_worker_id,
                target_worker_id=target_worker_id,
            ),
        ),
        (
            _transfer_metric(
                source_worker_id=source_worker_id,
                target_worker_id=target_worker_id,
            ),
        ),
    )

    assert output.count(str(source_worker_id)) == 2
    assert output.count(str(target_worker_id)) == 2


@pytest.mark.parametrize("invalid_worker_id", [True, -1, 2**64, 3.5])
def test_render_details_rejects_invalid_worker_ids(invalid_worker_id: object) -> None:
    output = render_details(
        (_request_metric(source_worker_id=invalid_worker_id),),
        (_transfer_metric(source_worker_id=invalid_worker_id),),
    )
    lines = output.splitlines()
    request_row = next(line for line in lines if line.startswith("request-"))
    transfer_row = next(line for line in lines if line.startswith("plan-"))

    assert request_row.split()[1] == "n/a"
    assert transfer_row.split()[2] == "n/a"
