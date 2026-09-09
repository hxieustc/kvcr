# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import pytest

from benchmarks.kvccbench.kvccbench.artifacts.events import EventRecord
from benchmarks.kvccbench.kvccbench.metrics import (
    RequestMetrics,
    TransferMetrics,
    aggregate_transfer_metrics,
    distribution_stats,
    duration_ns,
    empty_metrics,
    empty_transfer_metrics,
    metric_distribution,
    summarize,
)


def _event(
    ts_ns: int,
    *,
    process_id: int = 1,
    clock_id: str = "monotonic-1",
) -> EventRecord:
    return EventRecord(
        schema_version=1,
        ts_ns=ts_ns,
        wall_time_ns=10_000 + ts_ns,
        process_id=process_id,
        clock_id=clock_id,
        run_id="run",
        worker_id=0,
        request_id="request-000000",
        transfer_id="plan-1",
        op_handle=None,
        event="test",
        duration_ns=None,
    )


def _request(**overrides: object) -> RequestMetrics:
    values = {
        "request_id": "request-000000",
        "source_worker_id": 0,
        "target_worker_id": 1,
        "worker_ttft_ns": 10,
        "coordinator_latency_ns": 100,
        "inter_token_latencies_ns": (5, 7),
        "prompt_tokens": 4096,
        "output_tokens": 32,
        "expected_output_tokens": 32,
        "completion_reason": "length",
        "outputs_match": True,
        "first_token_matches": True,
        "remote_blocks_planned": 2,
        "remote_blocks_completed": 2,
        "transfer_bytes": 8192,
        "status": "completed",
        "cacheable_prompt_blocks": 4,
        "g1_hit_blocks": 1,
        "local_g2_hit_blocks": 1,
        "requested_remote_ratio": 0.5,
        "achieved_remote_ratio": 0.5,
        "phase": "measured",
    }
    values.update(overrides)
    return RequestMetrics(**values)


def _transfer(**overrides: object) -> TransferMetrics:
    values = {
        "plan_id": "plan-1",
        "request_id": "request-000000",
        "source_worker_id": 0,
        "target_worker_id": 1,
        "remote_blocks_planned": 2,
        "remote_blocks_completed": 2,
        "transfer_bytes": 8192,
        "start_wall_time_ns": 1_000,
        "completion_wall_time_ns": 1_090,
        "completion_latency_ns": 90,
        "checksum_matches": None,
        "status": "completed",
    }
    values.update(overrides)
    return TransferMetrics(**values)


def test_summary_reports_remote_correctness() -> None:
    summary = summarize(
        requests=[
            _request(
                cacheable_prompt_blocks=2,
                g1_hit_blocks=0,
                local_g2_hit_blocks=0,
                requested_remote_ratio=1.0,
                achieved_remote_ratio=1.0,
            )
        ],
        transfers=[_transfer()],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["correctness"] == {"passed": True, "failures": []}
    assert summary["run_outcome"] == {
        "requests": {"expected": 1, "completed": 1},
        "transfers": {"total": 1, "completed": 1},
        "output_tokens": {"expected": 32, "completed": 32},
    }
    assert summary["remote_g2"] == {
        "requested_ratio": 1.0,
        "planned_blocks": 2,
        "completed_blocks": 2,
        "achieved_ratio": 1.0,
        "success_rate": 1.0,
    }


def test_summary_separates_remote_coverage_from_transfer_success() -> None:
    summary = summarize(
        requests=[_request()],
        transfers=[_transfer()],
        requested_remote_ratio=0.5,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["remote_g2"]["achieved_ratio"] == 0.5
    assert summary["remote_g2"]["success_rate"] == 1.0


@pytest.mark.parametrize(
    ("g1_hit_blocks", "local_g2_hit_blocks"),
    [(4, 0), (0, 4)],
)
def test_summary_allows_local_hits_without_remote_transfers(
    g1_hit_blocks: int,
    local_g2_hit_blocks: int,
) -> None:
    summary = summarize(
        requests=[
            _request(
                cacheable_prompt_blocks=4,
                g1_hit_blocks=g1_hit_blocks,
                local_g2_hit_blocks=local_g2_hit_blocks,
                remote_blocks_planned=0,
                remote_blocks_completed=0,
                transfer_bytes=0,
                requested_remote_ratio=0.0,
                achieved_remote_ratio=0.0,
            )
        ],
        transfers=[],
        requested_remote_ratio=0.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["correctness"] == {"passed": True, "failures": []}


def test_request_csv_includes_scenario_dimensions() -> None:
    row = _request().to_csv_row()

    assert row["phase"] == "measured"
    assert row["requested_remote_ratio"] == 0.5
    assert row["achieved_remote_ratio"] == 0.5


def test_summary_accepts_zero_ratio_without_transfer() -> None:
    summary = summarize(
        requests=[
            _request(
                remote_blocks_planned=0,
                remote_blocks_completed=0,
                transfer_bytes=0,
                g1_hit_blocks=0,
                local_g2_hit_blocks=0,
                requested_remote_ratio=0.0,
                achieved_remote_ratio=0.0,
            )
        ],
        transfers=[],
        requested_remote_ratio=0.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["correctness"] == {"passed": True, "failures": []}
    assert summary["metrics"]["cache_hits"]["misses"] == {
        "hit_blocks": 4,
        "hit_rate": 1.0,
    }


def test_summary_groups_workers_pairs_and_reports_timing() -> None:
    summary = summarize(
        requests=[
            _request(),
            _request(
                request_id="request-000001",
                source_worker_id=1,
                target_worker_id=0,
            ),
        ],
        transfers=[
            _transfer(),
            _transfer(
                plan_id="plan-2",
                request_id="request-000001",
                source_worker_id=1,
                target_worker_id=0,
            ),
        ],
        requested_remote_ratio=0.5,
        expected_request_count=2,
        expected_output_tokens=64,
        online_execution_time_ns=20,
        preparation_time_ns=5,
        scenario_time_ns=25,
    )

    assert set(summary["worker_metrics"]) == {"0", "1"}
    assert set(summary["pair_metrics"]) == {"0->1", "1->0"}
    assert summary["worker_metrics"]["0"]["assigned_requests"] == 1
    assert summary["pair_metrics"]["1->0"]["completed_remote_blocks"] == 2
    assert (
        summary["pair_metrics"]["1->0"]["transfer_bandwidth_bytes_per_second"]["count"]
        == 1
    )
    assert summary["pair_metrics"]["1->0"]["online_requests_per_second"] == (
        50_000_000.0
    )
    assert summary["timing"] == {
        "online_execution_time_ns": 20,
        "preparation_time_ns": 5,
        "scenario_time_ns": 25,
        "online_requests_per_second": 100_000_000.0,
        "scenario_requests_per_second": 80_000_000.0,
    }


def test_summary_fails_when_completed_request_count_misses_expected_total() -> None:
    summary = summarize(
        requests=[_request()],
        transfers=[_transfer()],
        requested_remote_ratio=1.0,
        expected_request_count=2,
        expected_output_tokens=32,
    )

    assert summary["correctness"]["passed"] is False
    assert "expected 2 completed requests, got 1" in summary["correctness"]["failures"]


def test_summary_fails_when_completed_output_tokens_miss_expected_total() -> None:
    summary = summarize(
        requests=[_request()],
        transfers=[_transfer()],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=64,
    )

    assert summary["correctness"]["passed"] is False
    assert (
        "expected 64 completed output tokens, got 32"
        in summary["correctness"]["failures"]
    )


def test_failed_request_output_does_not_contribute_to_completed_total() -> None:
    summary = summarize(
        requests=[
            _request(),
            _request(request_id="request-failed", status="failed"),
        ],
        transfers=[_transfer()],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["run_outcome"]["output_tokens"] == {
        "expected": 32,
        "completed": 32,
    }
    assert summary["correctness"]["passed"] is False
    assert (
        "request request-failed: request status failed"
        in summary["correctness"]["failures"]
    )


def test_summary_fails_on_missing_completed_transfer_pairing() -> None:
    summary = summarize(
        requests=[
            _request(),
            _request(request_id="request-000001"),
        ],
        transfers=[_transfer(), _transfer(plan_id="plan-2")],
        requested_remote_ratio=1.0,
        expected_request_count=2,
        expected_output_tokens=64,
    )

    assert summary["correctness"]["passed"] is False
    assert (
        "completed requests missing completed transfers: request-000001"
        in summary["correctness"]["failures"]
    )


def test_summary_allows_multiple_completed_transfers_for_one_request() -> None:
    summary = summarize(
        requests=[_request()],
        transfers=[
            _transfer(),
            _transfer(plan_id="plan-2"),
        ],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["correctness"] == {"passed": True, "failures": []}
    assert summary["run_outcome"]["transfers"] == {
        "total": 2,
        "completed": 2,
    }


def test_missing_cross_process_transfer_latency_is_not_a_failure() -> None:
    summary = summarize(
        requests=[_request()],
        transfers=[_transfer(completion_latency_ns=None)],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["correctness"] == {"passed": True, "failures": []}
    assert summary["transfers"]["completion_latency_ns"]["count"] == 0


def test_cross_process_monotonic_timestamps_are_not_subtracted() -> None:
    assert duration_ns(_event(10, process_id=1), _event(20, process_id=2)) is None
    assert duration_ns(_event(10, clock_id="a"), _event(20, clock_id="b")) is None


def test_duration_requires_nonnegative_same_clock_interval() -> None:
    assert duration_ns(_event(10), _event(25)) == 15
    assert duration_ns(_event(25), _event(10)) is None


def test_distribution_stats_use_linear_percentiles() -> None:
    assert distribution_stats([1, 2, 3, 4]) == {
        "count": 4,
        "min": 1.0,
        "max": 4.0,
        "mean": 2.5,
        "p50": 2.5,
        "p90": pytest.approx(3.7),
        "p99": pytest.approx(3.97),
    }
    assert distribution_stats([]) == {
        "count": 0,
        "min": None,
        "max": None,
        "mean": None,
        "p50": None,
        "p90": None,
        "p99": None,
    }


def test_metric_distribution_has_stable_empty_and_singleton_shapes() -> None:
    assert metric_distribution([]) == {
        "count": 0,
        "avg": None,
        "p50": None,
        "p90": None,
        "p99": None,
    }
    assert metric_distribution([5]) == {
        "count": 1,
        "avg": 5.0,
        "p50": 5.0,
        "p90": 5.0,
        "p99": 5.0,
    }


def test_metric_distribution_uses_linear_interpolation() -> None:
    assert metric_distribution([1, 2, 3, 4]) == {
        "count": 4,
        "avg": 2.5,
        "p50": 2.5,
        "p90": pytest.approx(3.7),
        "p99": pytest.approx(3.97),
    }


def test_empty_transfer_metrics_has_stable_shape() -> None:
    assert empty_transfer_metrics() == {
        "transfer_count": {"total": 0, "completed": 0, "failed": 0},
        "blocks": {"planned": 0, "completed": 0},
        "transferred_bytes": 0,
        "service_time_ns": None,
        "makespan_ns": None,
        "service_to_span_ratio": None,
        "service_bandwidth_bytes_per_second": None,
        "effective_wall_bandwidth_bytes_per_second": None,
        "completion_latency_ns": {
            "count": 0,
            "avg": None,
            "p50": None,
            "p90": None,
            "p99": None,
        },
        "bandwidth_bytes_per_second": {
            "count": 0,
            "avg": None,
            "p50": None,
            "p90": None,
            "p99": None,
        },
    }
    assert aggregate_transfer_metrics([]) == empty_transfer_metrics()


def test_transfer_aggregate_distinguishes_service_time_from_overlapping_span() -> None:
    metrics = aggregate_transfer_metrics(
        [
            _transfer(
                plan_id="plan-1",
                remote_blocks_planned=2,
                remote_blocks_completed=2,
                transfer_bytes=100,
                completion_latency_ns=100,
                start_wall_time_ns=1_000,
                completion_wall_time_ns=1_100,
            ),
            _transfer(
                plan_id="plan-2",
                remote_blocks_planned=3,
                remote_blocks_completed=3,
                transfer_bytes=150,
                completion_latency_ns=150,
                start_wall_time_ns=1_050,
                completion_wall_time_ns=1_200,
            ),
        ]
    )

    assert metrics == {
        "transfer_count": {"total": 2, "completed": 2, "failed": 0},
        "blocks": {"planned": 5, "completed": 5},
        "transferred_bytes": 250,
        "service_time_ns": 250,
        "makespan_ns": 200,
        "service_to_span_ratio": 1.25,
        "service_bandwidth_bytes_per_second": 1_000_000_000.0,
        "effective_wall_bandwidth_bytes_per_second": 1_250_000_000.0,
        "completion_latency_ns": {
            "count": 2,
            "avg": 125.0,
            "p50": 125.0,
            "p90": 145.0,
            "p99": 149.5,
        },
        "bandwidth_bytes_per_second": {
            "count": 2,
            "avg": 1_000_000_000.0,
            "p50": 1_000_000_000.0,
            "p90": 1_000_000_000.0,
            "p99": 1_000_000_000.0,
        },
    }


@pytest.mark.parametrize(
    ("second_start", "second_end", "expected_span", "expected_ratio"),
    [
        (1_100, 1_150, 150, pytest.approx(2 / 3)),
        (1_050, 1_100, 100, 1.0),
    ],
)
def test_transfer_aggregate_reports_gapped_and_sequential_windows(
    second_start: int,
    second_end: int,
    expected_span: int,
    expected_ratio: float,
) -> None:
    metrics = aggregate_transfer_metrics(
        [
            _transfer(
                completion_latency_ns=50,
                start_wall_time_ns=1_000,
                completion_wall_time_ns=1_050,
            ),
            _transfer(
                plan_id="plan-2",
                completion_latency_ns=50,
                start_wall_time_ns=second_start,
                completion_wall_time_ns=second_end,
            ),
        ]
    )

    assert metrics["makespan_ns"] == expected_span
    assert metrics["service_to_span_ratio"] == expected_ratio


@pytest.mark.parametrize("bad_duration", [None, 0, -1])
def test_transfer_aggregate_fails_closed_service_time_independently(
    bad_duration: int | None,
) -> None:
    metrics = aggregate_transfer_metrics(
        [
            _transfer(completion_latency_ns=50),
            _transfer(
                plan_id="plan-2",
                completion_latency_ns=bad_duration,
                start_wall_time_ns=1_100,
                completion_wall_time_ns=1_150,
            ),
        ]
    )

    assert metrics["service_time_ns"] is None
    assert metrics["service_to_span_ratio"] is None
    assert metrics["service_bandwidth_bytes_per_second"] is None
    assert metrics["makespan_ns"] == 150
    assert metrics["completion_latency_ns"]["count"] == 1
    assert metrics["bandwidth_bytes_per_second"]["count"] == 1


@pytest.mark.parametrize(
    ("start", "end"),
    [(None, 1_100), (1_100, None), (1_100, 1_000)],
)
def test_transfer_aggregate_fails_closed_wall_span_independently(
    start: int | None,
    end: int | None,
) -> None:
    metrics = aggregate_transfer_metrics(
        [
            _transfer(),
            _transfer(
                plan_id="plan-2",
                start_wall_time_ns=start,
                completion_wall_time_ns=end,
            ),
        ]
    )

    assert metrics["service_time_ns"] == 180
    assert metrics["makespan_ns"] is None
    assert metrics["service_to_span_ratio"] is None
    assert metrics["effective_wall_bandwidth_bytes_per_second"] is None
    assert metrics["completion_latency_ns"]["count"] == 2
    assert metrics["bandwidth_bytes_per_second"]["count"] == 2


def test_transfer_aggregate_accepts_zero_length_ordered_window() -> None:
    metrics = aggregate_transfer_metrics(
        [
            _transfer(
                completion_latency_ns=50,
                start_wall_time_ns=1_000,
                completion_wall_time_ns=1_000,
            ),
            _transfer(
                plan_id="plan-2",
                completion_latency_ns=50,
                start_wall_time_ns=1_100,
                completion_wall_time_ns=1_150,
            ),
        ]
    )

    assert metrics["service_time_ns"] == 100
    assert metrics["makespan_ns"] == 150
    assert metrics["service_to_span_ratio"] == pytest.approx(2 / 3)


def test_transfer_aggregate_excludes_failed_transfer_volume_and_samples() -> None:
    metrics = aggregate_transfer_metrics(
        [
            _transfer(),
            _transfer(
                plan_id="plan-2",
                status="failed",
                remote_blocks_planned=5,
                remote_blocks_completed=4,
                transfer_bytes=10_000,
                completion_latency_ns=10,
            ),
        ]
    )

    assert metrics["transfer_count"] == {
        "total": 2,
        "completed": 1,
        "failed": 1,
    }
    assert metrics["blocks"] == {"planned": 7, "completed": 2}
    assert metrics["transferred_bytes"] == 8192
    assert metrics["completion_latency_ns"]["count"] == 1


def test_metrics_report_standard_ttft_and_per_request_tpot() -> None:
    summary = summarize(
        requests=[
            _request(
                request_id="request-000000",
                worker_ttft_ns=10_000_000,
                inter_token_latencies_ns=(2_000_000, 4_000_000),
            ),
            _request(
                request_id="request-000001",
                worker_ttft_ns=30_000_000,
                inter_token_latencies_ns=(6_000_000, 8_000_000),
            ),
        ],
        transfers=[
            _transfer(request_id="request-000000"),
            _transfer(plan_id="plan-2", request_id="request-000001"),
        ],
        requested_remote_ratio=1.0,
        expected_request_count=2,
        expected_output_tokens=64,
    )

    assert summary["metrics"]["ttft_ms"] == {
        "count": 2,
        "avg": 20.0,
        "p50": 20.0,
        "p90": 28.0,
        "p99": pytest.approx(29.8),
    }
    assert summary["metrics"]["tpot_ms"] == {
        "count": 2,
        "avg": 5.0,
        "p50": 5.0,
        "p90": pytest.approx(6.6),
        "p99": pytest.approx(6.96),
    }


def test_summary_reports_target_generation_cache_and_bottleneck_diagnostics() -> None:
    summary = summarize(
        requests=[
            _request(
                request_id="request-1",
                worker_ttft_ns=100,
                inter_token_latencies_ns=(50,),
                output_tokens=2,
                expected_output_tokens=2,
                cacheable_prompt_blocks=10,
                g1_hit_blocks=1,
                local_g2_hit_blocks=1,
                remote_blocks_completed=2,
            ),
            _request(
                request_id="request-2",
                worker_ttft_ns=200,
                inter_token_latencies_ns=(100,),
                output_tokens=2,
                expected_output_tokens=2,
                cacheable_prompt_blocks=10,
                g1_hit_blocks=1,
                local_g2_hit_blocks=2,
                remote_blocks_completed=3,
                remote_blocks_planned=3,
            ),
        ],
        transfers=[
            _transfer(
                request_id="request-1",
                start_wall_time_ns=1_000,
                completion_wall_time_ns=1_050,
            ),
            _transfer(
                plan_id="plan-2",
                request_id="request-2",
                remote_blocks_planned=3,
                remote_blocks_completed=3,
                start_wall_time_ns=2_000,
                completion_wall_time_ns=2_100,
            ),
        ],
        requested_remote_ratio=1.0,
        expected_request_count=2,
        expected_output_tokens=4,
    )

    metrics = summary["metrics"]
    assert metrics["target_generation"]["request_latency_ms"] == {
        "count": 2,
        "avg": 0.000225,
        "p50": 0.000225,
        "p90": 0.000285,
        "p99": pytest.approx(0.0002985),
    }
    assert metrics["target_generation"]["output_rate_tokens_per_second"][
        "avg"
    ] == pytest.approx(10_000_000.0)
    assert metrics["cache_hits"]["any_cache"] == {
        "hit_blocks": 10,
        "hit_rate": 0.5,
    }
    assert metrics["cache_hits"]["misses"] == {
        "hit_blocks": 10,
        "hit_rate": 0.5,
    }
    assert metrics["bottleneck_indicators"] == {
        "ttft_to_request_latency": pytest.approx(2 / 3),
        "transfer_span_to_ttft": 0.5,
        "remote_to_all_g2_hits": 0.625,
        "cache_miss_rate": 0.5,
    }


def test_tpot_excludes_requests_with_fewer_than_two_output_tokens() -> None:
    request = _request(
        output_tokens=1,
        expected_output_tokens=1,
        inter_token_latencies_ns=(5_000_000,),
    )

    summary = summarize(
        requests=[request],
        transfers=[_transfer()],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=1,
    )

    assert request.tpot_ns is None
    assert summary["metrics"]["tpot_ms"]["count"] == 0


def test_request_metrics_report_end_to_end_worker_latency_and_output_rate() -> None:
    request = _request(
        worker_ttft_ns=10,
        inter_token_latencies_ns=(5, 5),
        output_tokens=4,
        expected_output_tokens=4,
    )

    assert request.worker_request_latency_ns == 20
    assert request.output_rate_tokens_per_second == 200_000_000.0
    assert request.to_csv_row()["worker_request_latency_ns"] == 20
    assert request.to_csv_row()["output_rate_tokens_per_second"] == 200_000_000.0


@pytest.mark.parametrize(
    ("ttft", "itl"),
    [(None, (5,)), (0, ()), (-5, (5,))],
)
def test_request_output_rate_requires_positive_complete_latency(
    ttft: int | None,
    itl: tuple[int, ...],
) -> None:
    request = _request(worker_ttft_ns=ttft, inter_token_latencies_ns=itl)

    assert request.output_rate_tokens_per_second is None
    if ttft is None:
        assert request.worker_request_latency_ns is None


def test_bottleneck_indicators_return_none_for_incomplete_denominators() -> None:
    summary = summarize(
        requests=[
            _request(
                worker_ttft_ns=0,
                inter_token_latencies_ns=(),
                cacheable_prompt_blocks=0,
                g1_hit_blocks=0,
                local_g2_hit_blocks=0,
                remote_blocks_planned=0,
                remote_blocks_completed=0,
            )
        ],
        transfers=[
            _transfer(
                remote_blocks_planned=0,
                remote_blocks_completed=0,
                start_wall_time_ns=None,
            )
        ],
        requested_remote_ratio=0.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["metrics"]["bottleneck_indicators"] == {
        "ttft_to_request_latency": None,
        "transfer_span_to_ttft": None,
        "remote_to_all_g2_hits": None,
        "cache_miss_rate": None,
    }


def test_metrics_report_weighted_cache_rates() -> None:
    summary = summarize(
        requests=[
            _request(
                cacheable_prompt_blocks=4,
                g1_hit_blocks=1,
                local_g2_hit_blocks=1,
                remote_blocks_completed=2,
            ),
            _request(
                request_id="request-000001",
                cacheable_prompt_blocks=6,
                g1_hit_blocks=2,
                local_g2_hit_blocks=1,
                remote_blocks_completed=1,
                remote_blocks_planned=1,
            ),
        ],
        transfers=[_transfer()],
        requested_remote_ratio=0.5,
        expected_request_count=2,
        expected_output_tokens=64,
    )

    assert summary["metrics"]["cache_hits"] == {
        "cacheable_prompt_blocks": 10,
        "g1": {"hit_blocks": 3, "hit_rate": 0.3},
        "local_g2": {"hit_blocks": 2, "hit_rate": 0.2},
        "remote_g2": {"hit_blocks": 3, "hit_rate": 0.3},
        "aggregated_g2": {"hit_blocks": 5, "hit_rate": 0.5},
        "any_cache": {"hit_blocks": 8, "hit_rate": 0.8},
        "misses": {"hit_blocks": 2, "hit_rate": 0.2},
    }


def test_metrics_report_transfer_volume_and_bandwidth() -> None:
    summary = summarize(
        requests=[_request()],
        transfers=[
            _transfer(
                plan_id="plan-1",
                completion_latency_ns=2_000,
                transfer_bytes=8_000,
            ),
            _transfer(
                plan_id="plan-2",
                completion_latency_ns=4_000,
                transfer_bytes=8_000,
            ),
        ],
        requested_remote_ratio=0.5,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    transfer_metrics = summary["metrics"]["remote_g2_transfer"]
    assert transfer_metrics["completed_blocks"] == 4
    assert transfer_metrics["transferred_bytes"] == 16_000
    assert transfer_metrics["bandwidth_bytes_per_second"] == {
        "count": 2,
        "avg": 3_000_000_000.0,
        "p50": 3_000_000_000.0,
        "p90": pytest.approx(3_800_000_000.0),
        "p99": pytest.approx(3_980_000_000.0),
    }


def test_transfer_metrics_serialize_canonical_bandwidth() -> None:
    transfer = _transfer(
        completion_latency_ns=300,
        transfer_bytes=12,
    )

    assert transfer.bandwidth_bytes_per_second == 40_000_000.0
    assert transfer.to_csv_row()["bandwidth_bytes_per_second"] == 40_000_000.0


def test_transfer_metrics_use_native_json_and_csv_checksum_semantics() -> None:
    transfer = _transfer()

    assert transfer.to_dict() == {
        "plan_id": "plan-1",
        "request_id": "request-000000",
        "source_worker_id": 0,
        "target_worker_id": 1,
        "status": "completed",
        "remote_blocks_planned": 2,
        "remote_blocks_completed": 2,
        "transfer_bytes": 8192,
        "start_wall_time_ns": 1_000,
        "completion_wall_time_ns": 1_090,
        "completion_latency_ns": 90,
        "bandwidth_bytes_per_second": pytest.approx(91_022_222_222.22223),
        "checksum_matches": None,
    }
    assert transfer.to_csv_row()["start_wall_time_ns"] == 1_000
    assert transfer.to_csv_row()["completion_wall_time_ns"] == 1_090
    assert transfer.to_csv_row()["checksum_matches"] == "not_checked"


@pytest.mark.parametrize("completion_latency_ns", [None, 0, -1])
def test_missing_or_nonpositive_transfer_duration_is_not_zero_bandwidth(
    completion_latency_ns: int | None,
) -> None:
    summary = summarize(
        requests=[_request()],
        transfers=[_transfer(completion_latency_ns=completion_latency_ns)],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    transfer_metrics = summary["metrics"]["remote_g2_transfer"]
    assert transfer_metrics["completed_blocks"] == 2
    assert transfer_metrics["transferred_bytes"] == 8192
    assert transfer_metrics["bandwidth_bytes_per_second"]["count"] == 0
    assert transfer_metrics["bandwidth_bytes_per_second"]["avg"] is None

    transfer = _transfer(completion_latency_ns=completion_latency_ns)
    assert transfer.bandwidth_bytes_per_second is None
    assert transfer.to_csv_row()["bandwidth_bytes_per_second"] is None


def test_empty_metrics_has_stable_shape() -> None:
    assert empty_metrics() == {
        "ttft_ms": {
            "count": 0,
            "avg": None,
            "p50": None,
            "p90": None,
            "p99": None,
        },
        "tpot_ms": {
            "count": 0,
            "avg": None,
            "p50": None,
            "p90": None,
            "p99": None,
        },
        "target_generation": {
            "request_latency_ms": {
                "count": 0,
                "avg": None,
                "p50": None,
                "p90": None,
                "p99": None,
            },
            "output_rate_tokens_per_second": {
                "count": 0,
                "avg": None,
                "p50": None,
                "p90": None,
                "p99": None,
            },
        },
        "cache_hits": {
            "cacheable_prompt_blocks": 0,
            "g1": {"hit_blocks": 0, "hit_rate": None},
            "local_g2": {"hit_blocks": 0, "hit_rate": None},
            "remote_g2": {"hit_blocks": 0, "hit_rate": None},
            "aggregated_g2": {"hit_blocks": 0, "hit_rate": None},
            "any_cache": {"hit_blocks": 0, "hit_rate": None},
            "misses": {"hit_blocks": 0, "hit_rate": None},
        },
        "remote_g2_transfer": {
            "completed_blocks": 0,
            "transferred_bytes": 0,
            "bandwidth_bytes_per_second": {
                "count": 0,
                "avg": None,
                "p50": None,
                "p90": None,
                "p99": None,
            },
        },
        "bottleneck_indicators": {
            "ttft_to_request_latency": None,
            "transfer_span_to_ttft": None,
            "remote_to_all_g2_hits": None,
            "cache_miss_rate": None,
        },
    }


@pytest.mark.parametrize(
    ("request_metric", "transfer_metric", "failure"),
    [
        (_request(worker_ttft_ns=None), _transfer(), "missing worker TTFT"),
        (_request(output_tokens=31), _transfer(), "expected 32 output tokens"),
        (
            _request(first_token_matches=False),
            _transfer(),
            "first output token mismatch",
        ),
        (_request(status="failed"), _transfer(), "request status failed"),
        (
            _request(remote_blocks_planned=0, remote_blocks_completed=0),
            _transfer(remote_blocks_planned=0, remote_blocks_completed=0),
            "no remote blocks were planned",
        ),
        (
            _request(remote_blocks_completed=1),
            _transfer(remote_blocks_completed=1),
            "completed 1 of 2 remote blocks",
        ),
        (_request(), _transfer(status="failed"), "transfer status failed"),
        (_request(), _transfer(checksum_matches=False), "checksum mismatch"),
    ],
)
def test_summary_fails_closed_on_incomplete_or_incorrect_results(
    request_metric: RequestMetrics,
    transfer_metric: TransferMetrics,
    failure: str,
) -> None:
    summary = summarize(
        requests=[request_metric],
        transfers=[transfer_metric],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["correctness"]["passed"] is False
    assert any(failure in message for message in summary["correctness"]["failures"])


def test_summary_allows_later_cross_worker_token_divergence() -> None:
    summary = summarize(
        requests=[_request(outputs_match=False, first_token_matches=True)],
        transfers=[_transfer()],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["correctness"] == {"passed": True, "failures": []}


@pytest.mark.parametrize(
    ("overrides", "failure"),
    [
        ({"cacheable_prompt_blocks": -1}, "cacheable prompt blocks -1"),
        ({"cacheable_prompt_blocks": 0}, "no cacheable prompt blocks"),
        ({"g1_hit_blocks": -1}, "G1 hit blocks -1"),
        ({"local_g2_hit_blocks": -1}, "local G2 hit blocks -1"),
        ({"remote_blocks_completed": -1}, "remote G2 hit blocks -1"),
        (
            {
                "cacheable_prompt_blocks": 3,
                "g1_hit_blocks": 1,
                "local_g2_hit_blocks": 1,
                "remote_blocks_completed": 2,
            },
            "cache hits 4 exceed 3 cacheable prompt blocks",
        ),
    ],
)
def test_summary_fails_closed_on_invalid_cache_evidence(
    overrides: dict[str, object],
    failure: str,
) -> None:
    summary = summarize(
        requests=[_request(**overrides)],
        transfers=[_transfer()],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    assert summary["correctness"]["passed"] is False
    assert any(
        message.startswith("request request-000000:") and failure in message
        for message in summary["correctness"]["failures"]
    )


def test_csv_rows_have_stable_scalar_fields() -> None:
    request_row = _request().to_csv_row()
    transfer_row = _transfer().to_csv_row()

    assert request_row["request_id"] == "request-000000"
    assert request_row["itl_mean_ns"] == 6.0
    assert request_row["tpot_ns"] == 6.0
    assert request_row["cacheable_prompt_blocks"] == 4
    assert request_row["g1_hit_blocks"] == 1
    assert request_row["g1_hit_rate"] == 0.25
    assert request_row["local_g2_hit_blocks"] == 1
    assert request_row["local_g2_hit_rate"] == 0.25
    assert request_row["remote_g2_hit_blocks"] == 2
    assert request_row["remote_g2_hit_rate"] == 0.5
    assert request_row["aggregated_g2_hit_blocks"] == 3
    assert request_row["aggregated_g2_hit_rate"] == 0.75
    assert request_row["outputs_match"] is True
    assert transfer_row["plan_id"] == "plan-1"
    assert transfer_row["checksum_matches"] == "not_checked"


def test_summary_keeps_worker_ttft_separate_from_coordinator_latency() -> None:
    summary = summarize(
        requests=[_request(worker_ttft_ns=10, coordinator_latency_ns=100)],
        transfers=[_transfer()],
        requested_remote_ratio=1.0,
        expected_request_count=1,
        expected_output_tokens=32,
    )

    request_stats = summary["requests"]
    assert request_stats["worker_ttft_ns"]["mean"] == 10.0
    assert request_stats["coordinator_latency_ns"]["mean"] == 100.0
