# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence

import pytest

from benchmarks.kvcrbench.kvcrbench.artifacts.results import (
    finalize_result_artifacts,
)
from benchmarks.kvcrbench.kvcrbench.metrics import (
    TransferMetrics,
    aggregate_transfer_metrics,
    empty_transfer_metrics,
)


def _transfer() -> TransferMetrics:
    return TransferMetrics(
        plan_id="plan-0",
        request_id="request-0",
        source_worker_id=0,
        target_worker_id=1,
        remote_blocks_planned=2,
        remote_blocks_completed=2,
        transfer_bytes=1024,
        start_wall_time_ns=1_000,
        completion_wall_time_ns=1_100,
        completion_latency_ns=100,
        checksum_matches=True,
        status="completed",
    )


def _summary(
    *,
    transfers: object = None,
    failures: Sequence[str] = (),
) -> dict[str, object]:
    summary: dict[str, object] = {
        "correctness": {
            "passed": not failures,
            "failures": list(failures),
        }
    }
    if transfers is not None:
        summary["transfers"] = transfers
    return summary


class _Artifacts:
    def __init__(
        self,
        *,
        transfer_errors: Sequence[BaseException | None] = (),
        summary_errors: Sequence[BaseException | None] = (),
    ) -> None:
        self.transfer_errors = list(transfer_errors)
        self.summary_errors = list(summary_errors)
        self.calls: list[tuple[str, object]] = []

    def write_transfer_metrics(
        self,
        transfers: Sequence[TransferMetrics],
        aggregate: dict[str, object],
    ) -> None:
        self.calls.append(("transfer", aggregate))
        error = self.transfer_errors.pop(0) if self.transfer_errors else None
        if error is not None:
            raise error

    def write_summary(self, summary: dict[str, object]) -> None:
        self.calls.append(("summary", tuple(_failures(summary))))
        error = self.summary_errors.pop(0) if self.summary_errors else None
        if error is not None:
            raise error


class _Reporter:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def failed(self, error: BaseException | str) -> None:
        self.errors.append(str(error))


def _failures(summary: dict[str, object]) -> list[str]:
    correctness = summary["correctness"]
    assert isinstance(correctness, dict)
    failures = correctness["failures"]
    assert isinstance(failures, list)
    return failures


def test_finalizer_writes_transfer_before_summary_with_equal_aggregate() -> None:
    transfer = _transfer()
    aggregate = aggregate_transfer_metrics((transfer,))
    summary = _summary(transfers=aggregate)
    artifacts = _Artifacts()

    result = finalize_result_artifacts(artifacts, summary, (transfer,), _Reporter(), 0)

    assert result.status == 0
    assert result.errors == ()
    assert [name for name, _ in artifacts.calls] == ["transfer", "summary"]
    assert artifacts.calls[0][1] == summary["transfers"]


@pytest.mark.parametrize(
    ("transfers", "expected"),
    [
        ((), empty_transfer_metrics()),
        ((_transfer(),), aggregate_transfer_metrics((_transfer(),))),
    ],
)
def test_finalizer_repairs_missing_aggregate_and_records_schema_failure(
    transfers: tuple[TransferMetrics, ...],
    expected: dict[str, object],
) -> None:
    summary = _summary()
    artifacts = _Artifacts()
    reporter = _Reporter()

    result = finalize_result_artifacts(artifacts, summary, transfers, reporter, 0)

    assert summary["transfers"] == expected
    assert _failures(summary) == ["transfer aggregate schema: missing or malformed"]
    assert result.status == 2
    assert result.errors == ("transfer aggregate schema: missing or malformed",)
    assert reporter.errors == ["transfer aggregate schema: missing or malformed"]


def test_finalizer_repairs_malformed_aggregate_without_empty_evidence() -> None:
    transfer = _transfer()
    summary = _summary(transfers={"transfer_count": "invalid"})
    artifacts = _Artifacts()

    finalize_result_artifacts(artifacts, summary, (transfer,), _Reporter(), 2)

    expected = aggregate_transfer_metrics((transfer,))
    assert summary["transfers"] == expected
    assert artifacts.calls[0] == ("transfer", expected)


def test_finalizer_rejects_type_coercing_aggregate_values() -> None:
    transfer = _transfer()
    malformed = aggregate_transfer_metrics((transfer,))
    transfer_count = malformed["transfer_count"]
    assert isinstance(transfer_count, dict)
    transfer_count["total"] = True
    summary = _summary(transfers=malformed)

    result = finalize_result_artifacts(
        _Artifacts(), summary, (transfer,), _Reporter(), 0
    )

    repaired = summary["transfers"]
    assert isinstance(repaired, dict)
    repaired_count = repaired["transfer_count"]
    assert isinstance(repaired_count, dict)
    assert type(repaired_count["total"]) is int
    assert result.status == 2
    assert result.errors == ("transfer aggregate schema: missing or malformed",)


@pytest.mark.parametrize(("status", "expected"), [(0, 2), (2, 2), (130, 130)])
def test_finalizer_transfer_failure_preserves_primary_status(
    status: int,
    expected: int,
) -> None:
    summary = _summary(
        transfers=empty_transfer_metrics(),
        failures=("primary failure",),
    )
    artifacts = _Artifacts(transfer_errors=(OSError("transfer disk failed"),))
    reporter = _Reporter()

    result = finalize_result_artifacts(artifacts, summary, (), reporter, status)

    assert result.status == expected
    assert _failures(summary) == [
        "primary failure",
        "transfer metrics artifact: transfer disk failed",
    ]
    assert reporter.errors == ["transfer disk failed"]
    assert [name for name, _ in artifacts.calls] == ["transfer", "summary"]


def test_finalizer_transfer_interrupt_persists_summary_and_returns_130() -> None:
    summary = _summary(transfers=empty_transfer_metrics())
    artifacts = _Artifacts(transfer_errors=(KeyboardInterrupt(),))
    reporter = _Reporter()

    result = finalize_result_artifacts(artifacts, summary, (), reporter, 0)

    assert result.status == 130
    assert result.errors == ("transfer metrics artifact: interrupted",)
    assert _failures(summary) == ["transfer metrics artifact: interrupted"]
    assert reporter.errors == ["transfer metrics artifact interrupted"]
    assert [name for name, _ in artifacts.calls] == ["transfer", "summary"]


def test_finalizer_retries_summary_once_after_recording_one_shot_failure() -> None:
    summary = _summary(transfers=empty_transfer_metrics())
    artifacts = _Artifacts(summary_errors=(OSError("summary disk failed"), None))
    reporter = _Reporter()

    result = finalize_result_artifacts(artifacts, summary, (), reporter, 0)

    assert result.status == 2
    assert result.errors == ("summary artifact: summary disk failed",)
    assert _failures(summary) == ["summary artifact: summary disk failed"]
    assert reporter.errors == ["summary disk failed"]
    assert [name for name, _ in artifacts.calls] == [
        "transfer",
        "summary",
        "summary",
    ]


@pytest.mark.parametrize(
    ("summary_errors", "expected_errors", "expected_calls"),
    [
        (
            (KeyboardInterrupt(), None),
            ("summary artifact: interrupted",),
            3,
        ),
        (
            (KeyboardInterrupt(), KeyboardInterrupt()),
            (
                "summary artifact: interrupted",
                "summary artifact retry: interrupted",
            ),
            3,
        ),
    ],
)
def test_finalizer_summary_interrupts_return_130_without_escaping(
    summary_errors: tuple[BaseException | None, ...],
    expected_errors: tuple[str, ...],
    expected_calls: int,
) -> None:
    summary = _summary(transfers=empty_transfer_metrics())
    artifacts = _Artifacts(summary_errors=summary_errors)

    result = finalize_result_artifacts(artifacts, summary, (), _Reporter(), 0)

    assert result.status == 130
    assert result.errors == expected_errors
    assert len(artifacts.calls) == expected_calls


def test_finalizer_summary_retry_interrupt_returns_130_without_escaping() -> None:
    summary = _summary(transfers=empty_transfer_metrics())
    artifacts = _Artifacts(
        summary_errors=(OSError("summary disk failed"), KeyboardInterrupt())
    )

    result = finalize_result_artifacts(artifacts, summary, (), _Reporter(), 0)

    assert result.status == 130
    assert result.errors == (
        "summary artifact: summary disk failed",
        "summary artifact retry: interrupted",
    )
    assert _failures(summary) == [
        "summary artifact: summary disk failed",
        "summary artifact retry: interrupted",
    ]
    assert len(artifacts.calls) == 3


@pytest.mark.parametrize(("status", "expected"), [(0, 2), (2, 2), (130, 130)])
def test_finalizer_repeated_summary_failure_never_raises_or_retries_thrice(
    status: int,
    expected: int,
) -> None:
    summary = _summary(
        transfers=empty_transfer_metrics(),
        failures=("primary failure",),
    )
    artifacts = _Artifacts(
        summary_errors=(
            OSError("summary disk failed"),
            OSError("summary retry failed"),
        )
    )
    reporter = _Reporter()

    result = finalize_result_artifacts(artifacts, summary, (), reporter, status)

    assert result.status == expected
    assert result.errors == (
        "summary artifact: summary disk failed",
        "summary artifact retry: summary retry failed",
    )
    assert _failures(summary) == [
        "primary failure",
        "summary artifact: summary disk failed",
        "summary artifact retry: summary retry failed",
    ]
    assert reporter.errors == [
        "summary disk failed",
        "summary retry failed",
    ]
    assert [name for name, _ in artifacts.calls] == [
        "transfer",
        "summary",
        "summary",
    ]
