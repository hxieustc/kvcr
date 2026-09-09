# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from benchmarks.kvccbench.kvccbench.metrics import (
    TransferMetrics,
    aggregate_transfer_metrics,
)


class ResultArtifacts(Protocol):
    def write_transfer_metrics(
        self,
        transfers: Sequence[TransferMetrics],
        aggregate: dict[str, object],
    ) -> None: ...

    def write_summary(self, summary: dict[str, object]) -> None: ...


class FailureReporter(Protocol):
    def failed(self, error: BaseException | str) -> None: ...


@dataclass(frozen=True)
class ArtifactFinalizationResult:
    status: int
    errors: tuple[str, ...]


def finalize_result_artifacts(
    artifacts: ResultArtifacts,
    summary: dict[str, object],
    transfers: Sequence[TransferMetrics],
    reporter: FailureReporter,
    status: int,
) -> ArtifactFinalizationResult:
    errors: list[str] = []
    aggregate = aggregate_transfer_metrics(transfers)
    if not _strict_equal(summary.get("transfers"), aggregate):
        message = "transfer aggregate schema: missing or malformed"
        summary["transfers"] = aggregate
        _record_failure(summary, message)
        reporter.failed(message)
        errors.append(message)
        status = _failure_status(status)

    try:
        artifacts.write_transfer_metrics(transfers, aggregate)
    except KeyboardInterrupt:
        message = "transfer metrics artifact: interrupted"
        _record_failure(summary, message)
        reporter.failed("transfer metrics artifact interrupted")
        errors.append(message)
        status = 130
    except Exception as error:
        message = f"transfer metrics artifact: {error}"
        _record_failure(summary, message)
        reporter.failed(error)
        errors.append(message)
        status = _failure_status(status)

    try:
        artifacts.write_summary(summary)
    except KeyboardInterrupt:
        message = "summary artifact: interrupted"
        _record_failure(summary, message)
        reporter.failed("summary artifact interrupted")
        errors.append(message)
        status = 130
        try:
            artifacts.write_summary(summary)
        except KeyboardInterrupt:
            retry_message = "summary artifact retry: interrupted"
            _record_failure(summary, retry_message)
            reporter.failed("summary artifact retry interrupted")
            errors.append(retry_message)
        except Exception as retry_error:
            retry_message = f"summary artifact retry: {retry_error}"
            _record_failure(summary, retry_message)
            reporter.failed(retry_error)
            errors.append(retry_message)
    except Exception as error:
        message = f"summary artifact: {error}"
        _record_failure(summary, message)
        reporter.failed(error)
        errors.append(message)
        status = _failure_status(status)
        try:
            artifacts.write_summary(summary)
        except KeyboardInterrupt:
            retry_message = "summary artifact retry: interrupted"
            _record_failure(summary, retry_message)
            reporter.failed("summary artifact retry interrupted")
            errors.append(retry_message)
            status = 130
        except Exception as retry_error:
            retry_message = f"summary artifact retry: {retry_error}"
            _record_failure(summary, retry_message)
            reporter.failed(retry_error)
            errors.append(retry_message)

    return ArtifactFinalizationResult(status=status, errors=tuple(errors))


def _record_failure(summary: dict[str, object], message: str) -> None:
    correctness = summary.setdefault("correctness", {})
    if not isinstance(correctness, dict):
        correctness = {}
        summary["correctness"] = correctness
    failures = correctness.setdefault("failures", [])
    if not isinstance(failures, list):
        failures = []
        correctness["failures"] = failures
    failures.append(message)
    correctness["passed"] = False


def _failure_status(status: int) -> int:
    return 2 if status == 0 else status


def _strict_equal(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _strict_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _strict_equal(left_item, right_item)
            for left_item, right_item in zip(left, right)
        )
    return left == right
