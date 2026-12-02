# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol


class HarnessFailure(RuntimeError):
    """A fail-closed harness validation error."""


class Closable(Protocol):
    def close(self) -> None: ...


def close_all(resources: Iterable[Closable]) -> None:
    errors: list[BaseException] = []
    for resource in reversed(tuple(resources)):
        try:
            resource.close()
        except BaseException as error:
            errors.append(error)
    if errors:
        details = "; ".join(str(error) for error in errors)
        raise HarnessFailure(f"resource cleanup failed: {details}")


__all__ = (
    "Closable",
    "HarnessFailure",
    "close_all",
)
