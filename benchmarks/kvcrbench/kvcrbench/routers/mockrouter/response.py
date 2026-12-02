# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import Any

from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.errors import (
    MockRouterHarnessFailure,
)


def validate_generation_response(response: dict[str, Any]) -> None:
    for name in ("input", "output"):
        value = response.get(name)
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("text"), str)
            or not isinstance(value.get("token_ids"), list)
            or any(
                not isinstance(token, int) or isinstance(token, bool)
                for token in value["token_ids"]
            )
        ):
            raise MockRouterHarnessFailure(f"worker returned invalid {name}")
    if not isinstance(response.get("token_timestamps_ns"), list):
        raise MockRouterHarnessFailure("worker returned invalid token timestamps")
    if not isinstance(response.get("generation_start_ns"), int):
        raise MockRouterHarnessFailure("worker omitted generation start")


__all__ = ("validate_generation_response",)
