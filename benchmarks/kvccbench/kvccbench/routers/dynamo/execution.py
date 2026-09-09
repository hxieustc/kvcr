# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from benchmarks.kvccbench.kvccbench.routers.common.errors import HarnessFailure


def finish_reason(chunks: list[dict[str, object]]) -> str | None:
    reasons = [chunk.get("finish_reason") for chunk in chunks]
    return next(
        (reason for reason in reversed(reasons) if isinstance(reason, str)),
        None,
    )


def target_cache_hit_blocks(row: dict[str, object]) -> tuple[int, int]:
    values: list[int] = []
    for field in ("device_blocks", "host_pinned_extension_blocks"):
        value = row.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise HarnessFailure(f"invalid overlap field {field}: {value!r}")
        values.append(value)
    return values[0], values[1]


__all__ = (
    "finish_reason",
    "target_cache_hit_blocks",
)
