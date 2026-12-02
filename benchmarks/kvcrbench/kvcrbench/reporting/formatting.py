# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
import textwrap
from collections.abc import Mapping, Sequence

UNAVAILABLE = "n/a"
DASHBOARD_WIDTH = 96
MAJOR_RULE = "=" * DASHBOARD_WIDTH
SECTION_RULE = "-" * DASHBOARD_WIDTH
MIB = 1024 * 1024
MAX_TERMINAL_CELL_MAGNITUDE = 1e18
MAX_UINT64 = 2**64 - 1


def render_dashboard(title: str, blocks: Sequence[str]) -> str:
    return "\n".join(
        (
            title,
            MAJOR_RULE,
            "\n\n".join(blocks),
            MAJOR_RULE,
        )
    )


def render_dashboard_section(title: str, body: str) -> str:
    return "\n".join((title, SECTION_RULE, body))


def mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return value
    return {}


def nested(mapping_value: Mapping[str, object], *keys: str) -> object:
    value: object = mapping_value
    for key in keys:
        current = mapping(value)
        if key not in current:
            return None
        value = current[key]
    return value


def display_number(value: object, digits: int = 2) -> str:
    number = finite_number(value)
    if number is None:
        return UNAVAILABLE
    return format_number(number, digits)


def format_number(value: int | float, digits: int) -> str:
    fixed = f"{value:.{digits}f}"
    if len(fixed) <= 12:
        return fixed
    return f"{value:.{digits}e}"


def display_rate(value: object) -> str:
    number = finite_number(value)
    if number is None or not 0 <= number <= 1:
        return UNAVAILABLE
    return f"{format_number(number * 100, 1)}%"


def display_nonnegative_percent(value: object) -> str:
    number = finite_number(value)
    if number is None or number < 0:
        return UNAVAILABLE
    return f"{format_number(number * 100, 1)}%"


def display_nonnegative_number(value: object, digits: int = 2) -> str:
    number = finite_number(value)
    if number is None or number < 0:
        return UNAVAILABLE
    return format_number(number, digits)


def display_bytes(value: object) -> str:
    if not is_integer_at_least(value, minimum=0) or finite_number(value) is None:
        return UNAVAILABLE
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    unit = units[0]
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            break
        amount /= 1024
    if unit == "B":
        return f"{amount:.0f} B"
    return f"{amount:.2f} {unit}"


def display_mib_per_second(value: object) -> str:
    return display_scaled_nonnegative(value, divisor=MIB)


def display_scaled_nonnegative(value: object, *, divisor: int) -> str:
    number = finite_number(value)
    if number is None or number < 0:
        return UNAVAILABLE
    return format_number(number / divisor, 2)


def display_milliseconds(value: object) -> str:
    return display_scaled_nonnegative(value, divisor=1_000_000)


def display_positive_milliseconds(value: object) -> str:
    number = finite_number(value)
    if number is None or number <= 0:
        return UNAVAILABLE
    return format_number(number / 1_000_000, 2)


def display_worker_id(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return UNAVAILABLE
    if not 0 <= value <= MAX_UINT64:
        return UNAVAILABLE
    return str(value)


def finite_number(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        converted = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(converted) or abs(converted) > MAX_TERMINAL_CELL_MAGNITUDE:
        return None
    return value


def display_text(value: object) -> str:
    return value if isinstance(value, str) else UNAVAILABLE


def display_completed_planned(completed: object, planned: object) -> str:
    rendered_completed = display_compact_nonnegative_integer(completed)
    rendered_planned = display_compact_nonnegative_integer(planned)
    if UNAVAILABLE in (rendered_completed, rendered_planned):
        return UNAVAILABLE
    return f"{rendered_completed} / {rendered_planned}"


def is_integer_at_least(value: object, *, minimum: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= minimum


def display_nonnegative_integer(value: object) -> str:
    if not is_integer_at_least(value, minimum=0) or finite_number(value) is None:
        return UNAVAILABLE
    return str(value)


def display_compact_nonnegative_integer(value: object) -> str:
    if display_nonnegative_integer(value) == UNAVAILABLE:
        return UNAVAILABLE
    assert isinstance(value, int)
    if len(str(value)) <= 6:
        return str(value)
    return f"{value:.0e}"


def display_with_unit(value: str, unit: str) -> str:
    if value == UNAVAILABLE:
        return value
    return f"{value} {unit}"


def display_blocks(transfer: object) -> str:
    completed = display_number(getattr(transfer, "remote_blocks_completed", None), 0)
    planned = display_number(getattr(transfer, "remote_blocks_planned", None), 0)
    if UNAVAILABLE in (completed, planned):
        return UNAVAILABLE
    return f"{completed}/{planned}"


def display_checksum(value: object) -> str:
    if value is True:
        return "passed"
    if value is False:
        return "failed"
    return "not checked"


def render_failures(failures: Sequence[object]) -> str:
    lines = []
    for index, failure in enumerate(failures, start=1):
        prefix = f"{index}. "
        wrapped = textwrap.wrap(
            display_text(failure),
            width=DASHBOARD_WIDTH,
            initial_indent=prefix,
            subsequent_indent=" " * len(prefix),
        )
        lines.extend(wrapped or [f"{prefix}{UNAVAILABLE}"])
    return render_dashboard_section(f"FAILURES ({len(failures)})", "\n".join(lines))
