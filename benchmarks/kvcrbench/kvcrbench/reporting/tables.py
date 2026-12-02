# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Collection, Sequence


def render_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_aligned: Collection[int] = (),
) -> str:
    cells = [list(headers), *[list(row) for row in rows]]
    widths = [max(len(row[index]) for row in cells) for index in range(len(headers))]
    aligned = set(right_aligned)

    def render_row(row: Sequence[str]) -> str:
        rendered = []
        for index, value in enumerate(row):
            if index in aligned:
                rendered.append(value.rjust(widths[index]))
            else:
                rendered.append(value.ljust(widths[index]))
        return "  ".join(rendered).rstrip()

    return "\n".join([title, render_row(headers), *map(render_row, rows)])


def render_dashboard_rows(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_aligned: Collection[int] = (),
) -> str:
    return render_table("", headers, rows, right_aligned=right_aligned).removeprefix(
        "\n"
    )
