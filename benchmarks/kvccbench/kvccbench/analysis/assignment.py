# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path


def analyze_assignment_runs(
    run_dirs: Iterable[str | Path],
    output_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict[str, object]:
    profiles = [_load_profile(Path(path)) for path in run_dirs]
    groups = _group_profiles(profiles)
    result = {"profiles": profiles, "groups": groups}
    if not dry_run:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        output.joinpath("assignment_summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _write_csv(output / "assignment_profiles.csv", profiles)
        _write_csv(output / "assignment_groups.csv", groups)
    return result


def render_assignment_table(result: dict[str, object]) -> str:
    groups = result.get("groups", [])
    if not isinstance(groups, list) or not groups:
        return "No assignment groups found."
    lines = [
        "Assignment oracle by group",
        "group_id | candidates | oracle_worker | oracle_ttft_ms",
    ]
    for group in groups:
        lines.append(
            " | ".join(
                (
                    str(group["group_id"]),
                    str(group["candidate_count"]),
                    str(group["oracle_worker_id"]),
                    f"{float(group['oracle_ttft_ms']):.3f}",
                )
            )
        )
    return "\n".join(lines)


def _load_profile(run_dir: Path) -> dict[str, object]:
    summary = json.loads(run_dir.joinpath("summary.json").read_text(encoding="utf-8"))
    profile = summary.get("assignment_profile")
    if not isinstance(profile, dict) or not profile.get("enabled"):
        raise ValueError(f"{run_dir} is missing assignment_profile")
    ttft_p50_ns = _ttft_p50_ns(summary, run_dir)
    return {
        "run_dir": str(run_dir),
        "group_id": profile.get("group_id") or run_dir.name,
        "target_worker_id": profile["target_worker_id"],
        "local_tier": profile["local_tier"],
        "local_blocks": profile["local_blocks"],
        "remote_blocks": profile["remote_blocks"],
        "miss_blocks": profile["miss_blocks"],
        "cacheable_prompt_blocks": profile["cacheable_prompt_blocks"],
        "block_size": profile["block_size"],
        "ttft_ms": float(ttft_p50_ns) / 1_000_000,
    }


def _ttft_p50_ns(summary: dict[str, object], run_dir: Path) -> int | float:
    requests = summary.get("requests", {})
    if not isinstance(requests, dict):
        raise ValueError(f"{run_dir} is missing request TTFT p50")
    for key in ("ttft_ns", "worker_ttft_ns"):
        stats = requests.get(key, {})
        if isinstance(stats, dict) and isinstance(stats.get("p50"), int | float):
            return stats["p50"]
    raise ValueError(f"{run_dir} is missing request TTFT p50")


def _group_profiles(
    profiles: list[dict[str, object]],
) -> list[dict[str, object]]:
    by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for profile in profiles:
        by_group[str(profile["group_id"])].append(profile)
    rows = []
    for group_id, items in sorted(by_group.items()):
        oracle = min(items, key=lambda item: float(item["ttft_ms"]))
        rows.append(
            {
                "group_id": group_id,
                "candidate_count": len(items),
                "oracle_worker_id": oracle["target_worker_id"],
                "oracle_ttft_ms": oracle["ttft_ms"],
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


__all__ = (
    "analyze_assignment_runs",
    "render_assignment_table",
)
