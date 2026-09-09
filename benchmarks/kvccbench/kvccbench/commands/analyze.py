# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
import sys


def analyze(args: argparse.Namespace) -> int:
    from benchmarks.kvccbench.kvccbench.analysis import (
        analyze_assignment_runs,
        analyze_runs,
        render_compact_table,
    )
    from benchmarks.kvccbench.kvccbench.analysis.assignment import (
        render_assignment_table,
    )
    from benchmarks.kvccbench.kvccbench.analysis.io import load_run_paths

    try:
        if args.mode == "assignment":
            result = analyze_assignment_runs(
                load_run_paths(args.runs_file),
                args.output_dir,
                dry_run=args.dry_run,
            )
            table = render_assignment_table(result)
        else:
            result = analyze_runs(
                args.runs_file,
                args.output_dir,
                dry_run=args.dry_run,
            )
            table = render_compact_table(result)
    except (OSError, ValueError) as error:
        print(f"kvccbench analysis error: {error}", file=sys.stderr)
        return 2
    print(table)
    if args.dry_run:
        print("Dry run: analysis outputs were not written.")
    else:
        print(f"Analysis written to {args.output_dir}")
    return 0
