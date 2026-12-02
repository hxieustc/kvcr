# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
import sys


def inspect(args: argparse.Namespace) -> int:
    if args.dry_run:
        print("kvcrbench inspect dry-run")
        return 0
    print(
        "kvcrbench inspect is not implemented yet; pass --dry-run for parsing.",
        file=sys.stderr,
    )
    return 2
