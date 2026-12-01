# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from pathlib import Path


def validate_runtime_checkout(path: str | Path) -> Path:
    checkout = Path(path).resolve()
    # Workers run from this KVCR checkout against the installed vLLM package.
    if not (checkout / "benchmarks" / "kvccbench" / "kvccbench").is_dir():
        raise ValueError(f"KVCR bench checkout does not exist: {checkout}")
    return checkout


__all__ = ("validate_runtime_checkout",)
