# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from pathlib import Path


def validate_runtime_checkout(path: str | Path) -> Path:
    checkout = Path(path).resolve()
    if not (checkout / "vllm" / "__init__.py").is_file():
        raise ValueError(f"vLLM checkout does not exist: {checkout}")
    return checkout


__all__ = ("validate_runtime_checkout",)
