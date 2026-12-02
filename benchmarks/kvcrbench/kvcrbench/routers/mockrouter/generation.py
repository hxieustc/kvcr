# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def generate(
    worker: Any,
    config: Any,
    validate_generation_response: Callable[[dict[str, Any]], None],
    *,
    request_id: str,
    input_text: str,
    token_ids: list[int],
    seed: int,
    kv_transfer_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "input_text": input_text,
        "token_ids": token_ids,
        "max_tokens": config.max_output_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "seed": seed,
    }
    if kv_transfer_params is not None:
        fields["kv_transfer_params"] = kv_transfer_params
    response = worker.client.request("generate", request_id, **fields)
    validate_generation_response(response)
    return response


__all__ = ("generate",)
