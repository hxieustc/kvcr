# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import Any

from vllm.v1.core.kv_cache_utils import ExternalBlockHash


def make_router_hint(
    message_id: str,
    source_control_endpoint: str,
    block_hashes: tuple[ExternalBlockHash, ...],
) -> dict[str, Any]:
    if not source_control_endpoint:
        raise ValueError("source control endpoint must be non-empty")
    if not block_hashes:
        raise ValueError("router hint requires at least one block hash")
    return {
        "protocol_version": "0.1",
        "message_id": message_id,
        "actions": [
            {
                "action_id": "a1",
                "action_type": "kv.fetch",
                "action_version": "1.0",
                "payload": {
                    "source_control_endpoint": source_control_endpoint,
                    "block_hashes": list(block_hashes),
                },
            }
        ],
    }


__all__ = ("make_router_hint",)
