# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from benchmarks.kvcrbench.kvcrbench.transfer.protocol import (
    PEER_MESSAGE_PREFIX,
    PROBE_PREFIX,
    ROUTER_MESSAGE_PREFIX,
)


def emit(operation: str, **fields: Any) -> None:
    record = {
        "operation": operation,
        "worker": os.environ["KVCR_TEST_WORKER"],
        "ts_ns": time.monotonic_ns(),
        **fields,
    }
    print(PROBE_PREFIX + json.dumps(record, sort_keys=True), flush=True)


def emit_router_message(direction: str, message: str, **fields: Any) -> None:
    record = {"direction": direction, "message": message, **fields}
    print(
        ROUTER_MESSAGE_PREFIX + json.dumps(record, sort_keys=True, default=repr),
        flush=True,
    )


def emit_peer_message(**fields: Any) -> None:
    print(
        PEER_MESSAGE_PREFIX + json.dumps(fields, sort_keys=True, default=repr),
        flush=True,
    )


def apply_worker_cache_environment(
    env: dict[str, str],
    *,
    logs_dir: str | os.PathLike[str],
    worker_index: int,
) -> None:
    cache_root = Path(logs_dir) / "cache" / f"worker-{worker_index}"
    env.update(
        {
            "FLASHINFER_WORKSPACE_BASE": str(cache_root),
            "TRITON_CACHE_DIR": str(cache_root / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
        }
    )
