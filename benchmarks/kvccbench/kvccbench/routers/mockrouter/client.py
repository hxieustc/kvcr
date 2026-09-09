# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import socket
from typing import Any

from benchmarks.kvccbench.kvccbench.routers.mockrouter.errors import (
    MockRouterHarnessFailure,
)


class AgentClient:
    def __init__(self, host: str, port: int, *, timeout_s: float = 180.0) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s

    def request(
        self,
        operation: str,
        request_id: str,
        **fields: Any,
    ) -> dict[str, Any]:
        payload = {
            "operation": operation,
            "request_id": request_id,
            **fields,
        }
        try:
            with socket.create_connection(
                (self.host, self.port),
                timeout=self.timeout_s,
            ) as connection:
                connection.settimeout(self.timeout_s)
                stream = connection.makefile("rwb")
                stream.write((json.dumps(payload, ensure_ascii=False) + "\n").encode())
                stream.flush()
                line = stream.readline()
        except OSError as error:
            raise MockRouterHarnessFailure(
                f"worker agent request failed at {self.host}:{self.port}: {error}"
            ) from error
        if not line:
            raise MockRouterHarnessFailure("worker agent returned an empty response")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as error:
            raise MockRouterHarnessFailure(
                "worker agent returned invalid JSON"
            ) from error
        if not isinstance(response, dict):
            raise MockRouterHarnessFailure("worker agent response is not an object")
        if response.get("request_id") != request_id:
            raise MockRouterHarnessFailure("worker agent response request ID mismatch")
        if response.get("ok") is not True:
            raise MockRouterHarnessFailure(
                f"worker agent rejected {operation}: {response.get('error')}"
            )
        return response


__all__ = ("AgentClient",)
