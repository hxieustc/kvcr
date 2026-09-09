# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations


def canonical_router_name(router: str) -> str:
    return router


def load_router_class(router: str):
    canonical = canonical_router_name(router)
    if canonical == "mockrouter":
        from benchmarks.kvccbench.kvccbench.routers.mockrouter.execution_router import (
            MockRouterExecutionRouter,
        )

        return MockRouterExecutionRouter
    if canonical == "dynamo":
        from benchmarks.kvccbench.kvccbench.routers.dynamo.execution_router import (
            DynamoExecutionRouter,
        )

        return DynamoExecutionRouter
    raise ValueError(f"unknown router: {router}")
