# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from benchmarks.kvcrbench.kvcrbench.routers.loader import (
    canonical_router_name,
    load_router_class,
)

__all__ = ("canonical_router_name", "load_router_class")
