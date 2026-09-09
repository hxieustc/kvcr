# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations


class MockRouterHarnessFailure(RuntimeError):
    pass


__all__ = ("MockRouterHarnessFailure",)
