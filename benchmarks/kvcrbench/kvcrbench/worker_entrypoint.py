# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import sys

from benchmarks.kvcrbench.kvcrbench.worker import entrypoint as _entrypoint

if __name__ == "__main__":
    _entrypoint.run_worker()
else:
    sys.modules[__name__] = _entrypoint
