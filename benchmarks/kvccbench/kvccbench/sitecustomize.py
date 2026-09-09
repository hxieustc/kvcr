# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

if os.environ.get("KVCC_TEST_WORKER"):
    from benchmarks.kvccbench.kvccbench.worker.entrypoint import (
        ObservableControlChannel,
        ObservableKVCR,
        install_kvcc_test_metadata_bridge,
    )
    from vllm.v1.kv_offload.tiering.kvcr import manager as kvcr_manager

    kvcr_manager.KVCR = ObservableKVCR
    kvcr_manager.ZmqPeerControlChannel = ObservableControlChannel
    install_kvcc_test_metadata_bridge()
