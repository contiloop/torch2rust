# SPDX-License-Identifier: BSD-3-Clause


def aborts_on_mps(call):
    # RowwisePrune.cpp assumes CPU pointers even for device tensors.
    return call["op"] == "_rowwise_prune"
