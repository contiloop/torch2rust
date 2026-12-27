# SPDX-License-Identifier: BSD-3-Clause


def aborts_on_mps(call):
    # FastFourierTransform.mm installs the supplied complex output directly
    # without resizing it. Metal aborts on the mismatched destination shape.
    args = call["args"]
    return call["op"] == "_fft_c2c.out" and args["self"]["size"] != args["out"]["size"]
