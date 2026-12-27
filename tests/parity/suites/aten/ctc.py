# SPDX-License-Identifier: BSD-3-Clause
"""Use equal lengths so all entries in the reference alpha table are initialized."""
from suites.aten_ops import T, V, call


def alignments():
    for tensor in (False, True):
        lengths = V if tensor else list
        args = dict(log_probs=T([4, 2, 3], "float64"), targets=V([[1, 2], [2, 1]]),
                    input_lengths=lengths([4, 4]), target_lengths=lengths([2, 2]),
                    blank=0, zero_infinity=False)
        yield call("ctc_loss.Tensor" if tensor else "ctc_loss.IntList", "cpu", reduction=1, **args)
        yield call("_ctc_loss.Tensor" if tensor else "_ctc_loss", "cpu", **args)
        yield call("_ctc_loss_backward.Tensor" if tensor else "_ctc_loss_backward", "cpu",
                   grad=T([2], "float64"), neg_log_likelihood=T([2], "float64"),
                   log_alpha=T([2, 4, 5], "float64"), **args)
