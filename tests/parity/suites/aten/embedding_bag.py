# SPDX-License-Identifier: BSD-3-Clause
"""Valid dense bag calls only. Invalid backward metadata belongs in the Rust tests."""

from suites.aten_ops import T, V, call


def bags():
    ids = V([1, 1, 0, 2, 3, 2])
    offsets = V([0, 2, 2, 3, 6])
    for mode in range(3):
        for samples in ([None, T([6], "float64")] if mode == 0 else [None]):
            shared = dict(indices=ids, offsets=offsets, scale_grad_by_freq=False,
                          mode=mode, sparse=False, per_sample_weights=samples, include_last_offset=True)
            for op in ("embedding_bag", "embedding_bag.padding_idx", "_embedding_bag", "_embedding_bag_forward_only"):
                kwargs = {} if op == "embedding_bag" else dict(padding_idx=0)
                yield call(op, "cpu", weight=T([4, 3], "float64"), **shared, **kwargs)
    grad = T([4, 3], "float64")
    mapping = V([0, 0, 2, 3, 3, 3])
    args = dict(grad=grad, indices=ids, offset2bag=mapping, bag_size=V([0, 0, 0, 0]),
                maximum_indices=V([0, 0, 0, 0]), num_weights=4, scale_grad_by_freq=False,
                mode=0, per_sample_weights=T([6], "float64"), padding_idx=0)
    yield call("_embedding_bag_backward", "cpu", offsets=offsets, sparse=False, **args)
    yield call("_embedding_bag_dense_backward", "cpu", **args)
    yield call("_embedding_bag_per_sample_weights_backward", "cpu", grad=grad, weight=T([4, 3], "float64"),
               indices=ids, offsets=offsets, offset2bag=mapping, mode=0, padding_idx=0)
