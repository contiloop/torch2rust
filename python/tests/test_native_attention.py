# SPDX-License-Identifier: BSD-3-Clause
"""Native attention operators and special softmax aliases compared with PyTorch."""

import math

import pytest
from compare import same


@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_special_softmax(name):
    def run(m):
        x = m.arange(12, dtype=m.float32).view(3, 4).requires_grad_()
        y = getattr(m.special, name)(x, -1, dtype=m.float64)
        y.square().sum().backward()
        return y, x.grad

    same(run, works=True)


def test_masked_softmax_backward():
    def run(m):
        x = m.arange(6, dtype=m.float64).view(2, 3).requires_grad_()
        mask = m.tensor([[True, True, True], [False, True, False]])
        y = m._masked_softmax(x, mask, -1, 2)
        y[:, 0].sum().backward()
        return y, x.grad

    same(run, works=True)


@pytest.mark.parametrize("need,average", [(False, False), (True, True), (True, False)])
def test_native_mha(need, average):
    def run(m):
        def data(*shape):
            return m.arange(math.prod(shape), dtype=m.float64).reshape(shape) / 53

        x = data(2, 3, 4)
        w, b = data(12, 4), data(12)
        qkv = m._transform_bias_rescale_qkv(data(2, 3, 12), b, 2)
        mask = m.tensor([[False, False, True], [False, True, True]])
        result = m._native_multi_head_attention(
            x, x, x, 4, 2, w, b, data(4, 4), data(4), mask, need, average, 1
        )
        shared = len({part.untyped_storage().data_ptr() for part in qkv}) == 1
        return qkv, shared, result

    same(run, works=True)


@pytest.mark.parametrize("pre,gelu", [(False, False), (True, True)])
def test_native_encoder(pre, gelu):
    def run(m):
        nn = m.nn
        module = nn.modules.transformer
        m.manual_seed(314)
        layer = nn.TransformerEncoderLayer(4, 2, 8, batch_first=True, dtype=m.float64)
        attention = layer.self_attn
        src = m.arange(24, dtype=m.float64).reshape(2, 3, 4) / 7
        with m.no_grad():
            out = m._transformer_encoder_layer_fwd(
                src, 4, 2, attention.in_proj_weight, attention.in_proj_bias,
                attention.out_proj.weight, attention.out_proj.bias, gelu, pre, layer.norm1.eps,
                layer.norm1.weight, layer.norm1.bias, layer.norm2.weight, layer.norm2.bias,
                layer.linear1.weight, layer.linear1.bias, layer.linear2.weight, layer.linear2.bias,
            )
        return out, module.MultiheadAttention is nn.MultiheadAttention, module.Tensor is m.Tensor

    same(run, works=True)
