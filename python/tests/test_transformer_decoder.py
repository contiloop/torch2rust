# SPDX-License-Identifier: BSD-3-Clause
"""Compare the decoder and the complete transformer with PyTorch."""

import io

import pytest
import torch
import torch2rust
from compare import check, same


def model(m, kind, batch_first, norm_first, dtype):
    m.manual_seed(317)
    opts = dict(dim_feedforward=9, dropout=0.0, batch_first=batch_first, norm_first=norm_first,
                activation="gelu" if norm_first else "relu", bias=not norm_first, device="cpu", dtype=dtype)
    if kind == "transformer":
        return m.nn.Transformer(4, 2, 1, 2, **opts)
    layer = m.nn.TransformerDecoderLayer(4, 2, **opts)
    if kind == "layer":
        return layer
    return m.nn.TransformerDecoder(layer, 2, m.nn.LayerNorm(4, dtype=dtype))


def run(m, kind, batch_first, norm_first, unbatched):
    dtype = m.float64 if norm_first else m.float32
    net = model(m, kind, batch_first, norm_first, dtype)

    def inputs(length):
        shape = (length, 4) if unbatched else ((2, length, 4) if batch_first else (length, 2, 4))
        return m.randn(shape, dtype=dtype, requires_grad=True)

    src, tgt = inputs(5), inputs(3)
    mask = m.nn.Transformer.generate_square_subsequent_mask(3, device="cpu", dtype=dtype)
    memory = m.tensor([[False, False, True, False, True]] * 3)
    padding = m.tensor([False, False, False, True, True])
    if not unbatched:
        padding = m.stack([padding, padding])
    opts = dict(tgt_mask=mask, memory_mask=memory, memory_key_padding_mask=padding)
    if kind == "layer":
        opts["tgt_is_causal"] = True
    if kind == "transformer":
        opts.update(src_key_padding_mask=padding, src_mask=m.ones((5, 5), dtype=m.bool).triu(1))
        out = net(src, tgt, **opts)
    else:
        out = net(tgt, src, **opts)
    out[..., 0].sum().backward()
    grads = {name: p.grad for name, p in net.named_parameters()}
    assert all(g is not None for g in grads.values())
    return repr(net), net.state_dict(), mask, out, src.grad, tgt.grad, grads


@pytest.mark.parametrize("kind", ["layer", "decoder", "transformer"])
@pytest.mark.parametrize("layout", [(True, False, False), (False, True, False), (True, True, True)])
def test_decoder(kind, layout):
    same(lambda m: run(m, kind, *layout), works=True)


def invalid(m, case):
    if case == "activation":
        return m.nn.TransformerDecoderLayer(4, 2, activation="invalid")
    net = model(m, "transformer", True, False, m.float32)
    src = m.zeros(2, 5, 4)
    tgt = m.zeros(1 if case == "batch" else 2, 3, 6 if case == "features" else 4)
    opts = {
        "mask": dict(memory_mask=m.zeros(3, 3)),
        "dtype": dict(tgt_mask=m.zeros(3, 3, dtype=m.int64)),
        "causal": dict(memory_is_causal=True),
        "padding": dict(tgt_key_padding_mask=m.zeros(2, 5, dtype=m.bool)),
    }
    return net(src, tgt, **opts.get(case, {}))


@pytest.mark.parametrize("case", ["activation", "batch", "features", "mask", "dtype", "causal", "padding"])
def test_errors(case):
    with pytest.raises(Exception) as expected:
        invalid(torch, case)
    with pytest.raises(type(expected.value)):
        invalid(torch2rust, case)


@pytest.mark.parametrize("writer,reader", [(torch, torch2rust), (torch2rust, torch)])
def test_exchange(writer, reader):
    source = model(writer, "transformer", True, False, writer.float64)
    target = model(reader, "transformer", True, False, reader.float64)
    with writer.no_grad():
        source.decoder.layers[1].linear1.weight.fill_(0.375)
    stream = io.BytesIO()
    writer.save(source.state_dict(), stream)
    stream.seek(0)
    target.load_state_dict(reader.load(stream, weights_only=True))
    check(source.state_dict(), target.state_dict())


def custom(m):
    class Encoder(m.nn.Module):
        def forward(self, src, mask, src_key_padding_mask, is_causal):
            assert is_causal is False
            return src + mask

    class Decoder(m.nn.Module):
        def forward(self, tgt, memory, **kwargs):
            assert kwargs["memory_is_causal"] and kwargs["tgt_is_causal"] is None
            return tgt + memory + kwargs["memory_mask"]

    net = m.nn.Transformer(4, 2, custom_encoder=Encoder(), custom_decoder=Decoder())
    x = m.ones(3, 4)
    return net(x, x, src_mask=x, memory_mask=x, src_is_causal=False, memory_is_causal=True)


def test_custom_modules():
    same(custom, works=True)


def causal(m):
    m.manual_seed(51)
    layer = m.nn.TransformerDecoderLayer(4, 2, 8, batch_first=True, activation=m.nn.GELU())
    decoder = m.nn.TransformerDecoder(layer, 2).eval()
    tgt, memory = m.randn(2, 3, 4), m.randn(2, 5, 4)
    kwargs = dict(
        tgt_mask=m.ones(3, 3, dtype=m.bool).triu(1),
        tgt_key_padding_mask=m.tensor([[False, False, True], [False, True, True]]),
        memory_mask=m.ones(3, 5, dtype=m.bool).triu(1),
        memory_is_causal=True,
    )
    return decoder(tgt, memory, **kwargs), decoder(tgt, memory, tgt_is_causal=False, **kwargs)


def test_causal_cross_attention():
    same(causal, works=True)


def test_decoder_module_activation_after_copy():
    def run_copy(m):
        layer = m.nn.TransformerDecoderLayer(4, 2, 8, activation=m.nn.GELU())
        copied = m.nn.TransformerDecoder(layer, 1).layers[0]
        x = m.tensor([-1.0, 0.0, 1.0])
        return layer.activation(x), copied.activation(x), copied._modules["activation"](x)

    same(run_copy, works=True)


def merge(m, case):
    layer = m.nn.MultiheadAttention(4, 2, batch_first=True)
    query = m.zeros(2, 3, 4)
    mask = m.ones(3, 3, dtype=m.bool).triu(1)
    padding = m.tensor([[False, False, True], [True, False, False]])
    if case in ("none", "padding"):
        result, kind = layer.merge_masks(None, padding if case == "padding" else None, query)
        return result, kind, result is padding
    if case == "2d":
        padding = None
    elif case == "3d":
        mask = m.arange(36, dtype=m.float32).view(4, 3, 3)
        padding = padding.float()
    elif case == "mixed":
        mask = mask.float()
    elif case == "query":
        query = query[0]
    elif case == "mask":
        mask = m.zeros(3, 4)
    elif case == "heads":
        mask = m.zeros(3, 3, 3)
    elif case == "padding_shape":
        padding = m.zeros(2, 4)
    return layer.merge_masks(mask, padding, query)


@pytest.mark.parametrize("case", ["none", "padding", "2d", "3d", "bool", "mixed"])
def test_merge_masks(case):
    same(lambda m: merge(m, case), works=True)


@pytest.mark.parametrize("case", ["query", "mask", "heads", "padding_shape"])
def test_merge_masks_error(case):
    with pytest.raises((ValueError, RuntimeError)) as expected:
        merge(torch, case)
    with pytest.raises(type(expected.value)):
        merge(torch2rust, case)
