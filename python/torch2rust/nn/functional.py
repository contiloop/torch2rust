# SPDX-License-Identifier: BSD-3-Clause
"""The functions behind the layers, for models that keep no layer for them."""

from .. import _C, avg_pool1d
from .._C._nn import avg_pool2d, gelu, leaky_relu_, linear, one_hot, pad, scaled_dot_product_attention
from .._C._nn_functional import (
    adaptive_avg_pool1d,
    adaptive_avg_pool2d,
    adaptive_avg_pool3d,
    batch_norm,
    binary_cross_entropy,
    multilabel_soft_margin_loss,
    huber_loss,
    smooth_l1_loss,
    soft_margin_loss,
    hinge_embedding_loss,
    poisson_nll_loss,
    kl_div,
    cosine_embedding_loss,
    margin_ranking_loss,
    triplet_margin_loss,
    gaussian_nll_loss,
    cosine_similarity,
    multi_margin_loss,
    multilabel_margin_loss,
    triplet_margin_with_distance_loss,
    binary_cross_entropy_with_logits,
    cross_entropy,
    dropout,
    dropout1d,
    dropout2d,
    dropout3d,
    alpha_dropout,
    feature_alpha_dropout,
    embedding,
    group_norm,
    grouped_mm,
    interpolate,
    l1_loss,
    layer_norm,
    leaky_relu,
    log_softmax,
    max_pool1d,
    max_pool1d_with_indices,
    max_pool2d_with_indices,
    max_pool2d,
    mse_loss,
    multi_head_attention_forward,
    nll_loss,
    normalize,
    relu,
    rrelu,
    sigmoid,
    silu,
    softmax,
    tanh,
    upsample,
    upsample_bilinear,
    upsample_nearest,
)
from .._C._VariableFunctions import conv3d, conv_transpose1d, conv_transpose2d, conv_transpose3d
from .._C._VariableFunctions import conv1d, conv2d, pairwise_distance, pdist, relu_, rrelu_


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
