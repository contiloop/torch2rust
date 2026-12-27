# SPDX-License-Identifier: BSD-3-Clause
"""The functions behind the layers, for models that keep no layer for them."""

from .. import Tensor, _C, avg_pool1d, bilinear
from .._C._VariableFunctions import celu_, hardshrink, prelu, selu_, threshold_
from .._C._nn import avg_pool2d, avg_pool3d, elu_, gelu, leaky_relu_, linear, one_hot, pad, scaled_dot_product_attention
from .._C._VariableFunctions import channel_shuffle, native_channel_shuffle, conv_tbc, pixel_shuffle, pixel_unshuffle
from .._C._nn import hardtanh_, log_sigmoid as logsigmoid, softplus, softshrink
from .._C._nn_functional import (
    GRID_SAMPLE_INTERPOLATION_MODES,
    GRID_SAMPLE_PADDING_MODES,
    affine_grid,
    grid_sample,
    BroadcastingList1, BroadcastingList2, BroadcastingList3, ScalingType, SwizzleType, assert_int_or_pair,
    adaptive_max_pool1d,
    adaptive_max_pool1d_with_indices,
    adaptive_max_pool2d,
    adaptive_max_pool2d_with_indices,
    adaptive_max_pool3d,
    adaptive_max_pool3d_with_indices,
    celu,
    elu,
    glu,
    gumbel_softmax,
    hardsigmoid,
    hardswish,
    hardtanh,
    mish,
    relu6,
    selu,
    softmin,
    softsign,
    tanhshrink,
    threshold,
    adaptive_avg_pool1d,
    adaptive_avg_pool2d,
    adaptive_avg_pool3d,
    batch_norm,
    fold,
    unfold,
    instance_norm,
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
    multi_margin_loss,
    multilabel_margin_loss,
    triplet_margin_with_distance_loss,
    binary_cross_entropy_with_logits,
    ctc_loss,
    cross_entropy,
    dropout,
    dropout1d,
    dropout2d,
    dropout3d,
    alpha_dropout,
    feature_alpha_dropout,
    embedding,
    embedding_bag,
    group_norm,
    grouped_mm,
    interpolate,
    l1_loss,
    layer_norm,
    local_response_norm,
    rms_norm,
    leaky_relu,
    log_softmax,
    lp_pool1d,
    lp_pool2d,
    lp_pool3d,
    max_pool1d,
    max_pool1d_with_indices,
    max_pool2d_with_indices,
    max_unpool1d,
    max_unpool2d,
    max_unpool3d,
    fractional_max_pool2d,
    fractional_max_pool2d_with_indices,
    fractional_max_pool3d,
    fractional_max_pool3d_with_indices,
    max_pool3d,
    max_pool3d_with_indices,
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
from .._C._VariableFunctions import conv1d, conv2d, cosine_similarity, pairwise_distance, pdist, relu_, rrelu_


reproducibility_notes = {'forward_reproducibility_note': 'This operation may behave nondeterministically when given tensors on '
                                 'a CUDA device. See :doc:`/notes/randomness` for more information.',
 'backward_reproducibility_note': 'This operation may produce nondeterministic gradients when given '
                                  'tensors on a CUDA device. See :doc:`/notes/randomness` for more '
                                  'information.',
 'cudnn_reproducibility_note': 'In some circumstances when given tensors on a CUDA device and using '
                               'CuDNN, this operator may select a nondeterministic algorithm to '
                               'increase performance. If this is undesirable, you can try to make the '
                               'operation deterministic (potentially at a performance cost) by setting '
                               '``torch.backends.cudnn.deterministic = True``. See '
                               ':doc:`/notes/randomness` for more information.'}

tf32_notes = {'tf32_note': 'This operator supports :ref:`TensorFloat32<tf32_on_ampere>`.'}

sparse_support_notes = {'sparse_beta_warning': '\n'
                        '.. warning::\n'
                        '    Sparse support is a beta feature and some layout(s)/dtype/device '
                        'combinations may not be supported,\n'
                        '    or may not have autograd support. If you notice missing functionality '
                        'please\n'
                        '    open a feature request.'}


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
