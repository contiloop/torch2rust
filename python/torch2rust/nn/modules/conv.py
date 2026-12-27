# SPDX-License-Identifier: BSD-3-Clause
"""Convolutions."""

from ... import _C, Tensor
from ..functional import reproducibility_notes
from .module import Module
from ..parameter import Parameter
from ..._C._modules import Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, ConvTranspose3d, LazyConv1d, LazyConv2d, LazyConv3d, LazyConvTranspose1d, LazyConvTranspose2d, LazyConvTranspose3d, _ConvNd, _ConvTransposeNd
from ..parameter import UninitializedParameter
from .lazy import LazyModuleMixin


convolution_notes = {'groups_note': '* :attr:`groups` controls the connections between inputs and outputs.\n'
                '      :attr:`in_channels` and :attr:`out_channels` must both be divisible by\n'
                '      :attr:`groups`. For example,\n'
                '\n'
                '        * At groups=1, all inputs are convolved to all outputs.\n'
                '        * At groups=2, the operation becomes equivalent to having two conv\n'
                '          layers side by side, each seeing half the input channels\n'
                '          and producing half the output channels, and both subsequently\n'
                '          concatenated.\n'
                '        * At groups= :attr:`in_channels`, each input channel is convolved with\n'
                '          its own set of filters (of size\n'
                '          :math:`\\frac{\\text{out\\_channels}}{\\text{in\\_channels}}`).',
 'depthwise_separable_note': 'When `groups == in_channels` and `out_channels == K * in_channels`,\n'
                             '        where `K` is a positive integer, this operation is also known as '
                             'a "depthwise convolution".\n'
                             '\n'
                             '        In other words, for an input of size :math:`(N, C_{in}, '
                             'L_{in})`,\n'
                             '        a depthwise convolution with a depthwise multiplier `K` can be '
                             'performed with the arguments\n'
                             '        :math:`(C_\\text{in}=C_\\text{in}, C_\\text{out}=C_\\text{in} '
                             '\\times \\text{K}, ..., \\text{groups}=C_\\text{in})`.'}


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
