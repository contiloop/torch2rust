# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from torch2rust._C import Tensor as Tensor
from torch2rust._C._nn_init import _clip_grads_with_norm_ as _clip_grads_with_norm_
from torch2rust._C._nn_init import _get_total_norm as _get_total_norm
from torch2rust._C._nn_init import clip_grad_norm as clip_grad_norm
from torch2rust._C._nn_init import clip_grad_norm_ as clip_grad_norm_
from torch2rust._C._nn_init import clip_grad_value_ as clip_grad_value_
__all__ = ['clip_grad_norm', 'clip_grad_norm_', 'clip_grad_value_']
