# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from torch2rust._C import Tensor as Tensor
from torch2rust._C._modules import Module as Module
from torch2rust._C._optim import AveragedModel as AveragedModel
from torch2rust._C._optim import LRScheduler as LRScheduler
from torch2rust._C._optim import SWALR as SWALR
from torch2rust._C._optim import get_ema_avg_fn as get_ema_avg_fn
from torch2rust._C._optim import get_ema_multi_avg_fn as get_ema_multi_avg_fn
from torch2rust._C._optim import get_swa_avg_fn as get_swa_avg_fn
from torch2rust._C._optim import get_swa_multi_avg_fn as get_swa_multi_avg_fn
from torch2rust._C._optim import update_bn as update_bn
__all__ = ['AveragedModel', 'update_bn', 'SWALR', 'get_ema_multi_avg_fn', 'get_swa_multi_avg_fn', 'get_ema_avg_fn', 'get_swa_avg_fn']
