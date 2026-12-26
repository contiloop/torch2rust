# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from . import forward_ad as forward_ad
from . import function as function
from . import grad_mode as grad_mode
from . import graph as graph
from torch2rust._C import enable_grad as enable_grad
from torch2rust._C import inference_mode as inference_mode
from torch2rust._C import no_grad as no_grad
from torch2rust._C import set_grad_enabled as set_grad_enabled
from torch2rust._C._autograd import Function as Function
from torch2rust._C._autograd import backward as backward
from torch2rust._C._autograd import grad as grad
