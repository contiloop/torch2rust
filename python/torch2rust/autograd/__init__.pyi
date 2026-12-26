# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from . import anomaly_mode as anomaly_mode
from . import forward_ad as forward_ad
from . import function as function
from . import functional as functional
from . import grad_mode as grad_mode
from . import graph as graph
from torch2rust._C import enable_grad as enable_grad
from torch2rust._C import inference_mode as inference_mode
from torch2rust._C import no_grad as no_grad
from torch2rust._C import set_grad_enabled as set_grad_enabled
from torch2rust._C._autograd import Function as Function
from torch2rust._C._autograd import backward as backward
from torch2rust._C._autograd import detect_anomaly as detect_anomaly
from torch2rust._C._autograd import grad as grad
from torch2rust._C._autograd import gradcheck as gradcheck
from torch2rust._C._autograd import gradgradcheck as gradgradcheck
from torch2rust._C._autograd import is_multithreading_enabled as is_multithreading_enabled
from torch2rust._C._autograd import set_detect_anomaly as set_detect_anomaly
from torch2rust._C._autograd import set_multithreading_enabled as set_multithreading_enabled
