# SPDX-License-Identifier: BSD-3-Clause
"""Exchange tensors through the DLPack capsule protocol."""

from enum import IntEnum as _IntEnum

from .._C._VariableFunctions import from_dlpack, to_dlpack


class DLDeviceType(_IntEnum):
    kDLCPU = 1
    kDLCUDA = 2
    kDLCUDAHost = 3
    kDLOpenCL = 4
    kDLVulkan = 7
    kDLMetal = 8
    kDLVPI = 9
    kDLROCM = 10
    kDLROCMHost = 11
    kDLExtDev = 12
    kDLCUDAManaged = 13
    kDLOneAPI = 14
    kDLWebGPU = 15
    kDLHexagon = 16
    kDLMAIA = 17
