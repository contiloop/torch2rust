# SPDX-License-Identifier: BSD-3-Clause
"""Window functions for signal processing."""
from ... import Tensor, _C
from ..._C._windows import (
    bartlett, blackman, cosine, exponential, gaussian, general_cosine, general_hamming,
    factory_common_args, merge_dicts, parse_kwargs, window_common_args,
    hamming, hann, kaiser, nuttall,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
