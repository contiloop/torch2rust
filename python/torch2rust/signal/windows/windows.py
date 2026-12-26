# SPDX-License-Identifier: BSD-3-Clause
"""Window functions for signal processing."""
from ... import Tensor
from ..._C._windows import (
    bartlett, blackman, cosine, exponential, gaussian, general_cosine, general_hamming,
    hamming, hann, kaiser, nuttall,
)
