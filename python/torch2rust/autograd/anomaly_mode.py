# SPDX-License-Identifier: BSD-3-Clause
"""Trace failing gradients back to their forward operation."""

from .._C._autograd import detect_anomaly, set_detect_anomaly
