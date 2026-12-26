# SPDX-License-Identifier: BSD-3-Clause
"""Special functions."""

from .. import _C, logsumexp


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
