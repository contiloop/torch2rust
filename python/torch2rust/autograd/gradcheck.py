# SPDX-License-Identifier: BSD-3-Clause
"""Check derivatives against finite differences."""

from .. import _C
from .._C._autograd import GradcheckError, gradcheck, gradgradcheck


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
