# SPDX-License-Identifier: BSD-3-Clause
"""The named tuples that operators with several results return."""

from . import _C

globals().update({name: value for name, value in vars(_C._return_types).items() if not name.startswith("__")})


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
