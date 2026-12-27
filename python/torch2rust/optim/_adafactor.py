# SPDX-License-Identifier: BSD-3-Clause
"""The Adafactor optimizer and its functional update."""

from .._C._optim import Adafactor, adafactor

__all__ = ["Adafactor", "adafactor"]
