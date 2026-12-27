# SPDX-License-Identifier: BSD-3-Clause
"""Modules that hold others."""

from ... import _C
from ..._C._modules import Container, ModuleDict, ModuleList, ParameterDict, ParameterList, Sequential
from .module import Module
from ..parameter import Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
