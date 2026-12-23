# SPDX-License-Identifier: BSD-3-Clause
"""An empty parallel region of the OpenMP library that ``at::parallel_for`` uses.

``at::parallel_for`` is inlined C++, so Python cannot call it. The region is opened through the C
interface of the library instead, around ``abs``, which returns at once. ``call_overhead`` is a call
of ``abs`` without a region and shows what ``ctypes`` costs.
"""

import ctypes
from pathlib import Path

import torch
from harness import serve

# `libomp.dylib` on a Mac and `libgomp.so` with a version on Linux.
LIBRARY = next((Path(torch.__file__).parent / "lib").glob("lib*omp*"))


def region():
    openmp = ctypes.CDLL(str(LIBRARY))
    function = ctypes.cast(ctypes.CDLL(None).abs, ctypes.c_void_p)
    openmp.GOMP_parallel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
    threads = torch.get_num_threads()
    return lambda: openmp.GOMP_parallel(function, None, threads, 0)


def call_overhead():
    function = ctypes.CDLL(None).abs
    return lambda: function(0)


serve({"empty_parallel_for": region, "call_overhead": call_overhead})
