# SPDX-License-Identifier: BSD-3-Clause
"""Special functions."""

from .. import Tensor, _C
from .._C._special import (
    special_chebyshev_polynomial_t as chebyshev_polynomial_t,
    special_chebyshev_polynomial_u as chebyshev_polynomial_u,
    special_chebyshev_polynomial_v as chebyshev_polynomial_v,
    special_chebyshev_polynomial_w as chebyshev_polynomial_w,
    special_entr as entr,
    special_erf as erf,
    special_erfc as erfc,
    special_erfcx as erfcx,
    special_erfinv as erfinv,
    special_exp2 as exp2,
    special_expit as expit,
    special_expm1 as expm1,
    special_hermite_polynomial_h as hermite_polynomial_h,
    special_hermite_polynomial_he as hermite_polynomial_he,
    special_laguerre_polynomial_l as laguerre_polynomial_l,
    special_legendre_polynomial_p as legendre_polynomial_p,
    special_log1p as log1p,
    special_logit as logit,
    special_xlogy as xlogy,
    special_xlog1py as xlog1py,
    special_log_ndtr as log_ndtr,
    special_ndtr as ndtr,
    special_ndtri as ndtri,
    special_round as round,
    special_shifted_chebyshev_polynomial_t as shifted_chebyshev_polynomial_t,
    special_shifted_chebyshev_polynomial_u as shifted_chebyshev_polynomial_u,
    special_shifted_chebyshev_polynomial_v as shifted_chebyshev_polynomial_v,
    special_shifted_chebyshev_polynomial_w as shifted_chebyshev_polynomial_w,
    special_sinc as sinc,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
