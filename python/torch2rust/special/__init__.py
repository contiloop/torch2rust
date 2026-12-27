# SPDX-License-Identifier: BSD-3-Clause
"""Special functions."""

from .. import Tensor, _C, logsumexp
from .._C._windows import common_args
from .._C._special import (
    special_softmax as softmax,
    special_log_softmax as log_softmax,
    special_airy_ai as airy_ai,
    special_bessel_j0 as bessel_j0,
    special_bessel_j1 as bessel_j1,
    special_bessel_y0 as bessel_y0,
    special_bessel_y1 as bessel_y1,
    special_modified_bessel_i0 as modified_bessel_i0,
    special_modified_bessel_i1 as modified_bessel_i1,
    special_modified_bessel_k0 as modified_bessel_k0,
    special_modified_bessel_k1 as modified_bessel_k1,
    special_scaled_modified_bessel_k0 as scaled_modified_bessel_k0,
    special_scaled_modified_bessel_k1 as scaled_modified_bessel_k1,
    special_spherical_bessel_j0 as spherical_bessel_j0,
    special_digamma as digamma,
    special_psi as psi,
    special_gammaln as gammaln,
    special_polygamma as polygamma,
    special_multigammaln as multigammaln,
    special_gammainc as gammainc,
    special_gammaincc as gammaincc,
    special_i0 as i0,
    special_i0e as i0e,
    special_i1 as i1,
    special_i1e as i1e,
    special_zeta as zeta,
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


# Argument descriptions exported by torch.special from torch/_torch_docs.py.
multi_dim_common = {'input': 'input (Tensor): the input tensor.',
 'generator': 'generator (:class:`torch.Generator`, optional): a pseudorandom number generator for sampling',
 'out': 'out (Tensor, optional): the output tensor.',
 'memory_format': 'memory_format (:class:`torch.memory_format`, optional): the desired memory format of\n'
                  '        returned tensor. Default: ``torch.preserve_format``.',
 'dtype': 'dtype (:class:`torch.dtype`, optional): the desired data type of returned tensor.\n'
          '        If specified, the input tensor is casted to :attr:`dtype` before the operation\n'
          '        is performed. This is useful for preventing data type overflows. Default: None.',
 'keepdim': 'keepdim (bool): whether the output tensor has :attr:`dim` retained or not.',
 'opt_keepdim': '\n'
                '    keepdim (bool, optional): whether the output tensor has :attr:`dim` retained or not. '
                'Default: ``False``.\n',
 'dim': 'dim (int or tuple of ints): the dimension or dimensions to reduce.',
 'keepdim_details': '\n'
                    'If :attr:`keepdim` is ``True``, the output tensor is of the same size\n'
                    'as :attr:`input` except in the dimension(s) :attr:`dim` where it is of size 1.\n'
                    'Otherwise, :attr:`dim` is squeezed (see :func:`torch.squeeze`), resulting in the\n'
                    'output tensor having 1 (or ``len(dim)``) fewer dimension(s).\n',
 'opt_dim': '\n    dim (int or tuple of ints, optional): the dimension or dimensions to reduce.\n',
 'opt_dim_all_reduce': '\n'
                       '    dim (int or tuple of ints, optional): the dimension or dimensions to reduce.\n'
                       '        If ``None``, all dimensions are reduced.\n'}


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
