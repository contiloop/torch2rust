// SPDX-License-Identifier: BSD-3-Clause

//! `tools/autograd`: the formulas for gradients and the code around them.

pub mod gen_autograd;
pub mod gen_autograd_functions;
pub mod gen_inplace_or_view_type;
pub mod gen_python_functions;
pub mod gen_trace_type;
pub mod gen_variable_type;
pub mod load_derivatives;
