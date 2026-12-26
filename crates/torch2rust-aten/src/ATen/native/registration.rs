// SPDX-License-Identifier: BSD-3-Clause

//! Registers what every backend shares: the shape functions, the composite operators, and the
//! operators on tensors without memory.

// Rust macros expand to whole expressions. Pass the fields from one family to the next
// and construct a single exhaustive literal so rustc checks missing and duplicate kernels.
#[macro_export]
#[doc(hidden)]
macro_rules! kernel_family {
    ($family:ident $($table:ident $fields:tt)*) => {
        macro_rules! $family {
            $(($table, $state:tt) => { $crate::kernel_table!(@append $state $fields) };)*
        }
    };
}

#[macro_export]
#[doc(hidden)]
macro_rules! kernel_table {
    ($table:ident) => { $crate::kernel_table!(@start $table build) };
    (@start $table:ident $mode:ident) => {
        $crate::kernel_table!(@append ($table $mode [pointwise reductions shapes random linalg fft
            convolution layers optim sparse amp core] {}) {})
    };
    (@append ($table:ident $mode:ident [$next:ident $($rest:ident)*] {$($old:tt)*}) {$($new:tt)*}) => {
        $next!($table, ($table $mode [$($rest)*] {$($old)* $($new)*}))
    };
    (@append ($table:ident $mode:ident [] {$($old:tt)*}) {$($new:tt)*}) => {
        $crate::kernel_table!(@finish $mode $table {$($old)* $($new)*})
    };
    (@finish build $table:ident $fields:tt) => { $table $fields };
    (@finish names $table:ident {$($field:ident: $value:expr,)*}) => { [$(stringify!($field)),*] };
}

include!("registration/pointwise.rs");
include!("registration/reductions.rs");
include!("registration/shapes.rs");
include!("registration/random.rs");
include!("registration/linalg.rs");
include!("registration/fft.rs");
include!("registration/convolution.rs");
include!("registration/layers.rs");
include!("registration/optim.rs");
include!("registration/sparse.rs");
include!("registration/amp.rs");
include!("registration/core.rs");

use super::foreach_utils::NoKernels;
use super::transformers::attention;
use super::*;
use crate::kernels::{
    CompositeExplicitAutogradKernels, CompositeImplicitAutogradKernels, MetaKernels,
    ShapeFunctions, register_backend_select,
};
use torch2rust_c10::{Error, torch_error};

/// Registers everything. The dispatcher calls it once, before the first operator runs.
pub(crate) fn register() {
    register_backend_select();
    shape_functions().register();
    composite_implicit().register();
    composite_explicit().register();
    meta_kernels().register();
}

fn shape_functions() -> ShapeFunctions {
    use binary_ops::{comparison_op_shape, comparison_scalar_shape};
    use unary_ops::{unary_float_op_shape, unary_op_shape, unary_real_op_shape};
    kernel_table!(ShapeFunctions)
}

fn composite_implicit() -> CompositeImplicitAutogradKernels {
    kernel_table!(CompositeImplicitAutogradKernels)
}

fn composite_explicit() -> CompositeExplicitAutogradKernels {
    kernel_table!(CompositeExplicitAutogradKernels)
}

/// The error of an operator whose result depends on elements.
#[cold]
fn no_data(name: &str) -> Error {
    torch_error!(
        NotImplemented,
        "aten::{name} needs the elements of its input, which tensors on the meta device do not have"
    )
}

/// There is nothing to compute, so every kernel is a function that does nothing. This is also an
/// example of how a backend fills its structure.
fn meta_kernels() -> MetaKernels {
    use distributions as random;
    use tensor_advanced_indexing as indexing;
    kernel_table!(MetaKernels)
}
