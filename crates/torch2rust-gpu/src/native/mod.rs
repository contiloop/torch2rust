// SPDX-License-Identifier: BSD-3-Clause

//! The kernels, and which operator uses which.
//!
//! [`kernels`] fills the table. The files have the names of those files of the original that contain
//! the same operators, and one file here often replaces several there: the Metal kernel, the code
//! that calls it, and the kernel for CUDA.

#[path = "Copy.rs"]
pub(crate) mod copy;
mod dims;
mod elem;
mod last_step;
#[path = "Loops.rs"]
pub(crate) mod loops;
mod opmath;
mod planes;

use torch2rust_aten::{kernel_family, kernel_table};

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

use activation::{Activation, activation_kernel};
use binary_kernels::{Binary, RealBinary, binary_kernel, real_binary_kernel};
use indexing_kernels::{Update, scatter_kernel};
use tensor_compare_kernels::{clamp_kernel, in_type};
use torch2rust_aten::kernels::GpuKernels;
use torch2rust_aten::native::foreach_utils::FusedKernels;
use torch2rust_aten::native::fused_adam::{self, AdamStep, BiasCorrection};
use torch2rust_aten::native::fused_sgd::{self, SgdStep};
use torch2rust_aten::native::pool::Pool2dParams;
use torch2rust_aten::native::transformers::attention;
use torch2rust_aten::native::{
    self as aten, distributions, fill, resize, tensor_advanced_indexing as indexing,
    tensor_compare, tensor_factories, tensor_shape, tensor_transformations,
};
use torch2rust_aten::{KernelOperands, Tensor};
use torch2rust_c10::{Result, Scalar, ScalarType, get_default_dtype};
use unary_ops::{Real, Unary, real_kernel, unary_kernel};

/// The kernels of optimizers.
struct Fused;

impl FusedKernels for Fused {
    fn sgd(operands: &[KernelOperands], step: &SgdStep) -> Result<()> {
        fused_optimizer_ops::fused_sgd_kernel(operands, step)
    }

    fn adam(
        operands: &[KernelOperands],
        corrections: &[BiasCorrection],
        step: &AdamStep,
    ) -> Result<()> {
        fused_optimizer_ops::fused_adam_kernel(operands, corrections, step)
    }
}

/// The kernels of the operators that work the same way for `mps` and `cuda`.
pub(crate) fn kernels() -> GpuKernels {
    kernel_table!(GpuKernels)
}

/// The kernels for `cuda`. The original has `float64` there, but none of these kernels does, so already the
/// operators that every new tensor comes from refuse it.
pub(crate) fn kernels_without_float64() -> GpuKernels {
    fn check(dtype: Option<ScalarType>, name: &str) -> Result<()> {
        let dtype = dtype.unwrap_or_else(get_default_dtype);
        if dtype == ScalarType::Double { Err(elem::no_float64_on_cuda(name)) } else { Ok(()) }
    }
    GpuKernels {
        empty: |size, dtype, layout, device, pin_memory, format| {
            check(dtype, "empty")?;
            tensor_factories::empty(size, dtype, layout, device, pin_memory, format)
        },
        empty_strided: |size, stride, dtype, layout, device, pin_memory| {
            check(dtype, "empty_strided")?;
            tensor_factories::empty_strided(size, stride, dtype, layout, device, pin_memory)
        },
        ..kernels()
    }
}

/// The argument `reduce` of `scatter`.
fn reduction(reduce: &str) -> torch2rust_c10::Result<Update> {
    use torch2rust_aten::native::indexing_utils::ReductionType;
    Ok(match ReductionType::parse(reduce)? {
        ReductionType::Sum => Update::Add,
        ReductionType::Prod => Update::Multiply,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use torch2rust_aten::{Tensor, ops};
    use torch2rust_c10::{DeviceType, DispatchKey, Result, Scalar, ScalarType};

    use torch2rust_codegen::selection::{FROM_EVERY_BACKEND, WITHOUT_GPU_KERNEL};

    #[test]
    fn every_operator_has_a_kernel() {
        let filled: BTreeSet<&str> =
            torch2rust_aten::kernel_table!(@start GpuKernels names).into_iter().collect();
        let expected: BTreeSet<&str> = ops::OPERATORS
            .iter()
            .filter(|info| {
                let base = info.name.split('.').next().unwrap();
                info.is_supported
                    && (FROM_EVERY_BACKEND.contains(&base)
                        || (info.kernels.contains(&DispatchKey::CUDA)
                            && !WITHOUT_GPU_KERNEL.contains(&base)))
            })
            .map(|info| info.rust_name)
            .collect();
        assert!(expected.len() > 150);
        assert_eq!(filled, expected);
    }

    /// One step of training a network with two layers.
    fn step(batch: i64, w1: &Tensor, w2: &Tensor) -> Result<f64> {
        let device = Some(DeviceType::MPS.into());
        let x = ops::ones::call(&[batch, 784], Some(ScalarType::Float), None, device, None)?;
        let target = ops::zeros::call(&[batch], Some(ScalarType::Long), None, device, None)?;
        let hidden = ops::relu::call(&ops::mm::call(&x, w1)?)?;
        let y = ops::log_softmax::call(&ops::mm::call(&hidden, w2)?, 1, None)?;
        let (loss, total) = ops::nll_loss_forward::call(&y, &target, None, 1, -100)?;
        let one = ops::ones_like::call(&loss, None, None, None, None, None)?;
        let grad = ops::nll_loss_backward::call(&one, &y, &target, None, 1, -100, &total)?;
        let grad = ops::_log_softmax_backward_data::call(&grad, &y, 1, ScalarType::Float)?;
        let grad_w2 = ops::mm::call(&ops::t::call(&hidden)?, &grad)?;
        let grad = ops::mm::call(&grad, &ops::t::call(w2)?)?;
        let grad = ops::threshold_backward::call(&grad, &hidden, 0.into())?;
        let grad_w1 = ops::mm::call(&ops::t::call(&x)?, &grad)?;
        ops::add_::call(w1, &grad_w1, Scalar::Double(-0.1))?;
        ops::add_::call(w2, &grad_w2, Scalar::Double(-0.1))?;
        ops::item::call(&loss)?.to::<f64>()
    }

    #[test]
    fn a_training_loop_compiles_nothing_after_its_first_step() {
        crate::register();
        if !crate::mps::is_available() {
            return println!("skipped, because this machine has no GPU for torch2rust");
        }
        let weights = |sizes: [i64; 2]| {
            let x = Tensor::from_vec(vec![0.01f32; (sizes[0] * sizes[1]) as usize], sizes);
            x.to(DeviceType::MPS)
        };
        let (w1, w2) = (weights([784, 128]), weights([128, 10]));
        // Otherwise joined kernels follow after some steps (`tests/joining.rs`).
        crate::commands::set_joining(crate::commands::Joining::AtOnce);
        let programs = || crate::stream::gpu(DeviceType::MPS).unwrap().lock().num_programs();
        let first = step(64, &w1, &w2).unwrap();
        let compiled = programs();
        let mut last = first;
        for _ in 0..5 {
            last = step(64, &w1, &w2).unwrap();
        }
        assert!(last < first);
        // The last batch of a data set is often smaller.
        step(40, &w1, &w2).unwrap();
        assert_eq!(programs(), compiled);
    }
}
