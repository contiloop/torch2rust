// SPDX-License-Identifier: BSD-3-Clause

//! Makes the kernels known to the dispatcher.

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

use super::convolution_mm2d::{convolution_backward_kernel, convolution_kernel};
use super::cpu::activation::*;
use super::cpu::avg_pool_kernel::*;
use super::cpu::batch_norm_kernel::*;
use super::cpu::binary_ops_kernel::*;
use super::cpu::copy_kernel::copy_kernel;
use super::cpu::distribution_kernels as random;
use super::cpu::fill_kernel::fill_kernel;
use super::cpu::flash_attention_kernel::{flash_attention_backward_kernel, flash_attention_kernel};
use super::cpu::fused_adagrad_kernel::fused_adagrad_kernel;
use super::cpu::fused_adam_kernel::fused_adam_kernel;
use super::cpu::fused_sgd_kernel::fused_sgd_kernel;
use super::cpu::group_norm_kernel::{norm_backward_kernel, norm_kernel};
use super::cpu::index_kernel::*;
use super::cpu::lerp_kernel::*;
use super::cpu::max_pool_kernel::{max_pool2d_backward_kernel_impl, max_pool2d_kernel_impl};
use super::cpu::multinomial_kernel::multinomial_kernel;
use super::cpu::pointwise_ops_kernel::*;
use super::cpu::pow_kernel::*;
use super::cpu::range_factories_kernel::*;
use super::cpu::reduce_all_ops_kernel::*;
use super::cpu::reduce_ops_kernel::*;
use super::cpu::scatter_gather_kernel::*;
use super::cpu::soft_max_kernel::*;
use super::cpu::sorting_kernel::*;
use super::cpu::sum_kernel::sum_kernel_impl;
use super::cpu::tensor_compare_kernel::*;
use super::cpu::unary_ops_kernel::*;
use super::embedding::embedding_dense_backward_cpu;
use super::linear_algebra::*;
use super::loss_nll::*;
use super::tensor_advanced_indexing as slices;
use super::tensor_shape::{cat_out_cpu, is_simple};
use super::triangular_ops::triu_tril_cpu;
use std::sync::Once;
use torch2rust_aten::kernels::CpuKernels;
use torch2rust_aten::native::activation::GeluType;
use torch2rust_aten::native::binary_ops::RoundingMode;
use torch2rust_aten::native::foreach_utils::{Counts, FusedKernels};
use torch2rust_aten::native::fused_adagrad::{self, AdagradStep};
use torch2rust_aten::native::fused_adam::{self, AdamStep, BiasCorrection};
use torch2rust_aten::native::fused_sgd::{self, SgdStep};
use torch2rust_aten::native::indexing_utils::ReductionType;
use torch2rust_aten::native::transformers::attention;
use torch2rust_aten::native::{
    activation, adaptive_average_pooling, average_pool2d, binary_ops, convolution,
    dilated_max_pool2d, distributions, embedding, fill, group_norm, layer_norm, linear_algebra,
    loss, loss_nll, loss_nll2d, normalization, pow, range_factories, reduce_ops, resize, scalar,
    soft_max, sorting, tensor_advanced_indexing, tensor_compare, tensor_factories, tensor_shape,
    tensor_transformations, unary_ops, unfold_backward,
};
use torch2rust_aten::{
    Backend, Generator, KernelOperands, TensorIterator, context, register_backend,
};
use torch2rust_c10::{Device, DeviceType, Result};

struct Cpu;

impl Backend for Cpu {
    fn device_type(&self) -> DeviceType {
        DeviceType::CPU
    }

    fn device_count(&self) -> usize {
        1
    }

    fn current_device(&self) -> Device {
        DeviceType::CPU.into()
    }

    fn copy(&self, iterator: &mut TensorIterator, _non_blocking: bool) -> Result<()> {
        copy_kernel(iterator)
    }

    fn synchronize(&self, _device: Device) -> Result<()> {
        Ok(())
    }

    fn default_generator(&self, device: Device) -> Result<Generator> {
        context::default_generator(device)
    }

    fn new_generator(&self, device: Device) -> Result<Generator> {
        context::make_generator(device)
    }
}

/// The kernels of optimizers.
struct Fused;

impl FusedKernels for Fused {
    fn sgd(operands: &[KernelOperands], step: &SgdStep) -> Result<()> {
        fused_sgd_kernel(operands, step)
    }

    fn adam(
        operands: &[KernelOperands],
        counts: Counts<BiasCorrection>,
        step: &AdamStep,
    ) -> Result<()> {
        fused_adam_kernel(operands, numbers(counts), step)
    }

    fn adagrad(operands: &[KernelOperands], counts: Counts<f64>, step: &AdagradStep) -> Result<()> {
        fused_adagrad_kernel(operands, numbers(counts), step)
    }
}

/// The CPU reads the counts before its kernels run.
fn numbers<T>(counts: Counts<'_, T>) -> &[T] {
    match counts {
        Counts::Numbers(numbers) => numbers,
        Counts::OnDevice { .. } => unreachable!("only a GPU has counts in its own memory"),
    }
}

/// Makes operators on the CPU work. Call it before the first operator runs. Further calls do nothing.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        crate::engine::fork::register();
        register_backend(&Cpu, || cpu_kernels().register());
    });
}

/// Every kernel of the CPU.
pub fn cpu_kernels() -> CpuKernels {
    use tensor_advanced_indexing as indexing;
    kernel_table!(CpuKernels)
}
