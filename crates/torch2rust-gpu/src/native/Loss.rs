// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cuda/Loss.cu (missing: binary_cross_entropy)
//   replaced aten/src/ATen/native/cuda/NLLLoss2d.cu

//! The loss of a classification, for rows and for images.
//!
//! The rows of an input are the places of its target. The kernels find the element that belongs to
//! the class, so a target outside the classes is an index out of range, which is reported as for the
//! other operators with indices ([`IndexCheck`]).
//!
//! `cross_entropy_loss` is `log_softmax` and `nll_loss`, forward and backward. There are kernels for both
//! together ([`join_cross_entropy`], [`join_cross_entropy_backward`]), which the queue uses when the
//! commands of the two follow each other.

use super::dims::{Dims, Numbers, Walk, offset_of};
use super::elem::Elem;
use super::loops::UNITS;
use super::normalization::{SoftmaxKind, log_softmax_row, softmax_rows};
use super::reduce_ops::{CHUNK, PLANES, STEPS, sum_of_group};
use crate::command::{AnyKernel, Command, Kernel, Target, buffer, numbers};
use crate::joining::{Half, Pair, PairRule, Part, Side};
use crate::stream::{IndexCheck, queue};
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::native::loss_nll::NllLossInputs;
use torch2rust_aten::{KernelOperands, Reduction, Tensor, ops};
use torch2rust_c10::{
    Access, DataPtr, MemoryFormat, Result, TensorMeta, torch_check, torch_internal_assert,
};

/// The class of a row and its weight. The weight is 0 for a class that does not count, and for one
/// that does not exist, which is reported.
#[cube]
fn class_of<G: Numeric, F: Float>(
    target: &[G],
    weight: &[F],
    errors: &[Atomic<u32>],
    place: u32,
    ignore_index: i64,
    classes: u32,
    code: u32,
    #[comptime] has_weight: bool,
) -> (u32, F) {
    let class = i64::cast_from(target[place as usize]);
    let mut result = 0u32;
    let mut factor = F::from_int(0);
    if class != ignore_index {
        if class >= 0i64 && class < i64::cast_from(classes) {
            result = u32::cast_from(class);
            factor = F::from_int(1);
            if has_weight {
                factor = weight[result as usize];
            }
        } else {
            errors[0].store(code);
        }
    }
    (result, factor)
}

/// Adds up the losses of up to [`CHUNK`] rows and their weights. With more rows, each group writes
/// its two sums to `out` and `total`, one after the other.
#[cube(launch_unchecked)]
fn nll_sum<G: Numeric, F: Float>(
    input: &[F],
    target: &[G],
    weight: &[F],
    out: &mut [F],
    total: &mut [F],
    errors: &[Atomic<u32>],
    rows: u32,
    classes: u32,
    class_stride: u32,
    code: u32,
    sizes: Sequence<u32>,
    input_strides: Sequence<u32>,
    target_strides: Sequence<u32>,
    ignore_index: i64,
    #[comptime] has_weight: bool,
    #[comptime] is_mean: bool,
    #[comptime] single: bool,
    #[define(G)] _g: ElemType,
    #[define(F)] _f: ElemType,
) {
    let mut losses = Shared::<[F]>::new_slice(PLANES as usize);
    let mut weights = Shared::<[F]>::new_slice(PLANES as usize);
    let mut loss = F::from_int(0);
    let mut sum = F::from_int(0);
    let mut row = CUBE_POS_X * CHUNK + UNIT_POS;
    let mut step = 0u32;
    while step < STEPS && row < rows {
        let place = offset_of(row, &sizes, &target_strides);
        let (class, factor) = class_of::<G, F>(
            target,
            weight,
            errors,
            place,
            ignore_index,
            classes,
            code,
            has_weight,
        );
        // Elements that do not count may be infinite.
        if factor != F::from_int(0) {
            let place = offset_of(row, &sizes, &input_strides) + class * class_stride;
            loss -= factor * input[place as usize];
        }
        sum += factor;
        row += UNITS;
        step += 1;
    }
    let loss = sum_of_group::<F>(loss, &mut losses);
    let sum = sum_of_group::<F>(sum, &mut weights);
    if UNIT_POS == 0 {
        // An ignored scalar target returns zero on CUDA. A zero class
        // weight for a valid target still gives NaN for the mean.
        let mut ignored = false;
        if comptime![single] {
            ignored = i64::cast_from(target[0]) == ignore_index;
        }
        out[CUBE_POS_X as usize] = if is_mean && !ignored { loss / sum } else { loss };
        total[CUBE_POS_X as usize] = sum;
    }
}

/// `log_softmax` and the loss of its result, with a thread for each row. There is one group.
#[cube(launch_unchecked)]
fn cross_entropy<G: Numeric>(
    input: &[f32],
    target: &[G],
    weight: &[f32],
    log_softmax: &mut [f32],
    out: &mut [f32],
    total: &mut [f32],
    errors: &[Atomic<u32>],
    rows: u32,
    classes: u32,
    target_stride: u32,
    code: u32,
    ignore_index: i64,
    #[comptime] has_weight: bool,
    #[comptime] is_mean: bool,
    #[define(G)] _g: ElemType,
) {
    let mut losses = Shared::<[f32]>::new_slice(PLANES as usize);
    let mut weights = Shared::<[f32]>::new_slice(PLANES as usize);
    let mut loss = 0.0f32;
    let mut sum = 0.0f32;
    let row = UNIT_POS;
    if row < rows {
        let place = row * target_stride;
        let (class, factor) = class_of::<G, f32>(
            target,
            weight,
            errors,
            place,
            ignore_index,
            classes,
            code,
            has_weight,
        );
        let start = row * classes;
        let picked = log_softmax_row(input, log_softmax, start, classes, class);
        if factor != 0.0f32 {
            loss -= factor * picked;
        }
        sum = factor;
    }
    let loss = sum_of_group::<f32>(loss, &mut losses);
    let sum = sum_of_group::<f32>(sum, &mut weights);
    if UNIT_POS == 0 {
        out[0] = if is_mean { loss / sum } else { loss };
        total[0] = sum;
    }
}

/// Adds up the sums of several groups.
#[cube(launch_unchecked)]
fn nll_combine<F: Float>(
    losses: &[F],
    weights: &[F],
    out: &mut [F],
    total: &mut [F],
    count: u32,
    #[comptime] is_mean: bool,
    #[define(F)] _f: ElemType,
) {
    let mut loss = F::from_int(0);
    let mut sum = F::from_int(0);
    for i in 0..count {
        loss += losses[i as usize];
        sum += weights[i as usize];
    }
    out[0] = if is_mean { loss / sum } else { loss };
    total[0] = sum;
}

/// Writes the loss of every row, or the gradient of the input at the place of its class.
#[cube(launch_unchecked)]
fn nll_each<G: Numeric, F: Float>(
    // The input, or the gradient of the output.
    input: &[F],
    target: &[G],
    weight: &[F],
    total: &[F],
    out: &mut [F],
    errors: &[Atomic<u32>],
    rows: u32,
    classes: u32,
    class_stride: u32,
    code: u32,
    sizes: Sequence<u32>,
    input_strides: Sequence<u32>,
    target_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    ignore_index: i64,
    #[comptime] has_weight: bool,
    #[comptime] is_mean: bool,
    #[comptime] is_backward: bool,
    #[define(G)] _g: ElemType,
    #[define(F)] _f: ElemType,
) {
    let row = ABSOLUTE_POS_X;
    if row < rows {
        let place = offset_of(row, &sizes, &target_strides);
        let (class, factor) = class_of::<G, F>(
            target,
            weight,
            errors,
            place,
            ignore_index,
            classes,
            code,
            has_weight,
        );
        let mut from = offset_of(row, &sizes, &input_strides);
        let mut to = offset_of(row, &sizes, &out_strides);
        if is_backward {
            to += class * class_stride;
        } else {
            from += class * class_stride;
        }
        if factor != F::from_int(0) {
            let result = -factor * input[from as usize];
            out[to as usize] = if is_mean { result / total[0] } else { result };
        } else if !is_backward {
            out[to as usize] = F::from_int(0);
        }
    }
}

/// Writes the gradient for every element of an input whose rows follow each other without gaps. Only one
/// element of a row has one, that of the class. With `log_softmax`, it is the gradient of the input of
/// that function, whose result is `y`: `grad - exp(y)·Σ grad`, where the sum has only one summand.
#[cube(launch_unchecked)]
fn nll_gradient<G: Numeric, F: Float>(
    grad: &[F],
    target: &[G],
    weight: &[F],
    total: &[F],
    y: &[F],
    out: &mut [F],
    errors: &[Atomic<u32>],
    count: u32,
    classes: u32,
    grad_stride: u32,
    target_stride: u32,
    code: u32,
    ignore_index: i64,
    #[comptime] has_weight: bool,
    #[comptime] is_mean: bool,
    #[comptime] log_softmax: bool,
    #[define(G)] _g: ElemType,
    #[define(F)] _f: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let row = i / classes;
        let place = row * target_stride;
        let (class, factor) = class_of::<G, F>(
            target,
            weight,
            errors,
            place,
            ignore_index,
            classes,
            code,
            has_weight,
        );
        let mut of_class = F::from_int(0);
        if factor != F::from_int(0) {
            let result = -factor * grad[(row * grad_stride) as usize];
            of_class = if is_mean { result / total[0] } else { result };
        }
        let own = select(i - row * classes == class, of_class, F::from_int(0));
        out[i as usize] = if log_softmax { own - y[i as usize].exp() * of_class } else { own };
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Nll {
    /// `log_softmax` and [`Nll::Sum`].
    CrossEntropy {
        target: Elem,
        has_weight: bool,
        is_mean: bool,
    },
    Gradient {
        elem: Elem,
        target: Elem,
        has_weight: bool,
        is_mean: bool,
        log_softmax: bool,
    },
    Sum {
        single: bool,
        elem: Elem,
        target: Elem,
        rank: u8,
        has_weight: bool,
        is_mean: bool,
    },
    Combine {
        elem: Elem,
        is_mean: bool,
    },
    Each {
        elem: Elem,
        target: Elem,
        rank: u8,
        has_weight: bool,
        is_mean: bool,
        is_backward: bool,
    },
}

impl Kernel for Nll {
    fn pair_rule(&self) -> Option<PairRule> {
        let is_sum = matches!(self, Nll::Sum { .. });
        is_sum.then_some(PairRule { input: 0, writes_between: true, join: join_cross_entropy })
    }

    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        match self {
            Nll::CrossEntropy { target: class, has_weight, is_mean } => {
                Box::new(cross_entropy::CrossEntropy::new(
                    target.settings([UNITS, 1, 1]),
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    (),
                    *has_weight,
                    *is_mean,
                    class.ty(),
                ))
            }
            Nll::Gradient { elem, target: class, has_weight, is_mean, log_softmax } => {
                Box::new(nll_gradient::NllGradient::new(
                    target.settings([UNITS, 1, 1]),
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    (),
                    (),
                    *has_weight,
                    *is_mean,
                    *log_softmax,
                    class.ty(),
                    elem.ty(),
                ))
            }
            Nll::Sum { elem, target: class, rank, has_weight, is_mean, single } => {
                let rank = usize::from(*rank);
                Box::new(nll_sum::NllSum::new(
                    target.settings([UNITS, 1, 1]),
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    (),
                    *has_weight,
                    *is_mean,
                    *single,
                    class.ty(),
                    elem.ty(),
                ))
            }
            Nll::Combine { elem, is_mean } => Box::new(nll_combine::NllCombine::new(
                target.settings([1, 1, 1]),
                device,
                properties,
                buffer(),
                buffer(),
                buffer(),
                buffer(),
                (),
                *is_mean,
                elem.ty(),
            )),
            Nll::Each { elem, target: class, rank, has_weight, is_mean, is_backward } => {
                let rank = usize::from(*rank);
                Box::new(nll_each::NllEach::new(
                    target.settings([UNITS, 1, 1]),
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    (),
                    *has_weight,
                    *is_mean,
                    *is_backward,
                    class.ty(),
                    elem.ty(),
                ))
            }
        }
    }
}

/// Makes one command of `log_softmax` and the sum of the losses. For many rows one group of threads would
/// be too slow, and long rows have a kernel that shares them among threads.
fn join_cross_entropy(softmax: Half, sum: Half) -> Option<Pair> {
    let kernel = sum.kernel.as_any().downcast_ref::<Nll>()?;
    let &Nll::Sum { elem: Elem::F32, target, rank: 1, has_weight, is_mean, single: false } = kernel else {
        return None;
    };
    let &[rows, classes, class_stride, code, _, input_stride, target_stride] = sum.words else {
        return None;
    };
    let is_dense = class_stride == 1 && (rows == 1 || input_stride == classes);
    if !is_dense
        || rows > UNITS
        || softmax_rows(softmax, SoftmaxKind::LogSoftmax) != Some((rows, classes))
    {
        return None;
    }
    use Access::{Read, Write};
    use Side::{After, Before};
    Some(Pair {
        kernel: Nll::CrossEntropy { target, has_weight, is_mean }.to_shared(),
        groups: [1, 1, 1],
        buffers: smallvec![
            (Before, 0, Read),
            (After, 1, Read),
            // Without weights, any buffer will do.
            if has_weight { (After, 2, Read) } else { (Before, 0, Read) },
            (Before, 2, Write),
            (After, 3, Write),
            (After, 4, Write),
            (After, 5, Write),
        ],
        floats: SmallVec::new(),
        longs: SmallVec::from_slice(sum.longs),
        words: smallvec![rows, classes, target_stride, code],
        part: Part::ALL,
    })
}

/// Makes one command of the gradients of the loss and of `log_softmax`.
pub(super) fn join_cross_entropy_backward(nll: Half, softmax: Half) -> Option<Pair> {
    let kernel = nll.kernel.as_any().downcast_ref::<Nll>()?;
    let &Nll::Gradient { elem, target, has_weight, is_mean, log_softmax: false } = kernel else {
        return None;
    };
    let (count, classes) = (nll.words[0], nll.words[1]);
    if softmax_rows(softmax, SoftmaxKind::LogBackward) != Some((count / classes, classes)) {
        return None;
    }
    let mut buffers: SmallVec<[(Side, u8, Access); 8]> = SmallVec::new();
    buffers.extend((0..4).map(|i| (Side::Before, i, Access::Read)));
    buffers.push((Side::After, 1, Access::Read));
    buffers.push((Side::After, 2, Access::Write));
    buffers.push((Side::Before, 6, Access::Write));
    Some(Pair {
        kernel: Nll::Gradient { elem, target, has_weight, is_mean, log_softmax: true }.to_shared(),
        groups: [count.div_ceil(UNITS), 1, 1],
        buffers,
        floats: SmallVec::new(),
        longs: SmallVec::from_slice(nll.longs),
        words: SmallVec::from_slice(nll.words),
        part: Part::ALL,
    })
}

/// How the rows lie in a tensor. `dims` are the numbers of its dimensions without the classes, the
/// innermost first, and is empty for a tensor with one element for all rows.
fn walk(meta: &TensorMeta, dims: &[usize], rank: usize) -> Walk {
    let mut strides: Numbers = dims.iter().map(|dim| meta.strides()[*dim]).collect();
    strides.resize(rank, 0);
    Walk { start: meta.storage_offset() as usize * meta.itemsize(), strides }
}

/// The dimensions of the rows in the input and in tensors without classes.
fn row_dims(input: &TensorMeta) -> (Vec<usize>, Vec<usize>, usize) {
    let rank = input.sizes().len();
    if rank == 1 {
        return (vec![], vec![], 0);
    }
    let in_input = (0..rank).rev().filter(|dim| *dim != 1).collect();
    (in_input, (0..rank - 1).rev().collect(), 1)
}

fn sizes_of(input: &TensorMeta, dims: &[usize]) -> Numbers {
    if dims.is_empty() {
        Numbers::from_elem(1, 1)
    } else {
        dims.iter().map(|dim| input.sizes()[*dim]).collect()
    }
}

/// `nll_loss_forward` and `nll_loss2d_forward`.
pub(crate) fn nll_kernel(
    inputs: &NllLossInputs,
    out: &Tensor,
    total_weight: &Tensor,
) -> Result<()> {
    if inputs.input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        nll_kernel(
            &NllLossInputs {
                input: opmath::input(&inputs.input)?,
                weight: opmath::optional(inputs.weight.as_ref())?,
                ..*inputs
            },
            &outputs.output(out)?,
            &outputs.output(total_weight)?,
        )?;
        return outputs.finish();
    }
    let NllLossInputs { input, target, weight, reduction, ignore_index } = inputs;
    let elem = Elem::real(input.dtype(), "nll_loss")?;
    // A single row without a batch has one loss in any case.
    let is_reduced = *reduction != Reduction::None || input.dim() == 1;
    let mut tensors = vec![
        (input, Access::Read),
        (*target, Access::Read),
        (out, Access::Write),
        (total_weight, Access::Write),
    ];
    tensors.extend(weight.as_ref().map(|weight| (weight, Access::Read)));
    let operands = KernelOperands::new(tensors);
    let device = input.device();
    let metas: Vec<&TensorMeta> = (0..4).map(|arg| operands.meta(arg)).collect();
    let (in_input, in_rows, class_dim) = row_dims(metas[0]);
    let sizes = sizes_of(metas[0], &in_input);
    let rank = sizes.len();
    let dims = Dims {
        walks: [
            walk(metas[0], &in_input, rank),
            walk(metas[1], &in_rows, rank),
            walk(metas[2], if is_reduced { &[] } else { &in_rows }, rank),
        ]
        .into_iter()
        .collect(),
        sizes,
    }
    .simplify();
    let (rows, classes) = (dims.numel(), metas[0].sizes()[class_dim]);
    torch_check!(dims.fits_32_bits(), "a tensor is too large for nll_loss on the GPU");

    let is_mean = *reduction == Reduction::Mean;
    let groups = (rows as u32).div_ceil(CHUNK).max(1);
    let is_divided = is_reduced && groups > 1;
    let between = if is_divided {
        let allocator = crate::allocator_for(device)?;
        let nbytes = groups as usize * elem.nbytes();
        Some((allocator.allocate(nbytes)?, allocator.allocate(nbytes)?))
    } else {
        None
    };
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let start = |arg: usize| {
        let meta = operands.meta(arg);
        meta.storage_offset() as usize * meta.itemsize()
    };
    let has_weight = weight.is_some();
    let weights = if has_weight { (memory(4)?, start(4)) } else { (memory(0)?, 0) };
    let out = (memory(2)?, start(2));
    let total = (memory(3)?, start(3));
    let class = Elem::stored(target.dtype(), "nll_loss")?;
    let numbers = [rows, classes, metas[0].strides()[class_dim], IndexCheck::NllLoss.code().into()];
    let walks = &dims.walks;

    let mut queue = queue(device)?;
    let errors = queue.index_errors()?;
    let rank = dims.rank() as u8;
    if !is_reduced {
        let kernel =
            Nll::Each { elem, target: class, rank, has_weight, is_mean: false, is_backward: false };
        let command = Command::new(&kernel, [(rows as u32).div_ceil(UNITS), 1, 1])
            .read(memory(0)?, walks[0].start, u32::MAX)
            .read(memory(1)?, walks[1].start, u32::MAX)
            .read(weights.0, weights.1, u32::MAX)
            .read(memory(0)?, 0, u32::MAX)
            .write(out.0, out.1, u32::MAX)
            .write(&errors, 0, 1)
            .dims(&numbers)
            .dims(&dims.sizes);
        let command = walks.iter().fold(command, |command, walk| command.dims(&walk.strides));
        queue.push(command.i64(*ignore_index))?;
        // The total weight is 0 then, as in the original.
        return super::copy::fill_zero(&mut queue, total, elem.nbytes());
    }
    let kernel =
        Nll::Sum { elem, target: class, rank, has_weight, is_mean: is_mean && !is_divided, single: device.is_cuda() && input.dim() == 1 };
    let (losses, sums): ((&DataPtr, usize), (&DataPtr, usize)) = match &between {
        Some((losses, sums)) => ((losses, 0), (sums, 0)),
        None => (out, total),
    };
    let command = Command::new(&kernel, [groups, 1, 1])
        .read(memory(0)?, walks[0].start, u32::MAX)
        .read(memory(1)?, walks[1].start, u32::MAX)
        .read(weights.0, weights.1, u32::MAX)
        .write(losses.0, losses.1, groups)
        .write(sums.0, sums.1, groups)
        .write(&errors, 0, 1)
        .dims(&numbers)
        .dims(&dims.sizes)
        .dims(&walks[0].strides)
        .dims(&walks[1].strides);
    queue.push(command.i64(*ignore_index))?;
    if is_divided {
        let kernel = Nll::Combine { elem, is_mean };
        let command = Command::new(&kernel, [1, 1, 1])
            .read(losses.0, 0, groups)
            .read(sums.0, 0, groups)
            .write(out.0, out.1, 1)
            .write(total.0, total.1, 1);
        queue.push(command.u32(groups))?;
    }
    Ok(())
}

/// `nll_loss_backward`. Writes every element of the gradient of the input.
pub(crate) fn nll_gradient_kernel(
    inputs: &NllLossInputs,
    grad_output: &Tensor,
    total_weight: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    if inputs.input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        nll_gradient_kernel(
            &NllLossInputs {
                input: opmath::input(&inputs.input)?,
                weight: opmath::optional(inputs.weight.as_ref())?,
                ..*inputs
            },
            &opmath::input(grad_output)?,
            &opmath::input(total_weight)?,
            &outputs.output(grad_input)?,
        )?;
        return outputs.finish();
    }
    let NllLossInputs { input, target, weight, reduction, ignore_index } = inputs;
    let elem = Elem::real(input.dtype(), "nll_loss_backward")?;
    let is_simple = grad_input.dim() == 2
        && grad_input.is_contiguous(MemoryFormat::Contiguous)
        && grad_input.numel() <= i64::from(u32::MAX);
    if !is_simple {
        ops::zero_::call(grad_input)?;
        if grad_input.numel() == 0 {
            return Ok(());
        }
        return nll_backward_kernel(inputs, grad_output, total_weight, grad_input);
    }
    if grad_input.numel() == 0 {
        return Ok(());
    }
    let mut tensors = vec![
        (grad_output, Access::Read),
        (*target, Access::Read),
        (total_weight, Access::Read),
        (grad_input, Access::Write),
    ];
    tensors.extend(weight.as_ref().map(|weight| (weight, Access::Read)));
    let operands = KernelOperands::new(tensors);
    let locked = operands.lock()?;
    let bind = |arg: usize| -> Result<(&DataPtr, usize)> {
        let meta = operands.meta(arg);
        let start = meta.storage_offset() as usize * meta.itemsize();
        Ok((locked.guard().data_ptr(meta.storage()?)?, start))
    };
    let stride = |arg: usize| operands.meta(arg).strides().first().copied().unwrap_or(0);
    let (count, classes) = (grad_input.numel(), grad_input.try_size(1)?);
    let kernel = Nll::Gradient {
        elem,
        target: Elem::stored(target.dtype(), "nll_loss")?,
        has_weight: weight.is_some(),
        is_mean: *reduction == Reduction::Mean,
        log_softmax: false,
    };
    let grad_stride = if *reduction == Reduction::None { stride(0) } else { 0 };
    let (grad, target, total, out) = (bind(0)?, bind(1)?, bind(2)?, bind(3)?);
    let weight = if weight.is_some() { bind(4)? } else { grad };
    let mut queue = queue(input.device())?;
    let errors = queue.index_errors()?;
    let command = Command::new(&kernel, [(count as u32).div_ceil(UNITS), 1, 1])
        .read(grad.0, grad.1, u32::MAX)
        .read(target.0, target.1, u32::MAX)
        .read(weight.0, weight.1, u32::MAX)
        .read(total.0, total.1, 1)
        // Only the kernel with `log_softmax` uses this one.
        .read(grad.0, grad.1, u32::MAX)
        .write(out.0, out.1, u32::MAX)
        .write(&errors, 0, 1)
        .dims(&[count, classes, grad_stride, stride(1), IndexCheck::NllLossBackward.code().into()]);
    queue.push(command.i64(*ignore_index))
}

/// `nll_loss_backward` and `nll_loss2d_backward`. The gradient of the input is zero already.
pub(crate) fn nll_backward_kernel(
    inputs: &NllLossInputs,
    grad_output: &Tensor,
    total_weight: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    if inputs.input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        nll_backward_kernel(
            &NllLossInputs {
                input: opmath::input(&inputs.input)?,
                weight: opmath::optional(inputs.weight.as_ref())?,
                ..*inputs
            },
            &opmath::input(grad_output)?,
            &opmath::input(total_weight)?,
            &outputs.updated(Some(grad_input))?.expect("given gradient"),
        )?;
        return outputs.finish();
    }
    let NllLossInputs { input, target, weight, reduction, ignore_index } = inputs;
    let elem = Elem::real(input.dtype(), "nll_loss_backward")?;
    let is_reduced = *reduction != Reduction::None;
    let mut tensors = vec![
        (grad_output, Access::Read),
        (*target, Access::Read),
        (grad_input, Access::Write),
        (total_weight, Access::Read),
    ];
    tensors.extend(weight.as_ref().map(|weight| (weight, Access::Read)));
    let operands = KernelOperands::new(tensors);
    let output = operands.meta(2);
    let (in_input, in_rows, class_dim) = row_dims(output);
    let sizes = sizes_of(output, &in_input);
    let rank = sizes.len();
    let dims = Dims {
        walks: [
            walk(operands.meta(0), if is_reduced { &[] } else { &in_rows }, rank),
            walk(operands.meta(1), &in_rows, rank),
            walk(output, &in_input, rank),
        ]
        .into_iter()
        .collect(),
        sizes,
    }
    .simplify();
    torch_check!(dims.fits_32_bits(), "a tensor is too large for nll_loss on the GPU");
    torch_internal_assert!(dims.numel() > 0);
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let start = |arg: usize| {
        let meta = operands.meta(arg);
        meta.storage_offset() as usize * meta.itemsize()
    };
    let has_weight = weight.is_some();
    let weights = if has_weight { (memory(4)?, start(4)) } else { (memory(0)?, 0) };
    let kernel = Nll::Each {
        elem,
        target: Elem::stored(target.dtype(), "nll_loss")?,
        rank: dims.rank() as u8,
        has_weight,
        is_mean: *reduction == Reduction::Mean,
        is_backward: true,
    };
    let rows = dims.numel();
    let mut queue = queue(input.device())?;
    let errors = queue.index_errors()?;
    let code = IndexCheck::NllLossBackward.code().into();
    let command = Command::new(&kernel, [(rows as u32).div_ceil(UNITS), 1, 1])
        .read(memory(0)?, dims.walks[0].start, u32::MAX)
        .read(memory(1)?, dims.walks[1].start, u32::MAX)
        .read(weights.0, weights.1, u32::MAX)
        .read(memory(3)?, start(3), 1)
        .write(memory(2)?, dims.walks[2].start, u32::MAX)
        .write(&errors, 0, 1)
        .dims(&[rows, output.sizes()[class_dim], output.strides()[class_dim], code])
        .dims(&dims.sizes);
    let command = dims.walks.iter().fold(command, |command, walk| command.dims(&walk.strides));
    queue.push(command.i64(*ignore_index))
}
