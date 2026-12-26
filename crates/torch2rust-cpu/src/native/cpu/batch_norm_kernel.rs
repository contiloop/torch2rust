// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/batch_norm_kernel.cpp (missing: loops for channels last)

//! Batch normalization.
//!
//! The statistics of a channel are added up in `f64`, as in the original.

use super::loops::grain;
use super::vec::functional::{from_fn, inlined, lanes_below, map};
use super::vec::{Isa, Kernel, Real, Vectorized, with_isa};
use crate::engine::{get_num_threads, parallel_for};
use torch2rust_aten::native::normalization::{BatchNorm, BatchNormBackward};
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_opmath};
use torch2rust_c10::{Access, Result, SharedPtr};

/// The sizes `[batch, channels, everything else]`.
#[derive(Debug, Clone, Copy)]
struct Shape {
    batch: usize,
    channels: usize,
    len: usize,
}

impl Shape {
    fn of(tensor: &Tensor) -> Shape {
        let sizes = tensor.sizes();
        Shape { batch: sizes[0] as usize, channels: sizes[1] as usize, len: sizes[2] as usize }
    }

    /// How many channels or rows are worth a thread, if each has so many elements.
    fn grain(elements: usize) -> usize {
        grain::SIMPLE.div_ceil(elements)
    }

    /// The elements of a channel.
    fn count(&self) -> f64 {
        self.batch as f64 * self.len as f64
    }
}

/// A tensor with an element for each channel.
#[derive(Clone, Copy)]
struct Channels {
    data: SharedPtr,
    stride: usize,
}

impl Channels {
    fn new(locked: &crate::native::cpu::opmath::MathOperands, arg: usize) -> Channels {
        Channels { data: locked.ptr(arg), stride: locked.meta(arg).strides()[0] as usize }
    }

    /// The address of the element for a channel.
    fn at<T>(self, channel: usize) -> *mut T {
        self.data.get().cast::<T>().wrapping_add(channel * self.stride)
    }

    /// # Safety
    /// The tensor is locked and has the channel.
    unsafe fn read<T: Real>(self, channel: usize) -> f64 {
        // SAFETY: the caller vouches for it.
        unsafe { *self.at::<T>(channel) }.to_f64()
    }

    /// # Safety
    /// As for [`Channels::read`]. The tensor is locked for writing, and nobody else uses the element.
    unsafe fn write<T: Real>(self, channel: usize, value: f64) {
        // SAFETY: the caller vouches for it.
        unsafe { *self.at::<T>(channel) = T::from_f64(value) };
    }
}

/// Adds up `f` of the elements of a channel in all images, in `f64`. `f` of zeros is zero.
struct Sums<T, F, const N: usize> {
    shape: Shape,
    /// The first element of the channel in each operand.
    from: [*const T; N],
    f: F,
}

/// What [`Sums`] adds up, for any kind of vectors.
trait Summand<const N: usize, const S: usize>: Copy {
    fn of<V: Vectorized>(self, x: [V; N]) -> [V; S];
}

impl<T: Real, F> Sums<T, F, 0> {
    #[inline(always)]
    fn total<const N: usize, const S: usize>(shape: Shape, from: [*const T; N], f: F) -> [f64; S]
    where
        F: Summand<N, S>,
    {
        struct Run<T, F, const N: usize, const S: usize>(Sums<T, F, N>);

        impl<T: Real, F: Summand<N, S>, const N: usize, const S: usize> Kernel for Run<T, F, N, S> {
            type Output = [f64; S];

            #[inline(always)]
            fn run<I: Isa>(self) -> [f64; S] {
                // SAFETY: `Sums::total` is only called for channels of operands that are locked.
                unsafe { self.0.run::<T::LongVec<I>, S>() }
            }
        }

        with_isa(Run(Sums { shape, from, f }))
    }
}

impl<T: Real, F, const N: usize> Sums<T, F, N> {
    /// # Safety
    /// The channel can be read in every operand.
    #[inline(always)]
    unsafe fn run<V: Vectorized<Element = T>, const S: usize>(self) -> [f64; S]
    where
        F: Summand<N, S>,
    {
        let Sums { shape, from, f } = self;
        let mut sums = [[V::Double::zero(); 2]; S];
        for image in 0..shape.batch {
            let start = image * shape.channels * shape.len;
            for i in (0..shape.len).step_by(V::SIZE) {
                let count = V::SIZE.min(shape.len - i);
                // SAFETY: the loops stay inside the channel.
                let x = from_fn(inlined!(|arg| unsafe {
                    let from = from[arg].add(start + i);
                    if count == V::SIZE { V::loadu(from) } else { V::loadu_first(from, count) }
                }));
                // The other lanes of the last vector are zeros and must not count.
                let mut terms = f.of(x);
                if count < V::SIZE {
                    let mask = lanes_below::<V>(count);
                    terms = from_fn(inlined!(|k| V::select(mask, terms[k], V::zero())));
                }
                for (sum, term) in sums.iter_mut().zip(terms) {
                    let halves = term.widen();
                    *sum = [sum[0] + halves[0], sum[1] + halves[1]];
                }
            }
        }
        // The halves of a vector of `f64` are both the whole vector.
        let is_double = V::Double::SIZE == V::SIZE;
        from_fn(inlined!(|k| {
            let [low, high] = sums[k];
            let total = if is_double { low } else { low + high };
            total.sum()
        }))
    }
}

/// `x`
#[derive(Clone, Copy)]
struct Identity;

impl Summand<1, 1> for Identity {
    #[inline(always)]
    fn of<V: Vectorized>(self, x: [V; 1]) -> [V; 1] {
        x
    }
}

/// `(x - mean)²`
#[derive(Clone, Copy)]
struct SquaredDistance(f64);

impl Summand<1, 1> for SquaredDistance {
    #[inline(always)]
    fn of<V: Vectorized>(self, [x]: [V; 1]) -> [V; 1] {
        let distance = x - V::constant(self.0);
        [distance * distance]
    }
}

/// The gradient, and its product with `x - mean`
#[derive(Clone, Copy)]
struct GradientSums(f64);

impl Summand<2, 2> for GradientSums {
    #[inline(always)]
    fn of<V: Vectorized>(self, [x, grad]: [V; 2]) -> [V; 2] {
        [grad, (x - V::constant(self.0)) * grad]
    }
}

/// What is computed from each element of a channel.
#[derive(Clone, Copy)]
enum Function {
    /// `(x - mean) * factor + bias`. The original computes `x * factor + (bias - mean * factor)`, whose
    /// parts are much larger than the result if the variance is small.
    Linear { mean: f64, factor: f64, bias: f64 },
    /// `(grad - grad_mean - (x - mean) * slope) * factor`
    Centered { grad_mean: f64, mean: f64, slope: f64, factor: f64 },
}

/// The place of a function that is not known yet.
const NOTHING: Function = Function::Linear { mean: 0.0, factor: 0.0, bias: 0.0 };

/// Computes a row of a channel. The inputs are `[grad, x]`, or the same row twice.
struct Row<T> {
    function: Function,
    out: *mut T,
    from: [*const T; 2],
    len: usize,
}

impl<T: Real> Kernel for Row<T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let Row { function, out, from, len } = self;
        let splat = T::Vec::<I>::constant;
        // SAFETY: the kernels below pass rows of operands that are locked.
        unsafe {
            match function {
                Function::Linear { mean, factor, bias } => {
                    let [mean, factor, bias] = [mean, factor, bias].map(splat);
                    map(
                        out,
                        [from[0]],
                        len,
                        inlined!(|[x]: [T::Vec<I>; 1]| (x - mean).mul_add(factor, bias)),
                    );
                }
                Function::Centered { grad_mean, mean, slope, factor } => {
                    let [grad_mean, mean, slope, factor] =
                        [grad_mean, mean, slope, factor].map(splat);
                    map(
                        out,
                        from,
                        len,
                        inlined!(|[grad, x]: [T::Vec<I>; 2]| {
                            (x - mean).neg_mul_add(slope, grad - grad_mean) * factor
                        }),
                    );
                }
            }
        }
    }
}

/// Whether a thread computes the rows of a channel while its elements are still in the cache, instead of
/// going through memory in order. On a Xeon 6975P this made the gradient 1.3 times as fast and the other
/// direction 1.2 times. On an EPYC 9V74, the gradient took up to a fifth longer and the other direction as
/// long as before. On an M4 Pro, whose cores share their second cache, the gradient was slower.
const KEEPS_CHANNELS: bool = cfg!(target_arch = "x86_64");

/// Finds the function of each channel and computes the rows with it. `find` gets a channel, and `compute`
/// a row, which is a channel of an image.
fn for_each_channel(
    shape: Shape,
    find: impl Fn(usize) -> Function + Sync,
    compute: impl Fn(usize, Function) + Sync,
) {
    let grain = Shape::grain(shape.batch * shape.len);
    if KEEPS_CHANNELS && shape.channels >= 2 * get_num_threads() {
        return parallel_for(0..shape.channels, grain, |channels| {
            for channel in channels {
                let function = find(channel);
                for image in 0..shape.batch {
                    compute(image * shape.channels + channel, function);
                }
            }
        });
    }
    let mut functions = vec![NOTHING; shape.channels];
    let results = SharedPtr::new(functions.as_mut_ptr().cast());
    parallel_for(0..shape.channels, grain, |channels| {
        for channel in channels {
            // SAFETY: the vector has a place for each channel, which belongs to this thread.
            unsafe { results.get().cast::<Function>().add(channel).write(find(channel)) };
        }
    });
    parallel_for(0..shape.batch * shape.channels, Shape::grain(shape.len), |rows| {
        for row in rows {
            compute(row, functions[row % shape.channels]);
        }
    });
}

pub fn batch_norm_kernel(args: &BatchNorm) -> Result<()> {
    let shape = Shape::of(args.input);
    let mut operands = vec![(args.output, Access::Write), (args.input, Access::Read)];
    let per_channel = args.per_channel;
    let running = if args.training.is_some() { Access::Write } else { Access::Read };
    let statistics = args.training.as_ref();
    let optional = [
        (per_channel.weight, Access::Read),
        (per_channel.bias, Access::Read),
        (per_channel.running_mean, running),
        (per_channel.running_var, running),
        (statistics.map(|statistics| statistics.mean), Access::Write),
        (statistics.map(|statistics| statistics.invstd), Access::Write),
    ];
    let mut places = [None; 6];
    for (place, (tensor, access)) in places.iter_mut().zip(optional) {
        if let Some(tensor) = tensor {
            *place = Some(operands.len());
            operands.push((tensor, access));
        }
    }
    let operands = KernelOperands::new(operands);
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let [weight, bias, running_mean, running_var, mean, invstd] =
        places.map(|place| place.map(|arg| Channels::new(&locked, arg)));
    let (out, input) = (locked.ptr(0), locked.ptr(1));
    at_dispatch_opmath!(operands.meta(0).dtype(), "batch_norm", T => {
        let find = |channel: usize| {
            // SAFETY: the operands are locked and have this channel, which belongs to this thread.
            unsafe {
                let read = |tensor: Option<Channels>, default: f64| {
                    tensor.map_or(default, |tensor| tensor.read::<T>(channel))
                };
                let (mean, invstd) = if let (Some(statistics), Some(mean), Some(invstd)) =
                    (statistics, mean, invstd)
                {
                    let (count, momentum) = (shape.count(), statistics.momentum);
                    let from = [input.get().cast::<T>().add(channel * shape.len).cast_const()];
                    let [sum]: [f64; 1] = Sums::total(shape, from, Identity);
                    mean.write::<T>(channel, sum / count);
                    let new_mean = mean.read::<T>(channel);
                    let [squares]: [f64; 1] =
                        Sums::total(shape, from, SquaredDistance(new_mean));
                    let saved = operands.meta(places[4].expect("training saves the mean")).dtype();
                    // Normalization.cpp stores _var_sum in bfloat16 for an
                    // unmixed bfloat16 input, and in float for float16.
                    let bf = saved == torch2rust_c10::ScalarType::BFloat16;
                    let stored = |x| if bf { super::opmath::round(x, saved) } else { x };
                    let squares = stored(squares);
                    let var = stored(squares / count) + args.eps;
                    invstd.write::<T>(channel, if var == 0.0 { 0.0 } else { 1.0 / var.sqrt() });
                    for (running, new) in
                        [(running_mean, new_mean), (running_var, squares / (count - 1.0))]
                    {
                        if let Some(running) = running {
                            let old = running.read::<T>(channel);
                            running.write::<T>(channel, momentum * new + (1.0 - momentum) * old);
                        }
                    }
                    (super::opmath::round(new_mean, saved), super::opmath::round(invstd.read::<T>(channel), saved))
                } else {
                    let var = read(running_var, 1.0) + args.eps;
                    (read(running_mean, 0.0), 1.0 / var.sqrt())
                };
                let (factor, bias) = (invstd * read(weight, 1.0), read(bias, 0.0));
                Function::Linear { mean, factor, bias }
            }
        };
        for_each_channel(shape, find, |row, function| {
            let start = row * shape.len;
            let from = input.get().cast::<T>().wrapping_add(start).cast_const();
            let out = out.get().cast::<T>().wrapping_add(start);
            with_isa(Row { function, out, from: [from; 2], len: shape.len });
        });
        Ok(())
    })
}

pub fn batch_norm_backward_kernel(args: &BatchNormBackward) -> Result<()> {
    let shape = Shape::of(args.input);
    let [mean, spread] = args.statistics;
    let mut operands = vec![
        (args.grad_output, Access::Read),
        (args.input, Access::Read),
        (mean, Access::Read),
        (spread, Access::Read),
    ];
    let optional = [
        (args.weight, Access::Read),
        (args.grad_weight, Access::Write),
        (args.grad_bias, Access::Write),
        (args.grad_input, Access::Write),
    ];
    let mut places = [None; 4];
    for (place, (tensor, access)) in places.iter_mut().zip(optional) {
        if let Some(tensor) = tensor {
            *place = Some(operands.len());
            operands.push((tensor, access));
        }
    }
    let operands = KernelOperands::new(operands);
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    let (grad, input) = (locked.ptr(0), locked.ptr(1));
    let [mean, spread] = [2, 3].map(|arg| Channels::new(&locked, arg));
    let [weight, grad_weight, grad_bias] =
        from_fn(|i| places[i].map(|arg| Channels::new(&locked, arg)));
    let grad_input = places[3].map(|arg| locked.ptr(arg));
    at_dispatch_opmath!(operands.meta(0).dtype(), "batch_norm_backward", T => {
        let find = |channel: usize| {
            // SAFETY: the operands are locked and have this channel, which belongs to this thread.
            unsafe {
                let (mean, mut invstd) = (mean.read::<T>(channel), spread.read::<T>(channel));
                if !args.training {
                    invstd = 1.0 / (invstd + args.eps).sqrt();
                }
                let weight = weight.map_or(1.0, |weight| weight.read::<T>(channel));
                let factor = invstd * weight;
                let mut function = Function::Linear { mean: 0.0, factor, bias: 0.0 };
                // In evaluation mode, the gradient of the input alone needs no sums.
                if args.training || grad_weight.is_some() || grad_bias.is_some() {
                    let start = channel * shape.len;
                    let from =
                        [input, grad].map(|from| from.get().cast::<T>().add(start).cast_const());
                    let [sum, product] = Sums::total(shape, from, GradientSums(mean));
                    if let Some(out) = grad_weight {
                        out.write::<T>(channel, product * invstd);
                    }
                    if let Some(out) = grad_bias {
                        out.write::<T>(channel, sum);
                    }
                    if args.training {
                        let slope = product * invstd * invstd / shape.count();
                        let grad_mean = sum / shape.count();
                        function = Function::Centered { grad_mean, mean, slope, factor };
                    }
                }
                function
            }
        };
        for_each_channel(shape, find, |row, function| {
            let Some(out) = grad_input else { return };
            let start = row * shape.len;
            let from = [grad, input]
                .map(|from| from.get().cast::<T>().wrapping_add(start).cast_const());
            let out = out.get().cast::<T>().wrapping_add(start);
            with_isa(Row { function, out, from, len: shape.len });
        });
        Ok(())
    })
}
