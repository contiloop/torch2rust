// SPDX-License-Identifier: BSD-3-Clause

//! Plain kernels for the CPU, only for the tests of this crate: one loop, one element at a time, and
//! every number as a [`Scalar`]. They let the tests compare the values of composite operators with
//! PyTorch before `torch2rust-cpu` exists, and use the interface for backends in every way it has.

mod images;

use torch2rust_aten::{kernel_family, kernel_table};

include!("reference/pointwise.rs");
include!("reference/reductions.rs");
include!("reference/shapes.rs");
include!("reference/random.rs");
include!("reference/linalg.rs");
include!("reference/fft.rs");
include!("reference/convolution.rs");
include!("reference/layers.rs");
include!("reference/optim.rs");
include!("reference/sparse.rs");
include!("reference/amp.rs");
include!("reference/core.rs");

use std::sync::Once;
use torch2rust_aten::distributions_helper::{
    BernoulliDistribution, NormalDistribution, Real, UniformIntFromToDistribution,
    UniformRealDistribution, normal_fill, randperm, uniform_int, uniform_int_full_range,
};
use torch2rust_aten::kernels::CpuKernels;
use torch2rust_aten::native::activation::GeluType;
use torch2rust_aten::native::binary_ops::RoundingMode;
use torch2rust_aten::native::distributions::{RandomRange, Sampled};
use torch2rust_aten::native::embedding::EmbeddingGrads;
use torch2rust_aten::native::group_norm::{Groups, NormBackwardInputs, NormGrads, NormInputs};
use torch2rust_aten::native::indexing_utils::ReductionType;
use torch2rust_aten::native::loss_nll::NllLossInputs;
use torch2rust_aten::native::transformers::attention::{
    self, AttentionBackwardInputs, AttentionGrads, AttentionInputs,
};
use torch2rust_aten::native::*;
use torch2rust_aten::{
    Backend, CPUGeneratorImpl, Generator, KernelOperands, LoopNest, Reduction, Tensor,
    TensorIterator, at_dispatch_floating_types, at_dispatch_stored_types, context, ops,
    register_backend, with_cpu_generator,
};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{
    Access, Device, DeviceType, Element, MemoryFormat, Result, Scalar, ScalarType, torch_check,
    torch_check_index, torch_check_not_implemented,
};

struct ReferenceCpu;

impl Backend for ReferenceCpu {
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
        let (to, from) = (iterator.dtype(0), iterator.dtype(1));
        let locked = iterator.lock()?;
        let conj = iterator.meta(0).is_conj() != iterator.meta(1).is_conj();
        let neg = iterator.meta(0).is_neg() != iterator.meta(1).is_neg();
        each(&locked, |ptrs| {
            let mut value = load(ptrs[1], from);
            if conj {
                value = value.conj();
            }
            if neg {
                value = value.negate().unwrap();
            }
            store(ptrs[0], to, value);
        });
        Ok(())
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

pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_backend(&ReferenceCpu, || cpu_kernels().register()));
}

/// Reads an element. A `bool` is read as a byte, because memory that was never written may hold
/// any.
fn load(place: *const u8, dtype: ScalarType) -> Scalar {
    if dtype == ScalarType::Bool {
        // SAFETY: as below.
        return Scalar::Bool(unsafe { place.read() } != 0);
    }
    torch2rust_aten::at_dispatch_stored_and_complex!(dtype, "load", T => {
        // SAFETY: every caller passes the address of an element of this type in a storage that is
        // locked by the running kernel. Elements are aligned and initialized.
        Ok(unsafe { place.cast::<T>().read() }.into())
    })
    .unwrap()
}

fn store(place: *mut u8, dtype: ScalarType, value: Scalar) {
    torch2rust_aten::at_dispatch_stored_and_complex!(dtype, "store", T => {
        // SAFETY: as in `load`, and the storage is locked for writing.
        unsafe { place.cast::<T>().write(T::from_scalar(value)) };
        Ok(())
    })
    .unwrap();
}

/// Calls `body` with the addresses of the operands for every element.
fn each(nest: &LoopNest, mut body: impl FnMut(&[*mut u8])) {
    let count = nest.ntensors();
    nest.serial_for_each(0..nest.numel(), |ptrs, strides, size0, size1| {
        for j in 0..size1 {
            for i in 0..size0 {
                let offset = |arg: usize| (i * strides[arg] + j * strides[count + arg]) as isize;
                let places: Vec<*mut u8> =
                    (0..count).map(|arg| ptrs[arg].wrapping_byte_offset(offset(arg))).collect();
                body(&places);
            }
        }
    });
}

/// Copies the elements of the second operand to the first.
pub fn copy_elements(nest: &LoopNest, to: ScalarType, from: ScalarType) {
    each(nest, |places| store(places[0], to, load(places[1], from)));
}

/// One output, computed from the inputs.
fn elementwise(iter: &mut TensorIterator, f: impl Fn(&[Scalar]) -> Scalar) -> Result<()> {
    let dtypes: Vec<ScalarType> = (0..iter.ntensors()).map(|arg| iter.dtype(arg)).collect();
    let locked = iter.lock()?;
    each(&locked, |places| {
        let inputs = places[1..].iter().zip(&dtypes[1..]);
        let inputs: Vec<Scalar> = inputs.map(|(place, dtype)| load(*place, *dtype)).collect();
        store(places[0], dtypes[0], f(&inputs));
    });
    Ok(())
}

/// Combines the elements that belong to one output.
fn reduce(
    iter: &mut TensorIterator,
    start: Scalar,
    f: impl Fn(Scalar, Scalar) -> Scalar,
) -> Result<()> {
    let (out, input) = (iter.dtype(0), iter.dtype(1));
    let locked = iter.lock()?;
    locked.foreach_reduced_elt(|nest| {
        let mut result = start;
        each(nest, |places| result = f(result, load(places[1], input)));
        store(nest.data_ptr(0).get(), out, result);
        Ok(())
    })
}

/// Like [`reduce`], for a function that needs all elements of an output at once. They come in the
/// order of the input.
fn reduce_list(iter: &mut TensorIterator, f: impl Fn(&[Scalar]) -> Scalar) -> Result<()> {
    let (out, input) = (iter.dtype(0), iter.dtype(1));
    let locked = iter.lock()?;
    locked.foreach_reduced_elt(|nest| {
        let mut elements = Vec::new();
        each(nest, |places| elements.push(load(places[1], input)));
        store(nest.data_ptr(0).get(), out, f(&elements));
        Ok(())
    })
}

/// The first element that `is_better` than all others, and its place.
fn best(elements: &[Scalar], is_better: impl Fn(f64, f64) -> bool) -> (usize, Scalar) {
    let mut places = 0..elements.len();
    let first = places.next().expect("there are elements");
    let place = places.fold(first, |best, place| {
        let [a, b] = [place, best].map(|place| f64::from_scalar(elements[place]));
        if is_better(a, b) { place } else { best }
    });
    (place, elements[place])
}

/// Computes in the category of the arguments.
fn arithmetic(
    a: Scalar,
    b: Scalar,
    real: impl Fn(f64, f64) -> f64,
    integer: impl Fn(i64, i64) -> i64,
) -> Scalar {
    if a.is_floating_point() || b.is_floating_point() {
        Scalar::Double(real(f64::from_scalar(a), f64::from_scalar(b)))
    } else {
        Scalar::Long(integer(i64::from_scalar(a), i64::from_scalar(b)))
    }
}

type Complex = torch2rust_c10::Complex<f64>;

fn add(a: Scalar, b: Scalar) -> Scalar {
    if a.is_complex() || b.is_complex() {
        return (Complex::from_scalar(a) + Complex::from_scalar(b)).into();
    }
    arithmetic(a, b, |a, b| a + b, i64::wrapping_add)
}

fn mul(a: Scalar, b: Scalar) -> Scalar {
    if a.is_complex() || b.is_complex() {
        return (Complex::from_scalar(a) * Complex::from_scalar(b)).into();
    }
    arithmetic(a, b, |a, b| a * b, i64::wrapping_mul)
}

fn real(f: impl Fn(f64) -> f64) -> impl Fn(&[Scalar]) -> Scalar {
    move |x| Scalar::Double(f(f64::from_scalar(x[0])))
}

/// The same for a kernel whose inputs come from [`elementwise`].
fn reals<const N: usize>(f: impl Fn([f64; N]) -> f64) -> impl Fn(&[Scalar]) -> Scalar {
    move |x| Scalar::Double(f(std::array::from_fn(|i| f64::from_scalar(x[i]))))
}

fn clamp(x: Scalar, min: Option<Scalar>, max: Option<Scalar>) -> Scalar {
    let is_less = |a: Scalar, b: Scalar| f64::from_scalar(a) < f64::from_scalar(b);
    let x = min.map_or(x, |min| if is_less(x, min) { min } else { x });
    max.map_or(x, |max| if is_less(max, x) { max } else { x })
}

/// The number in the type of the elements, which can wrap around.
fn in_type(value: Scalar, dtype: ScalarType) -> Scalar {
    torch2rust_aten::at_dispatch_stored_and_complex!(dtype, "in_type", T => Ok(T::from_scalar(value).into())).unwrap()
}

fn clamp_kernel(iter: &mut TensorIterator, min: Option<Scalar>, max: Option<Scalar>) -> Result<()> {
    let [min, max] = [min, max].map(|limit| limit.map(|limit| in_type(limit, iter.dtype(0))));
    elementwise(iter, |x| clamp(x[0], min, max))
}

fn sign(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x.signum() }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The normal distribution up to `x`, by its series. The tests have small numbers only.
fn normal_cdf(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    for n in 1..60 {
        term *= -x * x / f64::from(2 * n);
        sum += term / f64::from(2 * n + 1);
    }
    0.5 + sum / std::f64::consts::TAU.sqrt()
}

fn normal_pdf(x: f64) -> f64 {
    (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt()
}

/// The inner function of the approximation of `gelu`, and its derivative.
fn gelu_inner(x: f64) -> (f64, f64) {
    let (beta, kappa) = ((2.0 / std::f64::consts::PI).sqrt(), 0.044715);
    (beta * (x + kappa * x.powi(3)), beta * (1.0 + 3.0 * kappa * x * x))
}

fn compare(f: impl Fn(f64, f64) -> bool) -> impl Fn(&[Scalar]) -> Scalar {
    move |x| Scalar::Bool(f(f64::from_scalar(x[0]), f64::from_scalar(x[1])))
}

fn truth(x: Scalar) -> bool {
    bool::from_scalar(x)
}

/// The places of the elements of a tensor in row-major order, in bytes from the first.
fn offsets(sizes: &[i64], strides: &[i64], itemsize: i64) -> Vec<i64> {
    let mut result = vec![0];
    for (size, stride) in sizes.iter().zip(strides) {
        result = result
            .into_iter()
            .flat_map(|start| (0..*size).map(move |i| start + i * stride * itemsize))
            .collect();
    }
    result
}

/// A tensor as a list of numbers in row-major order.
fn read(tensor: &Tensor) -> Result<Vec<Scalar>> {
    let operands = KernelOperands::new([(tensor, Access::Read)]);
    let (locked, meta) = (operands.lock()?, operands.meta(0));
    let places = offsets(meta.sizes(), meta.strides(), meta.itemsize() as i64);
    let place = |offset| locked.ptr(0).byte_offset(offset).get().cast_const();
    Ok(places.into_iter().map(|offset| load(place(offset), meta.dtype())).collect())
}

/// Writes a list of numbers in row-major order.
fn write(tensor: &Tensor, values: &[Scalar]) -> Result<()> {
    let operands = KernelOperands::new([(tensor, Access::Write)]);
    let (locked, meta) = (operands.lock()?, operands.meta(0));
    let places = offsets(meta.sizes(), meta.strides(), meta.itemsize() as i64);
    assert_eq!(places.len(), values.len());
    for (offset, value) in places.into_iter().zip(values) {
        store(locked.ptr(0).byte_offset(offset).get(), meta.dtype(), *value);
    }
    Ok(())
}

/// The sizes, or `[1]` for a tensor without dimensions.
fn nonempty(tensor: &Tensor) -> Vec<i64> {
    let sizes = tensor.sizes();
    if sizes.is_empty() { vec![1] } else { sizes.to_vec() }
}

fn row_major(sizes: &[i64]) -> Vec<i64> {
    let mut strides = vec![1; sizes.len()];
    for dim in (1..sizes.len()).rev() {
        strides[dim - 1] = strides[dim] * sizes[dim];
    }
    strides
}

/// The place in `target` for every element of `index`, whose value replaces the coordinate `dim`.
fn places_by_index(target: &[i64], index: &Tensor, dim: i64) -> Result<Vec<usize>> {
    let (sizes, strides) = (nonempty(index), row_major(target));
    let mut own = strides.clone();
    own[dim as usize] = 0;
    let bases = offsets(&sizes, &own, 1);
    let values = read(index)?.into_iter().map(i64::from_scalar);
    let place = |(base, value): (i64, i64)| {
        torch_check!(
            (0..target[dim as usize]).contains(&value),
            "index {value} is out of bounds for dimension {dim} with size {}",
            target[dim as usize]
        );
        Ok((base + value * strides[dim as usize]) as usize)
    };
    bases.into_iter().zip(values).map(place).collect()
}

fn scatter(
    out: &Tensor,
    dim: i64,
    index: &Tensor,
    value: impl Fn(usize) -> Scalar,
    f: impl Fn(Scalar, Scalar) -> Scalar,
) -> Result<()> {
    let mut values = read(out)?;
    for (i, place) in places_by_index(&nonempty(out), index, dim)?.into_iter().enumerate() {
        values[place] = f(values[place], value(i));
    }
    write(out, &values)
}

/// The values of a source that is at least as long as the index in every dimension.
fn scatter_source(src: &Tensor, index: &Tensor) -> Result<Vec<Scalar>> {
    let values = read(src)?;
    let places = offsets(&nonempty(index), &row_major(&nonempty(src)), 1);
    Ok(places.into_iter().map(|place| values[place as usize]).collect())
}

/// `beta * self + alpha * a @ b` for every matrix of a batch.
fn matmul(
    addend: Option<(&Tensor, Scalar)>,
    a: &Tensor,
    b: &Tensor,
    alpha: Scalar,
    out: &Tensor,
) -> Result<()> {
    let (x, y) = (read(a)?, read(b)?);
    let sizes = a.sizes();
    let (n, m) = (sizes[sizes.len() - 2] as usize, sizes[sizes.len() - 1] as usize);
    let p = if b.dim() == 1 { 1 } else { b.try_size(-1)? as usize };
    let batches = if sizes.len() == 3 { sizes[0] as usize } else { 1 };
    let old = match addend {
        Some((tensor, beta)) if !beta.equal(0.0) => {
            let expanded = linear_algebra::expand_addend(tensor, out)?;
            Some(read(&expanded)?.into_iter().map(|x| mul(beta, x)).collect::<Vec<_>>())
        }
        _ => None,
    };
    let mut result = Vec::new();
    for batch in 0..batches {
        for i in 0..n {
            for j in 0..p {
                let term = |k: usize| mul(x[(batch * n + i) * m + k], y[(batch * m + k) * p + j]);
                let sum = (0..m).map(term).fold(Scalar::Long(0), add);
                let sum = mul(alpha, sum);
                result.push(old.as_ref().map_or(sum, |old| add(old[result.len()], sum)));
            }
        }
    }
    write(out, &result)
}

/// Runs `f` on every line of the tensor along a dimension.
fn along(input: &Tensor, dim: i64, out: &Tensor, f: impl Fn(&[f64]) -> Vec<f64>) -> Result<()> {
    let (values, sizes) = (read(input)?, nonempty(input));
    let (strides, dim) = (row_major(&sizes), dim as usize);
    let mut result = vec![Scalar::Long(0); values.len()];
    let mut starts = sizes.clone();
    starts[dim] = 1;
    for start in offsets(&starts, &strides, 1) {
        let places: Vec<usize> =
            (0..sizes[dim]).map(|i| (start + i * strides[dim]) as usize).collect();
        let line: Vec<f64> = places.iter().map(|place| f64::from_scalar(values[*place])).collect();
        for (place, value) in places.into_iter().zip(f(&line)) {
            result[place] = Scalar::Double(value);
        }
    }
    write(out, &result)
}

/// Every line of the tensor along a dimension becomes one with the elements at the places that
/// `choose` returns.
fn select_along(
    input: &Tensor,
    dim: i64,
    values: &Tensor,
    indices: &Tensor,
    choose: impl Fn(&[Scalar]) -> Vec<usize>,
) -> Result<()> {
    let (elements, sizes, dim) = (read(input)?, nonempty(input), dim as usize);
    let (strides, mut starts) = (row_major(&sizes), sizes.clone());
    starts[dim] = 1;
    let mut lines = Vec::new();
    for start in offsets(&starts, &strides, 1) {
        let at = |i: i64| elements[(start + i * strides[dim]) as usize];
        let line: Vec<Scalar> = (0..sizes[dim]).map(at).collect();
        lines.push(choose(&line).into_iter().map(|i| (line[i], i)).collect::<Vec<_>>());
    }
    let mut target = sizes;
    target[dim] = lines[0].len() as i64;
    let target_strides = row_major(&target);
    let mut chosen = vec![(Scalar::Long(0), 0); target.iter().product::<i64>() as usize];
    for (start, line) in offsets(&starts, &target_strides, 1).into_iter().zip(lines) {
        for (i, choice) in line.into_iter().enumerate() {
            chosen[(start + i as i64 * target_strides[dim]) as usize] = choice;
        }
    }
    write(values, &chosen.iter().map(|(value, _)| *value).collect::<Vec<_>>())?;
    write(indices, &chosen.iter().map(|(_, i)| Scalar::Long(*i as i64)).collect::<Vec<_>>())
}

/// The places of the elements in order. Equal ones keep their order.
fn sorted_places(line: &[Scalar], descending: bool) -> Vec<usize> {
    let mut places: Vec<usize> = (0..line.len()).collect();
    places.sort_by(|a, b| {
        let order = match (line[*a], line[*b]) {
            (Scalar::Long(a), Scalar::Long(b)) => a.cmp(&b),
            (Scalar::UInt64(a), Scalar::UInt64(b)) => a.cmp(&b),
            (a, b) => {
                let (a, b) = (f64::from_scalar(a), f64::from_scalar(b));
                // Signed zeros compare equal. All NaNs form one final group.
                a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
            }
        };
        if descending { order.reverse() } else { order }
    });
    places
}

/// Runs `f` on the lines of two tensors along a dimension, one after the other in one list.
fn along_pairs(
    a: &Tensor,
    b: &Tensor,
    dim: i64,
    out: &Tensor,
    f: impl Fn(&[f64], &[f64]) -> Vec<f64>,
) -> Result<()> {
    let both = ops::cat::call(&[a.to(ScalarType::Double), b.to(ScalarType::Double)], dim)?;
    let result = both.clone();
    along(&both, dim, &result, |line| {
        let (a, b) = line.split_at(line.len() / 2);
        [f(a, b), b.to_vec()].concat()
    })?;
    write(out, &read(&tensor_shape::narrow(&result, dim, 0, a.try_size(dim)?)?)?)
}

fn triangle(self_: &Tensor, out: &Tensor, is_kept: impl Fn(i64) -> bool) -> Result<()> {
    let (values, sizes) = (read(self_)?, self_.sizes());
    let columns = sizes[sizes.len() - 1].max(1);
    let rows = sizes[sizes.len() - 2].max(1);
    let keep = |(i, value): (usize, Scalar)| {
        let (row, column) = (i as i64 / columns % rows, i as i64 % columns);
        if is_kept(column - row) { value } else { Scalar::Long(0) }
    };
    write(out, &values.into_iter().enumerate().map(keep).collect::<Vec<_>>())
}

/// The variance of the elements, or its square root.
fn variance(iter: &mut TensorIterator, correction: f64, is_std: bool) -> Result<()> {
    reduce_list(iter, |x| {
        let x: Vec<f64> = x.iter().map(|x| f64::from_scalar(*x)).collect();
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let sum: f64 = x.iter().map(|x| (x - mean).powi(2)).sum();
        let result = sum / (x.len() as f64 - correction).max(0.0);
        Scalar::Double(if is_std { result.sqrt() } else { result })
    })
}

fn vector_norm(iter: &mut TensorIterator, order: f64) -> Result<()> {
    reduce_list(iter, |x| {
        let x = x.iter().map(|x| f64::from_scalar(*x).abs());
        Scalar::Double(match order {
            0.0 => x.filter(|x| *x != 0.0).count() as f64,
            f64::INFINITY => x.fold(0.0, f64::max),
            f64::NEG_INFINITY => x.fold(f64::INFINITY, f64::min),
            order => x.map(|x| x.powf(order)).sum::<f64>().powf(1.0 / order),
        })
    })
}

fn nll_backward(
    inputs: &NllLossInputs,
    grad_output: &Tensor,
    total_weight: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    let NllLossInputs { input, target, weight, reduction, ignore_index } = inputs;
    let (grads, sizes) = (read(grad_output)?, input.sizes());
    let (batches, classes) = if sizes.len() == 1 { (1, sizes[0]) } else { (sizes[0], sizes[1]) };
    let places: i64 = sizes.iter().skip(2).product();
    let targets: Vec<i64> = read(target)?.into_iter().map(i64::from_scalar).collect();
    let weights = weight.as_ref().map(read).transpose()?;
    let total = f64::from_scalar(read(total_weight)?[0]);
    let mut result = vec![Scalar::Long(0); input.numel() as usize];
    // An input without batches uses only the first target.
    for (i, class) in targets.into_iter().take((batches * places) as usize).enumerate() {
        if class == *ignore_index {
            continue;
        }
        torch_check_index!((0..classes).contains(&class), "Target {class} is out of bounds.");
        let weight =
            weights.as_ref().map_or(1.0, |weights| f64::from_scalar(weights[class as usize]));
        let grad = f64::from_scalar(grads[if *reduction == Reduction::None { i } else { 0 }]);
        let scale = if *reduction == Reduction::Mean { total } else { 1.0 };
        let (batch, place) = (i as i64 / places, i as i64 % places);
        result[((batch * classes + class) * places + place) as usize] =
            Scalar::Double(-weight * grad / scale);
    }
    write(grad_input, &result)
}

fn log_softmax(line: &[f64]) -> Vec<f64> {
    let max = line.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = line.iter().map(|x| (x - max).exp()).sum();
    line.iter().map(|x| x - max - sum.ln()).collect()
}

fn running(f: fn(f64, f64) -> f64) -> impl Fn(&[f64]) -> Vec<f64> {
    move |line| {
        let step = |sum: &mut Option<f64>, x: &f64| {
            *sum = Some(sum.map_or(*x, |sum| f(sum, *x)));
            *sum
        };
        line.iter().scan(None, step).collect()
    }
}

/// The first value for which `f` prefers it to all others, or NaN.
fn select_all(input: &Tensor, out: &Tensor, f: fn(f64, f64) -> bool) -> Result<()> {
    let best = |a: Scalar, b: Scalar| {
        let (x, y) = (f64::from_scalar(a), f64::from_scalar(b));
        if x.is_nan() || f(x, y) { a } else { b }
    };
    write(out, &[read(input)?.into_iter().reduce(best).unwrap()])
}

/// The losses of `target` places whose classes are in the second dimension of `input`.
fn nll(inputs: &NllLossInputs, out: &Tensor, total_weight: &Tensor) -> Result<()> {
    let NllLossInputs { input, target, weight, reduction, ignore_index } = inputs;
    let (values, sizes) = (read(input)?, input.sizes());
    let (batches, classes) = if sizes.len() == 1 { (1, sizes[0]) } else { (sizes[0], sizes[1]) };
    let places: i64 = sizes.iter().skip(2).product();
    let targets: Vec<i64> = read(target)?.into_iter().map(i64::from_scalar).collect();
    let weights = weight.as_ref().map(read).transpose()?;
    let (mut losses, mut total) = (Vec::new(), 0.0);
    for batch in 0..batches {
        for place in 0..places {
            let class = targets[(batch * places + place) as usize];
            if class == *ignore_index {
                losses.push(0.0);
                continue;
            }
            torch_check_index!((0..classes).contains(&class), "Target {class} is out of bounds.");
            let weight =
                weights.as_ref().map_or(1.0, |weights| f64::from_scalar(weights[class as usize]));
            let value = values[((batch * classes + class) * places + place) as usize];
            losses.push(-weight * f64::from_scalar(value));
            total += weight;
        }
    }
    let sum: f64 = losses.iter().sum();
    let losses: Vec<Scalar> = match reduction {
        Reduction::None if out.dim() > 0 => losses.into_iter().map(Scalar::Double).collect(),
        Reduction::Mean => vec![Scalar::Double(sum / total)],
        _ => vec![Scalar::Double(sum)],
    };
    write(out, &losses)?;
    let is_reduced = *reduction != Reduction::None;
    write(total_weight, &[Scalar::Double(if is_reduced { total } else { 0.0 })])
}

/// Fills in row-major order with numbers that are drawn one after the other.
fn draw(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
    mut next: impl FnMut(&mut CPUGeneratorImpl) -> Scalar,
) -> Result<()> {
    let dtype = iter.dtype(0);
    let locked = iter.lock()?;
    with_cpu_generator(generator, |generator| {
        each(&locked, |places| store(places[0], dtype, next(generator)));
    })
}

fn random(
    iter: &mut TensorIterator,
    range: RandomRange,
    generator: Option<&Generator>,
) -> Result<()> {
    at_dispatch_stored_types!(iter.dtype(0), "random_", T => match range {
        RandomRange::FromTo { range, base } => {
            let distribution = UniformIntFromToDistribution::new(range, base);
            draw(iter, generator, |g| distribution.sample::<T>(g).into())
        }
        RandomRange::Full => draw(iter, generator, |g| uniform_int_full_range::<T>(g).into()),
        RandomRange::OfType => draw(iter, generator, |g| uniform_int::<T>(g).into()),
    })
}

fn normal(self_: &Tensor, mean: f64, std: f64, generator: Option<&Generator>) -> Result<()> {
    if self_.dtype().is_reduced_floating_type() {
        return torch2rust_aten::at_dispatch!(self_.dtype(), "normal_", [Half: torch2rust_c10::f16, BFloat16: torch2rust_c10::bf16], T => {
            let mut values: Vec<T> = vec![T::from_scalar(Scalar::Long(0)); self_.numel() as usize];
            with_cpu_generator(generator, |generator| {
                if values.len() >= 16 && self_.is_contiguous(MemoryFormat::Contiguous) {
                    let [mean, std] = [mean, std].map(|x| T::from_scalar(Scalar::Double(x)));
                    torch2rust_aten::distributions_helper::normal_fill_reduced(&mut values, mean, std, generator);
                } else {
                    let normal = NormalDistribution::<f64>::new(mean, std);
                    values.fill_with(|| T::from_scalar(Scalar::Double(normal.sample(generator))));
                }
            })?;
            write(self_, &values.into_iter().map(Into::into).collect::<Vec<_>>())
        });
    }
    at_dispatch_floating_types!(self_.dtype(), "normal_", T => {
        let mut values: Vec<T> = vec![T::from_scalar(Scalar::Long(0)); self_.numel() as usize];
        with_cpu_generator(generator, |generator| {
            if values.len() >= 16 && self_.is_contiguous(MemoryFormat::Contiguous) {
                let [mean, std] = [mean, std].map(|x| T::from_scalar(Scalar::Double(x)));
                normal_fill(&mut values, mean, std, generator);
            } else {
                let normal = NormalDistribution::<f64>::new(mean, std);
                values.fill_with(|| T::from_scalar(Scalar::Double(normal.sample(generator))));
            }
        })?;
        write(self_, &values.into_iter().map(Into::into).collect::<Vec<_>>())
    })
}

fn uniform(
    iter: &mut TensorIterator,
    from: f64,
    to: f64,
    generator: Option<&Generator>,
) -> Result<()> {
    if iter.dtype(0).is_reduced_floating_type() {
        return torch2rust_aten::at_dispatch!(iter.dtype(0), "uniform_", [Half: torch2rust_c10::f16, BFloat16: torch2rust_c10::bf16], T => {
            let sample = torch2rust_aten::distributions_helper::uniform_reduced::<T>(from, to)?;
            draw(iter, generator, |g| sample(g).into())
        });
    }
    at_dispatch_floating_types!(iter.dtype(0), "uniform_", T => {
        let [from, to] = [from, to].map(|x| T::from_scalar(Scalar::Double(x)));
        let distribution = UniformRealDistribution::new(from, to)?;
        draw(iter, generator, |g| distribution.sample_below(g).into())
    })
}

fn bernoulli_tensor(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    fn draw_with<T: Real + PartialOrd>(
        iter: &TensorIterator,
        generator: Option<&Generator>,
    ) -> Result<()> {
        let (out, input) = (iter.dtype(0), iter.dtype(1));
        let locked = iter.lock()?;
        with_cpu_generator(generator, |generator| {
            each(&locked, |places| {
                let p = BernoulliDistribution::new(T::from_scalar(load(places[1], input)));
                store(places[0], out, Scalar::Bool(p.sample(generator)));
            });
        })
    }
    torch2rust_aten::at_dispatch_opmath!(iter.dtype(1), "bernoulli_tensor", T => draw_with::<T>(iter, generator))
}

/// Moves the address of the source by the indices, which are the last operands of the iterator.
fn indexed(
    iter: &TensorIterator,
    first_index: usize,
    sizes: &[i64],
    strides: &[i64],
    mut body: impl FnMut(&[*mut u8], i64),
) -> Result<()> {
    let locked = iter.lock()?;
    let mut error = Ok(());
    each(&locked, |places| {
        let mut offset = 0;
        for (dim, place) in places[first_index..].iter().enumerate() {
            let index = i64::from_scalar(load(*place, ScalarType::Long));
            if !(-sizes[dim]..sizes[dim]).contains(&index) {
                error = Err(torch2rust_c10::torch_error!(
                    Index,
                    "index {index} is out of bounds for dimension {dim} with size {}",
                    sizes[dim]
                ));
                return;
            }
            offset += if index < 0 { index + sizes[dim] } else { index } * strides[dim];
        }
        body(places, offset);
    });
    error
}

fn power(base: Scalar, exponent: Scalar) -> Scalar {
    arithmetic(base, exponent, f64::powf, |a, b| if b < 0 { 0 } else { a.wrapping_pow(b as u32) })
}

/// The elements as real numbers.
fn numbers(tensor: &Tensor) -> Result<Vec<f64>> {
    Ok(read(tensor)?.into_iter().map(f64::from_scalar).collect())
}

fn write_numbers(tensor: &Tensor, values: &[f64]) -> Result<()> {
    write(tensor, &values.iter().copied().map(Scalar::Double).collect::<Vec<_>>())
}

/// The forms of the operators that consist of others, which no other backend uses.
fn norm_kernel(inputs: &NormInputs, out: &Tensor, mean: &Tensor, rstd: &Tensor) -> Result<()> {
    let NormInputs { input, weight, bias, groups, eps } = *inputs;
    let Groups { n, c, hxw, group } = groups;
    let widen = |t: &Tensor| {
        if t.dtype().is_reduced_floating_type() {
            ops::to_dtype::call(t, ScalarType::Float, false, false, None)
        } else {
            Ok(t.clone())
        }
    };
    let input = &widen(input)?;
    let (w, b) = (weight.map(widen).transpose()?, bias.map(widen).transpose()?);
    let (weight, bias) = (w.as_ref(), b.as_ref());
    let results = if hxw == 1 && group == 1 {
        let rows = ops::view::call(input, &[n, c])?;
        let flat = |x: Option<&Tensor>| x.map(|x| ops::view::call(x, &[c])).transpose();
        let (weight, bias) = (flat(weight)?, flat(bias)?);
        layer_norm::math_native_layer_norm(&rows, &[c], weight.as_ref(), bias.as_ref(), eps)?
    } else {
        group_norm::math_group_norm(input, weight, bias, n, c, hxw, group, eps)?
    };
    for (to, from) in [out, mean, rstd].into_iter().zip([results.0, results.1, results.2]) {
        ops::copy_::call(to, &ops::view::call(&from, &to.sizes())?, false)?;
    }
    Ok(())
}

fn norm_backward(inputs: &NormBackwardInputs, grads: &NormGrads) -> Result<()> {
    let NormBackwardInputs { grad_out, input, mean, rstd, weight, groups } = inputs;
    let (dy, x) = (numbers(grad_out)?, numbers(input)?);
    let (mean, rstd) = (numbers(mean)?, numbers(rstd)?);
    let (channels, hxw) = (groups.c as usize, groups.hxw as usize);
    let weight = weight.map_or(Ok(vec![1.0; channels]), numbers)?;
    let len = groups.row_len() as usize;
    let mut dx = vec![0.0; x.len()];
    let (mut dweight, mut dbias) = (vec![0.0; channels], vec![0.0; channels]);
    for row in 0..groups.rows() as usize {
        let channel = |i: usize| (row * len + i) / hxw % channels;
        let normal = |i: usize| (x[row * len + i] - mean[row]) * rstd[row];
        let slope = |i: usize| dy[row * len + i] * weight[channel(i)];
        let along: f64 = (0..len).map(|i| slope(i) * normal(i)).sum::<f64>() / len as f64;
        let average = (0..len).map(slope).sum::<f64>() / len as f64;
        for i in 0..len {
            dx[row * len + i] = rstd[row] * (slope(i) - average - along * normal(i));
            dweight[channel(i)] += dy[row * len + i] * normal(i);
            dbias[channel(i)] += dy[row * len + i];
        }
    }
    for (grad, values) in [(&grads.input, dx), (&grads.weight, dweight), (&grads.bias, dbias)] {
        if let Some(grad) = grad {
            write_numbers(grad, &values)?;
        }
    }
    Ok(())
}

/// The scores of each place of the query for all places of the key.
fn attention_scores(inputs: &AttentionInputs) -> Result<Vec<f64>> {
    let AttentionInputs { query, key, mask, is_causal, scale, .. } = *inputs;
    let (sizes, key_sizes) = (query.sizes(), key.sizes());
    let [batch, heads, len, width] = [0, 1, 2, 3].map(|dim| sizes[dim] as usize);
    let [key_heads, key_len] = [1, 2].map(|dim| key_sizes[dim] as usize);
    let (q, k) = (numbers(query)?, numbers(key)?);
    let mask = mask.map(numbers).transpose()?;
    let score = |place: usize| {
        let (row, j) = (place / key_len, place % key_len);
        let (head, i) = (row / len, row % len);
        let key_row = (head / heads * key_heads + head % heads / (heads / key_heads)) * key_len + j;
        let product = |e: usize| q[row * width + e] * k[key_row * width + e];
        let hidden = if is_causal && j > i { f64::NEG_INFINITY } else { 0.0 };
        let mask = mask.as_ref().map_or(0.0, |mask| mask[place]);
        (0..width).map(product).sum::<f64>() * scale + mask + hidden
    };
    Ok((0..batch * heads * len * key_len).map(score).collect())
}

fn attention_kernel(inputs: &AttentionInputs, out: &Tensor, logsumexp: &Tensor) -> Result<()> {
    let sizes = [inputs.query.sizes(), inputs.key.sizes()].concat();
    let [heads, len, width, key_heads, key_len] = [1, 2, 3, 5, 6].map(|dim| sizes[dim] as usize);
    let v = numbers(inputs.value)?;
    let (mut scores, mut sums) = (attention_scores(inputs)?, Vec::new());
    for row in scores.chunks_mut(key_len) {
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum = row.iter().map(|x| (x - max).exp()).sum::<f64>().ln() + max;
        let sum = if max == f64::NEG_INFINITY { 0.0 } else { sum };
        row.iter_mut().for_each(|x| *x = (*x - sum).exp());
        sums.push(sum);
    }
    let result = (0..out.numel() as usize).map(|place| {
        let (row, e) = (place / width, place % width);
        let head = row / len;
        let key_head = head / heads * key_heads + head % heads / (heads / key_heads);
        let term = |j: usize| scores[row * key_len + j] * v[(key_head * key_len + j) * width + e];
        (0..key_len).map(term).sum()
    });
    write_numbers(out, &result.collect::<Vec<f64>>())?;
    write_numbers(logsumexp, &sums)
}

fn attention_backward_kernel(
    inputs: &AttentionBackwardInputs,
    grads: &AttentionGrads,
) -> Result<()> {
    let AttentionBackwardInputs { inputs, grad_out, out, logsumexp } = inputs;
    let (out, sums) = (numbers(out)?, numbers(logsumexp)?);
    let scores = attention_scores(inputs)?;
    let sizes = [inputs.query.sizes(), inputs.key.sizes()].concat();
    let [heads, len, width, key_heads, key_len] = [1, 2, 3, 5, 6].map(|dim| sizes[dim] as usize);
    let (q, k, v) = (numbers(inputs.query)?, numbers(inputs.key)?, numbers(inputs.value)?);
    let dy = numbers(grad_out)?;
    let (mut dq, mut dk, mut dv) = (vec![0.0; q.len()], vec![0.0; k.len()], vec![0.0; v.len()]);
    for row in 0..q.len() / width {
        let head = row / len;
        let key_head = head / heads * key_heads + head % heads / (heads / key_heads);
        let places = |j: usize| {
            (0..width).map(move |e| (row * width + e, (key_head * key_len + j) * width + e))
        };
        let slopes: Vec<f64> =
            (0..key_len).map(|j| places(j).map(|(y, x)| dy[y] * v[x]).sum()).collect();
        let row_scores = &scores[row * key_len..][..key_len];
        let reduced = inputs.query.dtype().is_reduced_floating_type();
        let row_scores: Vec<f64> = row_scores
            .iter()
            .map(|x| {
                if reduced {
                    (*x as f32 - sums[row] as f32).exp() as f64
                } else {
                    (x - sums[row]).exp()
                }
            })
            .collect();
        let mean: f64 = (0..width).map(|e| dy[row * width + e] * out[row * width + e]).sum();
        for j in 0..key_len {
            let stored = |x| f64::from_scalar(in_type(Scalar::Double(x), inputs.query.dtype()));
            let product = if reduced {
                (row_scores[j] as f32 * (slopes[j] as f32 - mean as f32)) as f64
            } else {
                row_scores[j] * (slopes[j] - mean)
            };
            let slope = stored(product) * inputs.scale;
            for (y, x) in places(j) {
                dq[y] += slope * k[x];
                dk[x] += slope * q[y];
                dv[x] += stored(row_scores[j]) * dy[y];
            }
        }
    }
    write_numbers(&grads.query, &dq)?;
    write_numbers(&grads.key, &dk)?;
    write_numbers(&grads.value, &dv)
}

fn embedding_backward(inputs: &EmbeddingGrads, out: &Tensor) -> Result<()> {
    let EmbeddingGrads { grad, indices, padding_idx, scale_grad_by_freq } = *inputs;
    let (grad, width) = (numbers(grad)?, out.try_size(1)? as usize);
    let places: Vec<i64> = read(indices)?.into_iter().map(i64::from_scalar).collect();
    let mut sums = numbers(out)?;
    for (row, place) in places.iter().enumerate() {
        if *place == padding_idx || !(0..out.try_size(0)?).contains(place) {
            continue;
        }
        let count = places.iter().filter(|other| *other == place).count() as f64;
        let scale = if scale_grad_by_freq { 1.0 / count } else { 1.0 };
        for e in 0..width {
            sums[*place as usize * width + e] += grad[row * width + e] * scale;
        }
    }
    write_numbers(out, &sums)
}

fn cpu_kernels() -> CpuKernels {
    use tensor_advanced_indexing as indexing;
    kernel_table!(CpuKernels)
}
