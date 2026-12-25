// SPDX-License-Identifier: BSD-3-Clause

//! Plain kernels for the CPU, only for the tests of this crate: one loop, one element at a time, and
//! every number as a [`Scalar`]. They let the tests compare the values of composite operators with
//! PyTorch before `torch2rust-cpu` exists, and use the interface for backends in every way it has.

mod images;

use std::sync::Once;
use torch2rust_aten::distributions_helper::{
    BernoulliDistribution, NormalDistribution, Real, UniformIntFromToDistribution,
    UniformRealDistribution, normal_fill, randperm, uniform_int, uniform_int_full_range,
};
use torch2rust_aten::kernels::CpuKernels;
use torch2rust_aten::native::activation::GeluType;
use torch2rust_aten::native::binary_ops::RoundingMode;
use torch2rust_aten::native::distributions::RandomRange;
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
    Access, Device, DeviceType, MemoryFormat, Result, Scalar, ScalarType, torch_check,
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
        copy_elements(&locked, to, from);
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
    at_dispatch_stored_types!(dtype, "load", T => {
        // SAFETY: every caller passes the address of an element of this type in a storage that is
        // locked by the running kernel. Elements are aligned and initialized.
        Ok(unsafe { place.cast::<T>().read() }.into())
    })
    .unwrap()
}

fn store(place: *mut u8, dtype: ScalarType, value: Scalar) {
    at_dispatch_stored_types!(dtype, "store", T => {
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

fn add(a: Scalar, b: Scalar) -> Scalar {
    arithmetic(a, b, |a, b| a + b, i64::wrapping_add)
}

fn mul(a: Scalar, b: Scalar) -> Scalar {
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
    at_dispatch_stored_types!(dtype, "in_type", T => Ok(T::from_scalar(value).into())).unwrap()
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
        let order = f64::from_scalar(line[*a]).total_cmp(&f64::from_scalar(line[*b]));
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
    at_dispatch_floating_types!(iter.dtype(1), "bernoulli_tensor", T => draw_with::<T>(iter, generator))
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
        let row_scores: Vec<f64> = row_scores.iter().map(|x| (x - sums[row]).exp()).collect();
        let mean: f64 = (0..width).map(|e| dy[row * width + e] * out[row * width + e]).sum();
        for j in 0..key_len {
            let slope = row_scores[j] * (slopes[j] - mean) * inputs.scale;
            for (y, x) in places(j) {
                dq[y] += slope * k[x];
                dk[x] += slope * q[y];
                dv[x] += row_scores[j] * dy[y];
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
    CpuKernels {
        _log_softmax_backward_data_out: |grad, output, dim, _, out| {
            soft_max::softmax_backward_out(grad, output, dim, out, |grad, output, dim, out| {
                along_pairs(grad, output, dim, out, |grad, output| {
                    let sum: f64 = grad.iter().sum();
                    grad.iter().zip(output).map(|(grad, y)| grad - y.exp() * sum).collect()
                })
            })
        },
        _scaled_dot_product_flash_attention_for_cpu: |query, key, value, p, causal, mask, scale| {
            let kernel = attention_kernel;
            attention::flash_attention_for_cpu(query, key, value, p, causal, mask, scale, kernel)
        },
        _scaled_dot_product_flash_attention_for_cpu_backward:
            |grad, query, key, value, out, sums, p, causal, mask, scale| {
                let kernel = attention_backward_kernel;
                attention::flash_attention_for_cpu_backward(
                    grad, query, key, value, out, sums, p, causal, mask, scale, kernel,
                )
            },
        _softmax_backward_data_out: |grad, output, dim, _, out| {
            soft_max::softmax_backward_out(grad, output, dim, out, |grad, output, dim, out| {
                along_pairs(grad, output, dim, out, |grad, output| {
                    let sum: f64 = grad.iter().zip(output).map(|(grad, y)| grad * y).sum();
                    grad.iter().zip(output).map(|(grad, y)| (grad - sum) * y).collect()
                })
            })
        },
        addcdiv_out: |iter, _, _, _, value, _| {
            let value = f64::from_scalar(value);
            elementwise(iter, reals(|[x, a, b]| x + value * a / b))
        },
        addcmul_out: |iter, _, _, _, value, _| {
            let dtype = iter.dtype(0);
            let value = at_dispatch_stored_types!(dtype, "addcmul", T => value.to::<T>().map(Scalar::from))?;
            elementwise(iter, |x| add(x[0], mul(value, mul(x[1], x[2]))))
        },
        all_dims_out: |self_, dim, keepdim, out| {
            reduce_ops::all_any_out(self_, dim, keepdim, out, true, |iter| {
                reduce(iter, true.into(), |a, b| (truth(a) && truth(b)).into())
            })
        },
        amax_out: |self_, dim, keepdim, out| {
            reduce_ops::amax_amin_out(self_, dim, keepdim, out, |iter| {
                reduce_list(iter, |x| best(x, |a, b| a > b).1)
            })
        },
        amin_out: |self_, dim, keepdim, out| {
            reduce_ops::amax_amin_out(self_, dim, keepdim, out, |iter| {
                reduce_list(iter, |x| best(x, |a, b| a < b).1)
            })
        },
        any_dims_out: |self_, dim, keepdim, out| {
            reduce_ops::all_any_out(self_, dim, keepdim, out, false, |iter| {
                reduce(iter, false.into(), |a, b| (truth(a) || truth(b)).into())
            })
        },
        argmax_out: |self_, dim, keepdim, out| {
            reduce_ops::argmax_argmin_out(self_, dim, keepdim, out, |iter| {
                reduce_list(iter, |x| Scalar::Long(best(x, |a, b| a > b).0 as i64))
            })
        },
        argmin_out: |self_, dim, keepdim, out| {
            reduce_ops::argmax_argmin_out(self_, dim, keepdim, out, |iter| {
                reduce_list(iter, |x| Scalar::Long(best(x, |a, b| a < b).0 as i64))
            })
        },
        ceil_out: |iter, self_, out| {
            unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                elementwise(iter, real(f64::ceil))
            })
        },
        floor_out: |iter, self_, out| {
            unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                elementwise(iter, real(f64::floor))
            })
        },
        ge_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a >= b)),
        gelu_backward_grad_input: |iter, _, _, approximate, _| match GeluType::parse(approximate)? {
            GeluType::None => {
                elementwise(iter, reals(|[grad, x]| grad * (normal_cdf(x) + x * normal_pdf(x))))
            }
            GeluType::Tanh => elementwise(
                iter,
                reals(|[grad, x]| {
                    let (inner, derivative) = gelu_inner(x);
                    let tanh = inner.tanh();
                    grad * 0.5 * (1.0 + tanh + x * (1.0 - tanh * tanh) * derivative)
                }),
            ),
        },
        gelu_out: |iter, _, approximate, _| match GeluType::parse(approximate)? {
            GeluType::None => elementwise(iter, real(|x| x * normal_cdf(x))),
            GeluType::Tanh => elementwise(iter, real(|x| 0.5 * x * (1.0 + gelu_inner(x).0.tanh()))),
        },
        gt_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a > b)),
        le_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a <= b)),
        leaky_relu_backward_grad_input: |iter, _, _, slope, _, _| {
            let slope = f64::from_scalar(slope);
            elementwise(iter, reals(|[x, grad]| if x > 0.0 { grad } else { grad * slope }))
        },
        leaky_relu_out: |iter, _, slope, _| {
            let slope = f64::from_scalar(slope);
            elementwise(iter, real(|x| if x > 0.0 { x } else { x * slope }))
        },
        lerp_scalar_out: |iter, _, _, weight, _| {
            let weight = f64::from_scalar(weight);
            elementwise(iter, reals(|[a, b]| a + weight * (b - a)))
        },
        lerp_tensor_out: |iter, _, _, _, _| elementwise(iter, reals(|[a, b, w]| a + w * (b - a))),
        linalg_vector_norm_out: |self_, order, dim, keepdim, _, out| {
            linear_algebra::linalg_vector_norm_out(self_, order, dim, keepdim, out, vector_norm)
        },
        log1p_out: |iter, _, _| elementwise(iter, real(f64::ln_1p)),
        log_out: |iter, _, _| elementwise(iter, real(f64::ln)),
        log_sigmoid_backward: activation::log_sigmoid_backward,
        log_sigmoid_backward_grad_input: |grad_output, self_, buffer, grad_input| {
            activation::log_sigmoid_backward_out(grad_output, self_, buffer, grad_input, |iter| {
                elementwise(
                    iter,
                    reals(|[x, buffer, grad]| {
                        let rest = buffer / (1.0 + buffer);
                        grad * if x < 0.0 { 1.0 - rest } else { rest }
                    }),
                )
            })
        },
        lt_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a < b)),
        lt_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a < b)),
        max_dim_max: |self_, dim, keepdim, values, indices| {
            let kernel = |x: &Tensor, dim: i64, _: bool, values: &Tensor, indices: &Tensor| {
                select_along(x, dim, values, indices, |line| vec![best(line, |a, b| a > b).0])
            };
            tensor_compare::minmax_out(self_, dim, keepdim, values, indices, kernel)
        },
        maximum_out: |iter, _, _, _| elementwise(iter, |x| clamp(x[0], Some(x[1]), None)),
        min_dim_min: |self_, dim, keepdim, values, indices| {
            let kernel = |x: &Tensor, dim: i64, _: bool, values: &Tensor, indices: &Tensor| {
                select_along(x, dim, values, indices, |line| vec![best(line, |a, b| a < b).0])
            };
            tensor_compare::minmax_out(self_, dim, keepdim, values, indices, kernel)
        },
        minimum_out: |iter, _, _, _| elementwise(iter, |x| clamp(x[0], None, Some(x[1]))),
        native_group_norm: |input, weight, bias, n, c, hxw, group, eps| {
            let kernel = norm_kernel;
            group_norm::native_group_norm(input, weight, bias, n, c, hxw, group, eps, kernel)
        },
        native_group_norm_backward: |grad, input, mean, rstd, weight, n, c, hxw, group, mask| {
            group_norm::native_group_norm_backward(
                grad,
                input,
                mean,
                rstd,
                weight,
                n,
                c,
                hxw,
                group,
                mask,
                norm_backward,
            )
        },
        native_layer_norm: |input, shape, weight, bias, eps| {
            layer_norm::native_layer_norm(input, shape, weight, bias, eps, norm_kernel)
        },
        native_layer_norm_backward: |grad, input, shape, mean, rstd, weight, bias, mask| {
            layer_norm::native_layer_norm_backward(
                grad,
                input,
                shape,
                mean,
                rstd,
                weight,
                bias,
                mask,
                norm_backward,
            )
        },
        nll_loss2d_backward: loss_nll2d::nll_loss2d_backward,
        nll_loss2d_backward_grad_input: |grad_output,
                                         self_,
                                         target,
                                         weight,
                                         reduction,
                                         ignore_index,
                                         total_weight,
                                         grad_input| {
            loss_nll2d::nll_loss2d_backward_out(
                grad_output,
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                total_weight,
                grad_input,
                nll_backward,
            )
        },
        nll_loss_backward_grad_input: |grad_output,
                                       self_,
                                       target,
                                       weight,
                                       reduction,
                                       ignore_index,
                                       total_weight,
                                       grad_input| {
            loss_nll::nll_loss_backward_out(
                grad_output,
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                total_weight,
                grad_input,
                nll_backward,
            )
        },
        norm_dtype_out: |self_, p, dim, keepdim, dtype, out| {
            reduce_ops::norm_out(self_, p, dim, keepdim, Some(dtype), out)
        },
        norm_out: |self_, p, dim, keepdim, out| {
            reduce_ops::norm_out(self_, p, dim, keepdim, None, out)
        },
        prod_int_out: |self_, dim, keepdim, _, out| {
            reduce_ops::prod_out(self_, dim, keepdim, out, |iter| {
                reduce(iter, Scalar::Long(1), mul)
            })
        },
        reciprocal_out: |iter, _, _| elementwise(iter, real(f64::recip)),
        round_decimals_out: |iter, _, decimals, _| {
            let scale = 10f64.powi(decimals as i32);
            elementwise(iter, real(|x| (x * scale).round_ties_even() / scale))
        },
        round_out: |iter, self_, out| {
            unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                elementwise(iter, real(f64::round_ties_even))
            })
        },
        rsqrt_out: |iter, _, _| elementwise(iter, real(|x| 1.0 / x.sqrt())),
        sgn_out: |iter, _, _| elementwise(iter, real(sign)),
        sigmoid_backward_grad_input: |iter, _, _, _| {
            elementwise(iter, reals(|[grad, y]| grad * (1.0 - y) * y))
        },
        sign_out: |iter, _, _| elementwise(iter, real(sign)),
        silu_backward_grad_input: |iter, _, _, _| {
            elementwise(iter, reals(|[grad, x]| grad * sigmoid(x) * (1.0 + x * (1.0 - sigmoid(x)))))
        },
        silu_out: |iter, _, _| elementwise(iter, real(|x| x * sigmoid(x))),
        sin_out: |iter, _, _| elementwise(iter, real(f64::sin)),
        sort_values_stable: |self_, stable, dim, descending, values, indices| {
            let kernel = |x: &Tensor,
                          dim: i64,
                          descending: bool,
                          _: bool,
                          values: &Tensor,
                          indices: &Tensor| {
                select_along(x, dim, values, indices, |line| sorted_places(line, descending))
            };
            sorting::sort_stable_out(self_, stable, dim, descending, values, indices, kernel)
        },
        sqrt_out: |iter, _, _| elementwise(iter, real(f64::sqrt)),
        tanh_backward_grad_input: |iter, _, _, _| {
            elementwise(iter, reals(|[grad, y]| grad * (1.0 - y * y)))
        },
        tanh_out: |iter, _, _| elementwise(iter, real(f64::tanh)),
        threshold_backward_grad_input: |iter, _, _, threshold, _| {
            let threshold = f64::from_scalar(threshold);
            elementwise(iter, reals(|[x, grad]| if x <= threshold { 0.0 } else { grad }))
        },
        topk_values: |self_, k, dim, largest, sorted, values, indices| {
            let kernel = |x: &Tensor,
                          k: i64,
                          dim: i64,
                          largest: bool,
                          _: bool,
                          values: &Tensor,
                          indices: &Tensor| {
                select_along(x, dim, values, indices, |line| {
                    let mut places = sorted_places(line, largest);
                    places.truncate(k as usize);
                    places
                })
            };
            sorting::topk_out(self_, k, dim, largest, sorted, values, indices, kernel)
        },
        tril_out: |self_, k, out| triangle(self_, out, |diagonal| diagonal <= k),
        triu_out: |self_, k, out| triangle(self_, out, |diagonal| diagonal >= k),
        _index_put_impl_: |self_, indices, values, accumulate, _unsafe| {
            indexing::_index_put_impl_(
                self_,
                indices,
                values,
                accumulate,
                |iter, sizes, strides, accumulate| {
                    let dtype = iter.dtype(0);
                    indexed(iter, 2, sizes, strides, |places, offset| {
                        let place = places[0].wrapping_byte_offset(offset as isize);
                        let value = load(places[1], dtype);
                        store(
                            place,
                            dtype,
                            if accumulate { add(load(place, dtype), value) } else { value },
                        );
                    })
                },
            )
        },
        _local_scalar_dense: scalar::local_scalar_dense_cpu,
        _log_softmax_out: |self_, dim, half_to_float, out| {
            soft_max::softmax_out(self_, dim, half_to_float, out, |x, dim, out| {
                along(x, dim, out, log_softmax)
            })
        },
        _reshape_alias: tensor_shape::_reshape_alias,
        _softmax_out: |self_, dim, half_to_float, out| {
            soft_max::softmax_out(self_, dim, half_to_float, out, |x, dim, out| {
                along(x, dim, out, |line| log_softmax(line).into_iter().map(f64::exp).collect())
            })
        },
        abs_out: |self_, out| {
            unary_ops::abs_out(self_, out, |iter| {
                torch_check_not_implemented!(
                    iter.dtype(0) != ScalarType::Bool,
                    "abs is not for bool"
                );
                elementwise(iter, |x| {
                    arithmetic(x[0], x[0], |x, _| x.abs(), |x, _| x.wrapping_abs())
                })
            })
        },
        add_out: |iter, _, _, alpha, _| elementwise(iter, |x| add(x[0], mul(alpha, x[1]))),
        addmm_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        addmv_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        all_all_out: |self_, out| {
            reduce_ops::all_any_out(self_, None, false, out, true, |iter| {
                reduce(iter, true.into(), |a, b| (truth(a) && truth(b)).into())
            })
        },
        all_out: |self_, dim, keepdim, out| {
            reduce_ops::all_any_out(self_, Some(&[dim]), keepdim, out, true, |iter| {
                reduce(iter, true.into(), |a, b| (truth(a) && truth(b)).into())
            })
        },
        any_all_out: |self_, out| {
            reduce_ops::all_any_out(self_, None, false, out, false, |iter| {
                reduce(iter, false.into(), |a, b| (truth(a) || truth(b)).into())
            })
        },
        any_out: |self_, dim, keepdim, out| {
            reduce_ops::all_any_out(self_, Some(&[dim]), keepdim, out, false, |iter| {
                reduce(iter, false.into(), |a, b| (truth(a) || truth(b)).into())
            })
        },
        arange_start_out: |start, end, step, out| {
            range_factories::arange_start_out(start, end, step, out, |iter| {
                let i = std::cell::Cell::new(0);
                elementwise(iter, |_| add(start, mul(Scalar::Long(i.replace(i.get() + 1)), step)))
            })
        },
        as_strided: tensor_shape::as_strided,
        baddbmm_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        bernoulli_: |self_, p, generator| {
            distributions::bernoulli_(self_, p, generator, bernoulli_tensor)
        },
        bernoulli__float: |self_, p, generator| {
            distributions::bernoulli__float(self_, p, generator, |iter, p, generator| {
                let bernoulli = BernoulliDistribution::new(p);
                draw(iter, generator, |g| Scalar::Bool(bernoulli.sample(g)))
            })
        },
        bernoulli_out: distributions::bernoulli_out,
        bmm_out: |a, b, out| matmul(None, a, b, Scalar::Long(1), out),
        cat_out: |tensors, dim, _, _, _, _, _, out| {
            let mut start = 0;
            for tensor in
                tensors.iter().filter(|t| !tensor_shape::cat_should_skip_tensor(&t.meta()))
            {
                let length = tensor.try_size(dim)?;
                write(&tensor_shape::narrow(out, dim, start, length)?, &read(tensor)?)?;
                start += length;
            }
            Ok(())
        },
        clamp_max_out: |iter, _, max, out| {
            tensor_compare::clamp_out(iter, None, Some(max), out, clamp_kernel)
        },
        clamp_max_tensor_out: |iter, _, _, _| elementwise(iter, |x| clamp(x[0], None, Some(x[1]))),
        clamp_min_out: |iter, _, min, out| {
            tensor_compare::clamp_out(iter, Some(min), None, out, clamp_kernel)
        },
        clamp_min_tensor_out: |iter, _, _, _| elementwise(iter, |x| clamp(x[0], Some(x[1]), None)),
        clamp_out: |iter, _, min, max, out| {
            tensor_compare::clamp_out(iter, min, max, out, clamp_kernel)
        },
        clamp_tensor_out: |iter, _, min, max, _| {
            // The iterator has only the limits that exist.
            let (has_min, has_max) = (min.is_some(), max.is_some());
            elementwise(iter, |x| {
                let max = has_max.then(|| x[1 + usize::from(has_min)]);
                clamp(x[0], has_min.then(|| x[1]), max)
            })
        },
        cos_out: |iter, _, _| elementwise(iter, real(f64::cos)),
        cumprod_out: |self_, dim, _, out| {
            reduce_ops::cum_op_out(self_, dim, out, |x, dim, out| {
                along(x, dim, out, running(|a, b| a * b))
            })
        },
        cumsum_out: |self_, dim, _, out| {
            reduce_ops::cum_op_out(self_, dim, out, |x, dim, out| {
                along(x, dim, out, running(|a, b| a + b))
            })
        },
        div_out: |iter, _, _, _| {
            elementwise(iter, |x| Scalar::Double(f64::from_scalar(x[0]) / f64::from_scalar(x[1])))
        },
        div_out_mode: |iter, _, _, mode, _| {
            let mode = RoundingMode::parse(mode)?;
            elementwise(iter, |x| {
                let quotient = f64::from_scalar(x[0]) / f64::from_scalar(x[1]);
                Scalar::Double(match mode {
                    RoundingMode::True => quotient,
                    RoundingMode::Trunc => quotient.trunc(),
                    RoundingMode::Floor => quotient.floor(),
                })
            })
        },
        dot: |self_, tensor| {
            linear_algebra::dot(self_, tensor, |a, b, out| {
                let products = read(a)?.into_iter().zip(read(b)?).map(|(a, b)| mul(a, b));
                write(out, &[products.fold(Scalar::Long(0), add)])
            })
        },
        embedding_dense_backward: |grad, indices, num_weights, padding_idx, by_freq| {
            let kernel = embedding_backward;
            embedding::embedding_dense_backward(
                grad,
                indices,
                num_weights,
                padding_idx,
                by_freq,
                kernel,
            )
        },
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        eq_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a == b)),
        eq_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a == b)),
        equal: |self_, other| {
            reduce_ops::equal(self_, other, |iter| {
                let dtype = iter.common_dtype();
                let locked = iter.lock()?;
                let mut is_equal = true;
                each(&locked, |places| {
                    let [a, b] =
                        [places[0], places[1]].map(|place| f64::from_scalar(load(place, dtype)));
                    is_equal &= a == b;
                });
                Ok(is_equal)
            })
        },
        exp_out: |iter, _, _| elementwise(iter, real(f64::exp)),
        eye_m_out: tensor_factories::eye_m_out,
        eye_out: tensor_factories::eye_out,
        fill_: fill::fill_,
        fill__scalar: |self_, value| {
            fill::fill__scalar(self_, value, |iter, value| elementwise(iter, |_| value))
        },
        flip: |self_, dims| {
            tensor_transformations::flip(self_, dims, |iter| elementwise(iter, |x| x[0]))
        },
        gather_out: |self_, dim, index, _, out| {
            indexing::gather_out(self_, dim, index, out, |x, dim, index, out| {
                let (values, places) = (read(x)?, places_by_index(&nonempty(x), index, dim)?);
                write(out, &places.into_iter().map(|place| values[place]).collect::<Vec<_>>())
            })
        },
        ge_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a >= b)),
        gt_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a > b)),
        index_add_out: |self_, dim, index, source, alpha, out| {
            indexing::index_add_out(self_, dim, index, out, |out, dim, index| {
                // Every slice of the source goes to the place that its index names.
                let sizes = nonempty(source);
                let mut shape = vec![1; sizes.len()];
                shape[dim as usize] = -1;
                let index = ops::view::call(&ops::reshape::call(index, &[-1])?, &shape)?;
                let index = ops::expand::call(&index, &sizes, false)?;
                let length = nonempty(out)[dim as usize];
                let mut indices = read(&index)?.into_iter().map(i64::from_scalar);
                torch_check_index!(
                    indices.all(|i| (0..length).contains(&i)),
                    "index out of range in self"
                );
                let values = read(source)?;
                scatter(out, dim, &index, |i| mul(alpha, values[i]), add)
            })
        },
        index_select: indexing::index_select,
        index_select_out: |self_, dim, index, out| {
            indexing::index_select_out(self_, dim, index, out, |x, dim, index, out| {
                let (values, sizes) = (read(x)?, nonempty(x));
                let mut target = sizes.clone();
                target[dim as usize] = 1;
                let strides = row_major(&sizes);
                let index: Vec<i64> = read(index)?.into_iter().map(i64::from_scalar).collect();
                for i in &index {
                    torch_check_index!(
                        (0..sizes[dim as usize]).contains(i),
                        "index out of range in self"
                    );
                }
                target[dim as usize] = index.len() as i64;
                let mut own = strides.clone();
                own[dim as usize] = 0;
                let coordinate = row_major(&target)[dim as usize];
                let places = offsets(&target, &own, 1).into_iter().enumerate().map(|(i, base)| {
                    let along = index[(i as i64 / coordinate) as usize % index.len()];
                    values[(base + along * strides[dim as usize]) as usize]
                });
                write(out, &places.collect::<Vec<_>>())
            })
        },
        index_tensor_out: |iter, _, sizes, strides, _| {
            let dtype = iter.dtype(0);
            indexed(iter, 2, sizes, strides, |places, offset| {
                store(
                    places[0],
                    dtype,
                    load(places[1].wrapping_byte_offset(offset as isize), dtype),
                );
            })
        },
        isnan: tensor_compare::isnan,
        le_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a <= b)),
        linspace_out: |start, end, steps, out| {
            range_factories::linspace_out(start, end, steps, out, |iter| {
                let i = std::cell::Cell::new(0);
                let [from, to] = [start, end].map(f64::from_scalar);
                let step = (to - from) / (steps - 1) as f64;
                elementwise(iter, |_| Scalar::Double(from + i.replace(i.get() + 1) as f64 * step))
            })
        },
        log_sigmoid_forward: activation::log_sigmoid_forward,
        log_sigmoid_forward_output: |self_, output, buffer| {
            activation::log_sigmoid_forward_out(self_, output, buffer, |iter| {
                let dtype = iter.dtype(0);
                let locked = iter.lock()?;
                each(&locked, |places| {
                    let x = f64::from_scalar(load(places[2], dtype));
                    let rest = (-x.abs()).exp();
                    store(places[0], dtype, Scalar::Double(x.min(0.0) - rest.ln_1p()));
                    store(places[1], dtype, Scalar::Double(rest));
                });
                Ok(())
            })
        },
        logical_and_out: |self_, other, out| {
            binary_ops::comparison_op_out(self_, other, out, |iter| {
                elementwise(iter, |x| (truth(x[0]) && truth(x[1])).into())
            })
        },
        logical_not_out: |self_, out| {
            unary_ops::logical_not_out(self_, out, |iter| {
                elementwise(iter, |x| (!truth(x[0])).into())
            })
        },
        logical_or_out: |self_, other, out| {
            binary_ops::comparison_op_out(self_, other, out, |iter| {
                elementwise(iter, |x| (truth(x[0]) || truth(x[1])).into())
            })
        },
        masked_fill_: indexing::masked_fill_,
        masked_fill__scalar: |self_, mask, value| {
            indexing::masked_fill__scalar(self_, mask, value, |iter, value| {
                let dtype = iter.dtype(0);
                // The kernel of the original checks the number even if no element changes.
                at_dispatch_stored_types!(dtype, "masked_fill", T => value.to::<T>().map(|_| ()))?;
                let locked = iter.lock()?;
                each(&locked, |places| {
                    if truth(load(places[1], ScalarType::Bool)) {
                        store(places[0], dtype, value);
                    }
                });
                Ok(())
            })
        },
        max: |self_| reduce_ops::max(self_, |x, out| select_all(x, out, |a, b| a >= b)),
        max_unary_out: |self_, out| {
            reduce_ops::max_unary_out(self_, out, |x, out| select_all(x, out, |a, b| a >= b))
        },
        mean_out: |self_, dim, keepdim, _, out| reduce_ops::mean_out(self_, dim, keepdim, out),
        min: |self_| reduce_ops::min(self_, |x, out| select_all(x, out, |a, b| a <= b)),
        min_unary_out: |self_, out| {
            reduce_ops::min_unary_out(self_, out, |x, out| select_all(x, out, |a, b| a <= b))
        },
        mm_out: |a, b, out| matmul(None, a, b, Scalar::Long(1), out),
        mse_loss_backward: loss::mse_loss_backward,
        mse_loss_backward_grad_input: |grad_output, self_, target, reduction, grad_input| {
            loss::mse_loss_backward_out(
                grad_output,
                self_,
                target,
                reduction,
                grad_input,
                |iter, norm| {
                    elementwise(iter, |x| {
                        let [a, b, grad] = [x[0], x[1], x[2]].map(f64::from_scalar);
                        Scalar::Double(norm * (a - b) * grad)
                    })
                },
            )
        },
        mse_loss_out: |iter, self_, target, reduction, out| {
            loss::mse_loss_out(iter, self_, target, reduction, out, |iter| {
                elementwise(iter, |x| {
                    Scalar::Double((f64::from_scalar(x[0]) - f64::from_scalar(x[1])).powi(2))
                })
            })
        },
        mul_out: |iter, _, _, _| elementwise(iter, |x| mul(x[0], x[1])),
        multinomial: distributions::multinomial,
        // The tests compare only the shape of the result.
        multinomial_out: |self_, num_samples, replacement, generator, out| {
            distributions::multinomial_out(
                self_,
                num_samples,
                replacement,
                generator,
                out,
                |_, _, _, _, out| write(out, &vec![Scalar::Long(0); out.numel() as usize]),
            )
        },
        ne_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a != b)),
        ne_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a != b)),
        neg_out: |iter, _, _| elementwise(iter, |x| mul(Scalar::Long(-1), x[0])),
        nll_loss2d_forward: loss_nll2d::nll_loss2d_forward,
        nll_loss2d_forward_output: |self_, target, weight, reduction, ignore_index, out, total| {
            loss_nll2d::nll_loss2d_forward_out(
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                out,
                total,
                nll,
            )
        },
        nll_loss_forward_output: |self_, target, weight, reduction, ignore_index, out, total| {
            loss_nll::nll_loss_forward_out(
                self_,
                target,
                weight,
                reduction,
                ignore_index,
                out,
                total,
                nll,
            )
        },
        normal: distributions::normal_tensor_float,
        normal_float_tensor: distributions::normal_float_tensor,
        normal_float_tensor_out: distributions::normal_float_tensor_out,
        normal_tensor_float_out: distributions::normal_tensor_float_out,
        normal_tensor_tensor: distributions::normal_tensor_tensor,
        normal_tensor_tensor_out: distributions::normal_tensor_tensor_out,
        nonzero: indexing::nonzero,
        nonzero_out: |self_, out| {
            let is_nonzero =
                |x: &Tensor| -> Result<Vec<bool>> { Ok(read(x)?.into_iter().map(truth).collect()) };
            let count = |x: &Tensor| Ok(is_nonzero(x)?.into_iter().filter(|x| *x).count() as i64);
            indexing::nonzero_out(self_, out, count, |x, out| {
                let sizes = x.sizes();
                let strides = row_major(&sizes);
                let found = is_nonzero(x)?.into_iter().enumerate().filter(|(_, x)| *x);
                let coordinates = found.flat_map(|(i, _)| {
                    let dims = sizes.iter().zip(&strides);
                    dims.map(move |(size, stride)| Scalar::Long(i as i64 / stride % size))
                });
                write(out, &coordinates.collect::<Vec<_>>())
            })
        },
        normal_: |self_, mean, std, generator| {
            distributions::normal_(self_, mean, std, generator, normal)
        },
        pow_scalar_out: pow::pow_scalar_out,
        pow_tensor_scalar_out: |iter, self_, exponent, out| {
            pow::pow_tensor_scalar_out(iter, self_, exponent, out, |iter, exponent| {
                elementwise(iter, |x| power(x[0], exponent))
            })
        },
        pow_tensor_tensor_out: |iter, _, _, _| elementwise(iter, |x| power(x[0], x[1])),
        prod: |self_, dtype| {
            reduce_ops::prod(self_, dtype, |iter| reduce(iter, Scalar::Long(1), mul))
        },
        random_: |self_, generator| distributions::random_(self_, generator, random),
        random__from: |self_, from, to, generator| {
            distributions::random__from(self_, from, to, generator, random)
        },
        random__to: |self_, to, generator| distributions::random__to(self_, to, generator, random),
        randperm_generator_out: |n, generator, out| {
            tensor_factories::randperm_generator_out(n, generator, out, |out, generator| {
                let order = with_cpu_generator(generator, |g| randperm(n as usize, g))?;
                write(out, &order.into_iter().map(Scalar::Long).collect::<Vec<_>>())
            })
        },
        relu: activation::relu,
        relu_: activation::relu_,
        resize_: resize::resize_,
        roll: tensor_transformations::roll,
        scatter_add_out: |self_, dim, index, src, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                let values = scatter_source(src, index)?;
                scatter(out, dim, index, |i| values[i], add)
            })
        },
        scatter_reduce_out: |self_, dim, index, src, reduce, out| {
            let f = match ReductionType::parse(reduce)? {
                ReductionType::Sum => add,
                ReductionType::Prod => mul,
            };
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                let values = scatter_source(src, index)?;
                scatter(out, dim, index, |i| values[i], f)
            })
        },
        scatter_src_out: |self_, dim, index, src, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                let values = scatter_source(src, index)?;
                scatter(out, dim, index, |i| values[i], |_, new| new)
            })
        },
        scatter_value_out: |self_, dim, index, value, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter(out, dim, index, |_| value, |_, new| new)
            })
        },
        scatter_value_reduce_out: |self_, dim, index, value, reduce, out| {
            let f = match ReductionType::parse(reduce)? {
                ReductionType::Sum => add,
                ReductionType::Prod => mul,
            };
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter(out, dim, index, |_| value, f)
            })
        },
        sigmoid_out: |iter, _, _| elementwise(iter, real(sigmoid)),
        std_correction: |self_, dim, correction, keepdim| {
            reduce_ops::std_var(self_, dim, correction, keepdim, |iter, correction| {
                variance(iter, correction, true)
            })
        },
        std_correction_out: |self_, dim, correction, keepdim, out| {
            reduce_ops::std_var_out(self_, dim, correction, keepdim, out, |iter, correction| {
                variance(iter, correction, true)
            })
        },
        sub_out: |iter, _, _, alpha, _| {
            let minus = alpha.negate()?;
            elementwise(iter, |x| add(x[0], mul(minus, x[1])))
        },
        sum_intlist_out: |self_, dim, keepdim, _, out| {
            reduce_ops::sum_out(self_, dim, keepdim, out, |iter| reduce(iter, Scalar::Long(0), add))
        },
        unfold: tensor_shape::unfold,
        unfold_backward: unfold_backward::unfold_backward,
        uniform_: |self_, from, to, generator| {
            distributions::uniform_(self_, from, to, generator, uniform)
        },
        var_correction: |self_, dim, correction, keepdim| {
            reduce_ops::std_var(self_, dim, correction, keepdim, |iter, correction| {
                variance(iter, correction, false)
            })
        },
        var_correction_out: |self_, dim, correction, keepdim, out| {
            reduce_ops::std_var_out(self_, dim, correction, keepdim, out, |iter, correction| {
                variance(iter, correction, false)
            })
        },
        view: tensor_shape::view,
        where_self: |condition, self_, other| {
            tensor_compare::where_self(condition, self_, other, |iter| {
                elementwise(iter, |x| if truth(x[0]) { x[1] } else { x[2] })
            })
        },
        where_self_out: |condition, self_, other, out| {
            tensor_compare::where_self_out(condition, self_, other, out, |iter| {
                elementwise(iter, |x| if truth(x[0]) { x[1] } else { x[2] })
            })
        },
        zero_: fill::zero_,

        // Images.
        convolution_overrideable: |input,
                                   weight,
                                   bias,
                                   stride,
                                   padding,
                                   dilation,
                                   t,
                                   out_pad,
                                   g| {
            let kernel = images::convolution;
            convolution::convolution_overrideable(
                input, weight, bias, stride, padding, dilation, t, out_pad, g, kernel,
            )
        },
        convolution_backward_overrideable: |grad,
                                            x,
                                            weight,
                                            stride,
                                            pad,
                                            dilation,
                                            t,
                                            out_pad,
                                            g,
                                            mask| {
            let kernel = images::convolution_backward;
            convolution::convolution_backward_overrideable(
                grad, x, weight, stride, pad, dilation, t, out_pad, g, mask, kernel,
            )
        },
        max_pool2d_with_indices_out: |x, size, stride, padding, dilation, _, out, indices| {
            let kernel = images::max_pool;
            dilated_max_pool2d::max_pool2d_with_indices_out(
                x, size, stride, padding, dilation, out, indices, kernel,
            )
        },
        max_pool2d_with_indices_backward_grad_input: |grad, _, _, _, _, _, _, indices, out| {
            let kernel = images::max_pool_backward;
            dilated_max_pool2d::max_pool2d_with_indices_backward_out(grad, indices, out, kernel)
        },
        avg_pool2d_out: |x, kh, kw, dh, dw, padh, padw, _, count_include_pad, divisor, out| {
            let (size, stride, padding) = ([kh, kw], [dh, dw], [padh, padw]);
            let kernel = images::average_pool;
            average_pool2d::avg_pool2d_out(
                x,
                size,
                stride,
                padding,
                count_include_pad,
                divisor,
                out,
                kernel,
            )
        },
        avg_pool2d_backward_grad_input: |grad,
                                         x,
                                         size,
                                         stride,
                                         padding,
                                         _,
                                         include,
                                         divisor,
                                         out| {
            let kernel = images::average_pool_backward;
            average_pool2d::avg_pool2d_backward_out(
                grad, x, size, stride, padding, include, divisor, out, kernel,
            )
        },
        adaptive_avg_pool2d_out: |x, size, out| {
            adaptive_average_pooling::adaptive_avg_pool2d_out(x, size, out, images::average_pool)
        },
        _adaptive_avg_pool2d: |x, size| {
            adaptive_average_pooling::_adaptive_avg_pool2d(x, size, images::average_pool)
        },
        _adaptive_avg_pool2d_backward: |grad, x| {
            let kernel = images::average_pool_backward;
            adaptive_average_pooling::_adaptive_avg_pool2d_backward(grad, x, kernel)
        },
        native_batch_norm: |x, weight, bias, mean, var, training, momentum, eps| {
            let kernel = images::batch_norm;
            normalization::native_batch_norm(
                x, weight, bias, mean, var, training, momentum, eps, kernel,
            )
        },
        native_batch_norm_out: |x, w, b, mean, var, training, momentum, eps, out, m, i| {
            let kernel = images::batch_norm;
            normalization::native_batch_norm_out(
                x, w, b, mean, var, training, momentum, eps, out, m, i, kernel,
            )
        },
        native_batch_norm_backward: |grad, x, w, mean, var, m, i, train, eps, mask| {
            let kernel = images::batch_norm_backward;
            normalization::native_batch_norm_backward(
                grad, x, w, mean, var, m, i, train, eps, mask, kernel,
            )
        },
        ..CpuKernels::incomplete()
    }
}
