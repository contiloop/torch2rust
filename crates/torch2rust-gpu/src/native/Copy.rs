// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/Copy.h
//   replaced aten/src/ATen/native/mps/operations/Copy.mm
//   replaced aten/src/ATen/native/cuda/Copy.h
//   replaced aten/src/ATen/native/cuda/Copy.cu

//! Copies between tensors, types and devices.
//!
//! Between two tensors on the GPU, a kernel copies and converts. Between the devices, bytes are
//! copied without changing their type, and the GPU does the rest: it converts, and it follows the
//! strides. Metal cannot store doubles, so a CPU double is converted before transfer.

use super::complex::{self, Transform};
use super::elem::Elem;
use super::loops::{Operand, Operation, V, elementwise, run};
use crate::command::{Command, Kernel, Target, buffer};
use crate::stream::{Queue, queue};
use cubecl::ir::Scope;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use std::ptr::null_mut;
use torch2rust_aten::{
    KernelOperands, LoopNest, Tensor, TensorIterator, at_dispatch_stored_and_complex,
};
use torch2rust_c10::{
    Access, DataPtr, Element, Result, Scalar, ScalarType, SharedPtr, convert, torch_check,
};

/// The schema returns a tensor without declaring an in-place change. Like the MPS
/// implementation, resize and copy below view tracking so the version stays unchanged.
pub(crate) fn _copy_from_and_resize_mps(src: &Tensor, dst: &Tensor) -> Result<Tensor> {
    torch2rust_aten::native::resize::resize_(dst, &src.sizes(), None)?;
    torch2rust_aten::native::copy::copy_(dst, src, false)
}

/// Every element stays as it is, apart from its type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Identity;

impl Operation for Identity {
    fn expand(&self, _: &Scope, values: &[V]) -> SmallVec<[V; 2]> {
        smallvec![values[0]]
    }
}

/// The type in which a conversion passes through the kernel. It holds every value of `from`.
pub(crate) fn passing_type(from: Elem) -> Elem {
    match from {
        Elem::F16 | Elem::BF16 => Elem::F32,
        other => other,
    }
}

pub(crate) fn copy_kernel(iter: &TensorIterator) -> Result<()> {
    let transform = Transform::between(iter);
    let dtypes = [iter.dtype(0), iter.dtype(1)];
    // TensorIterator permits non-dense views whose overlap it cannot decide.
    // Serializing repeated writes alone still lets a thread overwrite another
    // thread's input. Gather all source elements before updating the destination.
    if iter.meta(0).storage()?.is_alias_of(iter.meta(1).storage()?) {
        let device = iter.device(0);
        let bytes = torch2rust_aten::empty_tensor::compute_storage_nbytes_contiguous(
            &[iter.numel()],
            dtypes[1].element_size(),
            0,
        )?;
        let packed = crate::allocator_for(device)?.allocate(bytes)?;
        let locked = iter.lock()?;
        let source = locked.guard().data_ptr(iter.meta(1).storage()?)?;
        let target = locked.guard().data_ptr(iter.meta(0).storage()?)?;
        let mut queue = queue(device)?;
        copy_through(
            &mut queue,
            &locked,
            [&packed, source],
            0,
            [dtypes[1]; 2],
            Transform::default(),
        )?;
        // Seal the gather before scheduling any store to the original
        // buffer, even when a later overwrite makes its old contents dead.
        queue.encode_waiting();
        return copy_through(&mut queue, &locked, [target, &packed], 1, dtypes, transform);
    }
    if transform.needed() || dtypes.iter().any(|t| t.is_complex_type()) {
        let locked = iter.lock()?;
        let memory = |arg| locked.guard().data_ptr(iter.meta(arg).storage()?);
        return complex::copy(
            &mut *queue(iter.device(0))?,
            &locked,
            [memory(0)?, memory(1)?],
            dtypes,
            transform,
        );
    }
    let from = Elem::stored(iter.dtype(1), "copy_")?;
    elementwise(iter, passing_type(from), Identity, &[])
}

/// Copies words or bytes from one buffer to another.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CopyBytes {
    /// Whether everything is a multiple of 16 bytes, so that vectors can be copied.
    in_vectors: bool,
}

#[cube(launch_unchecked)]
fn copy_words<E: Numeric, W: Size>(
    from: &[Vector<E, W>],
    to: &mut [Vector<E, W>],
    count: u32,
    #[define(E)] _elem: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        to[i as usize] = from[i as usize];
    }
}

impl CopyBytes {
    fn step(&self) -> usize {
        if self.in_vectors { 16 } else { 1 }
    }
}

const UNITS: u32 = 256;

impl Kernel for CopyBytes {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        let (width, elem) = if self.in_vectors { (4, Elem::I32) } else { (1, Elem::U8) };
        Box::new(copy_words::CopyWords::new(
            settings,
            device,
            properties,
            buffer(),
            buffer(),
            (),
            width,
            elem.ty(),
        ))
    }
}

/// Makes the command that copies `count` bytes from the start of one block to a place in another.
fn push_copy_bytes(
    queue: &mut Queue,
    from: &DataPtr,
    to: &DataPtr,
    offset: usize,
    count: usize,
) -> Result<()> {
    let in_vectors = offset.is_multiple_of(16) && count.is_multiple_of(16);
    let kernel = CopyBytes { in_vectors };
    let steps = (count / kernel.step()) as u32;
    let command = Command::new(&kernel, [steps.div_ceil(UNITS), 1, 1]);
    queue.push(command.read(from, 0, steps).write(to, offset, steps).u32(steps))
}

/// Sets 32-bit words to zero.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FillZero;

#[cube(launch_unchecked)]
fn zero_words(to: &mut [u32], count: u32) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        to[i as usize] = 0u32;
    }
}

impl Kernel for FillZero {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        Box::new(zero_words::ZeroWords::new(settings, device, properties, buffer(), ()))
    }
}

/// Sets bytes from a place in memory on to zero. Both numbers are multiples of 4.
pub(crate) fn fill_zero(
    queue: &mut Queue,
    (memory, offset): (&DataPtr, usize),
    nbytes: usize,
) -> Result<()> {
    let words = (nbytes / 4) as u32;
    let command = Command::new(&FillZero, [words.div_ceil(UNITS), 1, 1]);
    queue.push(command.write(memory, offset, words).u32(words))
}

/// Copies the first bytes of one block of the GPU to another.
pub(crate) fn copy_bytes(from: &DataPtr, to: &DataPtr, count: usize) -> Result<()> {
    push_copy_bytes(&mut *queue(to.device())?, from, to, 0, count)
}

/// `Backend::copy`: from the second operand of the iterator to the first.
pub(crate) fn copy(iter: &mut TensorIterator, _non_blocking: bool) -> Result<()> {
    let devices = (iter.device(0), iter.device(1));
    match (devices.0.is_cpu(), devices.1.is_cpu()) {
        (false, false) if devices.0.is_cuda() && devices.1.is_cuda() && devices.0 != devices.1 => {
            copy_between_devices(iter)
        }
        (false, false) => {
            torch_check!(devices.0 == devices.1, "cannot copy from {} to {}", devices.1, devices.0);
            copy_kernel(iter)
        }
        (false, true) => copy_from_cpu(iter),
        (true, _) => copy_to_cpu(iter),
    }
}

/// Whether an operand has its elements one after the other in the order of the loops.
fn is_dense(nest: &LoopNest, arg: usize) -> bool {
    *nest.strides(arg) == dense_strides(nest.shape(), nest.element_size(arg))[..]
        || nest.numel() == 1
}

/// The strides of elements that are in the order of the loops, in bytes.
fn dense_strides(shape: &[i64], element_size: i64) -> SmallVec<[i64; 6]> {
    let mut step = element_size;
    let mut strides = SmallVec::new();
    for size in shape {
        strides.push(step);
        step *= size;
    }
    strides
}

/// The type in which the elements cross over between the devices. The GPU does all conversions
/// except those of `float64`.
fn crossing_type(cpu: ScalarType, gpu: ScalarType) -> ScalarType {
    if cpu.to_real_value_type() == ScalarType::Double { gpu } else { cpu }
}

/// Runs the copy kernel with other memory in place of one operand, whose elements are dense there.
fn copy_through(
    queue: &mut Queue,
    nest: &LoopNest,
    memory: [&DataPtr; 2],
    dense_arg: usize,
    dtypes: [ScalarType; 2],
    transform: Transform,
) -> Result<()> {
    let mut nest = nest.clone();
    let strides = dense_strides(nest.shape(), dtypes[dense_arg].element_size() as i64);
    nest.set_operand(dense_arg, SharedPtr::new(null_mut()), &strides);
    if transform.needed() || dtypes.iter().any(|t| t.is_complex_type()) {
        return complex::copy(queue, &nest, memory, dtypes, transform);
    }
    let elem = |arg: usize| Elem::stored(dtypes[arg], "copy_");
    let elems = [elem(0)?, elem(1)?];
    let sources = memory.map(Operand::Memory);
    run(queue, &nest, &elems, &sources, passing_type(elems[1]), &Identity, &[])
}

/// CubeCL handles belong to one client. Gather and convert on the source GPU,
/// transfer only bytes through the host, then scatter on the destination GPU.
/// Never hold two queues, even for simultaneous copies in opposite directions.
fn copy_between_devices(iter: &TensorIterator) -> Result<()> {
    let (to, from) = (iter.device(0), iter.device(1));
    let dtype = iter.dtype(0);
    let nbytes = iter.numel() as usize * dtype.element_size();
    let packed = crate::allocator_for(from)?.allocate(nbytes)?;
    let received = crate::allocator_for(to)?.allocate(nbytes)?;
    let locked = iter.lock()?;
    let source = locked.guard().data_ptr(iter.meta(1).storage()?)?;
    let target = locked.guard().data_ptr(iter.meta(0).storage()?)?;
    let mut bytes = vec![0; nbytes];
    {
        let mut sender = queue(from)?;
        copy_through(
            &mut sender,
            &locked,
            [&packed, source],
            0,
            [dtype, iter.dtype(1)],
            Transform::between(iter),
        )?;
        sender.read(&packed, 0, &mut bytes)?;
    }
    let mut receiver = queue(to)?;
    receiver
        .write(&received, 0, &bytes, |q, stage| push_copy_bytes(q, stage, &received, 0, nbytes))?;
    copy_through(
        &mut receiver,
        &locked,
        [target, &received],
        1,
        [dtype, dtype],
        Transform::default(),
    )
}

fn copy_from_cpu(iter: &TensorIterator) -> Result<()> {
    let (to, from) = (iter.dtype(0), iter.dtype(1));
    let crossing = crossing_type(from, to);
    let nbytes = iter.numel() as usize * crossing.element_size();
    let device = iter.device(0);
    let transform = Transform::between(iter);
    let needs_kernel = transform.needed() || to != crossing || !is_dense(iter, 0);
    let temporary =
        if needs_kernel { Some(crate::allocator_for(device)?.allocate(nbytes)?) } else { None };
    let locked = iter.lock()?;
    let target = locked.guard().data_ptr(iter.meta(0).storage()?)?;
    let gathered;
    let bytes = if crossing == from && is_dense(&locked, 1) {
        // SAFETY: the operand is dense, so the iterator has checked that all these bytes are inside
        // its storage, which is locked.
        unsafe { std::slice::from_raw_parts(locked.data_ptr(1).get().cast_const(), nbytes) }
    } else {
        gathered = gather(&locked, 1, from, crossing)?;
        &gathered[..]
    };
    let mut queue = queue(device)?;
    match &temporary {
        None => {
            let offset = locked.data_ptr(0).get().addr();
            queue.write(target, offset, bytes, |queue, staging| {
                push_copy_bytes(queue, staging, target, offset, nbytes)
            })
        }
        Some(memory) => {
            queue.write(memory, 0, bytes, |queue, staging| {
                push_copy_bytes(queue, staging, memory, 0, nbytes)
            })?;
            copy_through(&mut queue, &locked, [target, memory], 1, [to, crossing], transform)
        }
    }
}

fn copy_to_cpu(iter: &TensorIterator) -> Result<()> {
    let (to, from) = (iter.dtype(0), iter.dtype(1));
    let crossing = crossing_type(to, from);
    let nbytes = iter.numel() as usize * crossing.element_size();
    let device = iter.device(1);
    let transform = Transform::between(iter);
    let needs_kernel = transform.needed() || from != crossing || !is_dense(iter, 1);
    let temporary =
        if needs_kernel { Some(crate::allocator_for(device)?.allocate(nbytes)?) } else { None };
    let locked = iter.lock()?;
    let source = locked.guard().data_ptr(iter.meta(1).storage()?)?;
    let mut queue = queue(device)?;
    let (memory, offset) = match &temporary {
        None => (source, locked.data_ptr(1).get().addr()),
        Some(memory) => {
            copy_through(&mut queue, &locked, [memory, source], 0, [crossing, from], transform)?;
            (memory, 0)
        }
    };
    if crossing == to && is_dense(&locked, 0) {
        // SAFETY: the operand is dense, so the iterator has checked that all these bytes are inside
        // its storage, which is locked for writing.
        let bytes = unsafe { std::slice::from_raw_parts_mut(locked.data_ptr(0).get(), nbytes) };
        return queue.read(memory, offset, bytes);
    }
    let mut bytes = vec![0; nbytes];
    queue.read(memory, offset, &mut bytes)?;
    drop(queue);
    scatter(&locked, 0, to, &bytes, crossing)
}

/// Reads an element of any type from the CPU. A `bool` is read as a byte.
///
/// # Safety
/// `place` is the address of an element of type `F` that nobody writes to at the same time. It need
/// not be aligned.
unsafe fn load<F: Element>(place: *const u8) -> F {
    if F::SCALAR_TYPE == ScalarType::Bool {
        // SAFETY: as the caller promises.
        return F::from_scalar(Scalar::Bool(unsafe { place.read() } != 0));
    }
    // SAFETY: as the caller promises, and every pattern of bits is a number.
    unsafe { place.cast::<F>().read_unaligned() }
}

/// The elements of an operand on the CPU in the order of the loops, converted to another type.
fn gather(nest: &LoopNest, arg: usize, from: ScalarType, to: ScalarType) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; nest.numel() as usize * to.element_size()];
    let count = nest.ntensors();
    at_dispatch_stored_and_complex!(from, "copy_", F => at_dispatch_stored_and_complex!(to, "copy_", D => {
        let mut places = bytes.as_chunks_mut::<{ size_of::<D>() }>().0.iter_mut();
        nest.serial_for_each(0..nest.numel(), |ptrs, strides, size0, size1| {
            for (i, j) in (0..size1).flat_map(|j| (0..size0).map(move |i| (i, j))) {
                let offset = i * strides[arg] + j * strides[count + arg];
                // SAFETY: the loops stay inside the operand, whose storage is locked.
                let value: F = unsafe { load(ptrs[arg].wrapping_byte_offset(offset as isize)) };
                let place = places.next().expect("there is a place for each element");
                // SAFETY: the place has the size of the type.
                unsafe { place.as_mut_ptr().cast::<D>().write_unaligned(convert(value)) };
            }
        });
        Ok(())
    }))?;
    Ok(bytes)
}

/// The reverse of [`gather`].
fn scatter(
    nest: &LoopNest,
    arg: usize,
    to: ScalarType,
    bytes: &[u8],
    from: ScalarType,
) -> Result<()> {
    let count = nest.ntensors();
    at_dispatch_stored_and_complex!(from, "copy_", F => at_dispatch_stored_and_complex!(to, "copy_", D => {
        let mut places = bytes.as_chunks::<{ size_of::<F>() }>().0.iter();
        nest.serial_for_each(0..nest.numel(), |ptrs, strides, size0, size1| {
            for (i, j) in (0..size1).flat_map(|j| (0..size0).map(move |i| (i, j))) {
                let place = places.next().expect("there is a value for each element");
                // SAFETY: the place has the size of the type.
                let value: F = unsafe { load(place.as_ptr()) };
                let offset = i * strides[arg] + j * strides[count + arg];
                let target = ptrs[arg].wrapping_byte_offset(offset as isize).cast::<D>();
                // SAFETY: the loops stay inside the operand, whose storage is locked for writing.
                unsafe { target.write_unaligned(convert(value)) };
            }
        });
        Ok(())
    }))
}

/// `_local_scalar_dense`: waits for the element.
pub(crate) fn local_scalar_dense(self_: &Tensor) -> Result<Scalar> {
    let operands = KernelOperands::new([(self_, Access::Read)]);
    let meta = operands.meta(0);
    torch_check!(!meta.is_empty(), "_local_scalar_dense: Empty tensor not supported");
    let locked = operands.lock()?;
    let memory = locked.guard().data_ptr(meta.storage()?)?;
    at_dispatch_stored_and_complex!(meta.dtype(), "_local_scalar_dense", E => {
        let mut bytes = [0u8; 16];
        let bytes = &mut bytes[..size_of::<E>()];
        queue(meta.device())?.read(memory, locked.ptr(0).get().addr(), bytes)?;
        // SAFETY: the array has the bytes of an element.
        Ok(unsafe { load::<E>(bytes.as_ptr()) }.into())
    })
}
