// SPDX-License-Identifier: BSD-3-Clause

//! How this crate uses a backend whose memory the CPU cannot reach. The backend here is a stand-in
//! that hides ordinary memory behind an opaque buffer and has almost no kernels. The tests check
//! which calls reach a backend and with what; they say nothing about the computation of a real GPU.

mod common;

use common::reference::copy_elements;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Once, OnceLock};
use torch2rust_aten::kernels::GpuKernels;
use torch2rust_aten::native::{fill, resize, scalar, tensor_factories, tensor_shape};
use torch2rust_aten::{
    Backend, Generator, GeneratorOpts, Tensor, TensorIterator, ToOpts, default_generator,
    get_rng_state, initial_seed, manual_seed, ops, register_backend, seed, set_rng_state,
    synchronize,
};
use torch2rust_c10::{
    Allocator, DEFAULT_RNG_SEED_VAL, DataPtr, Device, DeviceType, DispatchKey, ErrorKind, Result,
    Scalar, ScalarType, SharedPtr, get_cpu_allocator, set_allocator, torch_check,
};

const DEVICE: Device = Device::new(DeviceType::MPS, 0);

/// Memory that only the backend knows how to reach.
struct Buffer(DataPtr);

struct StandInAllocator;

impl Allocator for StandInAllocator {
    fn allocate(&'static self, nbytes: usize) -> Result<DataPtr> {
        let memory = get_cpu_allocator().allocate(nbytes)?;
        Ok(DataPtr::opaque(Box::new(Buffer(memory)), DEVICE))
    }

    fn copy_data(&self, dest: &mut DataPtr, src: &DataPtr, count: usize) -> Result<()> {
        let [to, from] = [&*dest, src].map(|data| &data.context::<Buffer>().unwrap().0);
        assert!(count <= to.nbytes() && count <= from.nbytes());
        // SAFETY: both have that many bytes, and `dest` is new memory that nobody else uses.
        unsafe { from.get().copy_to_nonoverlapping(to.get().cast_mut(), count) };
        Ok(())
    }
}

static COPIES: AtomicUsize = AtomicUsize::new(0);
static NON_BLOCKING_COPIES: AtomicUsize = AtomicUsize::new(0);
static SYNCHRONIZED: AtomicUsize = AtomicUsize::new(0);
/// The numbers from the CPU that `add` got.
static NUMBERS: Mutex<Vec<Scalar>> = Mutex::new(Vec::new());

struct StandIn;

impl Backend for StandIn {
    fn device_type(&self) -> DeviceType {
        DeviceType::MPS
    }

    fn device_count(&self) -> usize {
        1
    }

    fn current_device(&self) -> Device {
        DEVICE
    }

    fn copy(&self, iterator: &mut TensorIterator, non_blocking: bool) -> Result<()> {
        COPIES.fetch_add(1, Ordering::SeqCst);
        NON_BLOCKING_COPIES.fetch_add(usize::from(non_blocking), Ordering::SeqCst);
        let mut locked = iterator.lock()?;
        for arg in 0..2 {
            if iterator.device(arg).is_cpu() {
                continue;
            }
            // An opaque buffer has the address 0, so the address of the operand is its offset.
            let offset = locked.data_ptr(arg).get().addr() as i64;
            let buffer =
                locked.guard().data_ptr(iterator.meta(arg).storage()?)?.context::<Buffer>();
            torch_check!(buffer.is_some(), "the memory comes from another allocator");
            let start = SharedPtr::new(buffer.unwrap().0.get().cast_mut());
            let strides = locked.strides(arg).to_vec();
            locked.nest_mut().set_operand(arg, start.byte_offset(offset), &strides);
        }
        copy_elements(&locked, iterator.dtype(0), iterator.dtype(1));
        Ok(())
    }

    fn synchronize(&self, device: Device) -> Result<()> {
        assert_eq!(device, DEVICE);
        SYNCHRONIZED.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn default_generator(&self, device: Device) -> Result<Generator> {
        static DEFAULT: OnceLock<Generator> = OnceLock::new();
        assert_eq!(device, DEVICE);
        Ok(DEFAULT.get_or_init(Generator::new).clone())
    }

    fn new_generator(&self, _device: Device) -> Result<Generator> {
        Ok(Generator::new())
    }
}

fn kernels() -> GpuKernels {
    GpuKernels {
        _local_scalar_dense: scalar::local_scalar_dense_by_copy,
        _reshape_alias: tensor_shape::_reshape_alias,
        add_out: |iterator, _, _, _, _| {
            if iterator.is_cpu_scalar(2) {
                NUMBERS.lock().push(iterator.cpu_scalar(2)?);
            }
            Ok(())
        },
        as_strided: tensor_shape::as_strided,
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        fill_: fill::fill_,
        resize_: resize::resize_,
        view: tensor_shape::view,
        ..GpuKernels::incomplete()
    }
}

/// Registers both backends and makes a tensor on the CPU.
fn numbers() -> Tensor {
    static ONCE: Once = Once::new();
    common::reference::register();
    ONCE.call_once(|| {
        set_allocator(DeviceType::MPS, &StandInAllocator, 0);
        register_backend(&StandIn, || kernels().register(DispatchKey::MPS));
    });
    Tensor::from_slice(&[0f32, 1.0, 2.0, 3.0, 4.0, 5.0], [2, 3])
}

fn error<T>(result: Result<T>) -> torch2rust_c10::Error {
    match result {
        Ok(_) => panic!("the call must fail"),
        Err(error) => error,
    }
}

#[test]
fn tensors_move_between_devices() {
    let x = numbers();
    let y = x.to(DeviceType::MPS);
    assert_eq!(y.device(), DEVICE);
    assert!(y.is_mps() && !y.is_alias_of(&x));
    assert!(y.to(DEVICE).is_same(&y) && y.to(&y).is_same(&y));
    assert_eq!(y.cpu().to_vec::<f32>(), x.to_vec::<f32>());
    // Views, other types and copies inside the device go the same way.
    assert_eq!(y.t().to_vec::<f32>(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert_eq!(y.select(0, 1).to((DeviceType::CPU, ScalarType::Long)).to_vec::<i64>(), [3, 4, 5]);
    assert_eq!(y.to(ScalarType::Half).to(ScalarType::Float).to_vec::<f32>(), x.to_vec::<f32>());
    assert_eq!(y.clone().to_vec::<f32>(), x.to_vec::<f32>());
    assert_eq!(x.copy_(&y.t().reshape([2, 3])).to_vec::<f32>(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
}

#[test]
fn a_number_can_be_read() {
    let y = numbers().to(DEVICE);
    assert_eq!(y.i((1, 2)).item(), Scalar::Double(5.0));
    assert_eq!(error(y.try_item()).kind(), ErrorKind::Runtime);
}

#[test]
fn non_blocking_reaches_the_backend() {
    let before = NON_BLOCKING_COPIES.load(Ordering::SeqCst);
    let opts = ToOpts { non_blocking: true, ..ToOpts::default() };
    let _ = numbers().to_opts(DEVICE, opts);
    assert_eq!(NON_BLOCKING_COPIES.load(Ordering::SeqCst), before + 1);
    assert!(COPIES.load(Ordering::SeqCst) > 0);
}

/// Nothing is computed on the CPU instead.
#[test]
fn missing_kernels_name_the_operator_and_the_device() {
    let y = numbers().to(DEVICE);
    let calls = [
        ("aten::mul", y.try_mul(&y)),
        ("aten::exp", y.try_exp()),
        ("aten::abs", y.try_abs()),
        ("aten::sum", y.try_sum()),
        ("aten::random_", y.try_random_()),
    ];
    for (name, result) in calls {
        let error = error(result);
        assert_eq!(error.kind(), ErrorKind::NotImplemented);
        assert!(error.message().contains(name) && error.message().contains("'mps'"), "{error}");
    }
}

#[test]
fn devices_do_not_mix_except_for_numbers() {
    let (x, y) = (numbers(), numbers().to(DEVICE));
    assert_eq!(error(y.try_add(&x)).kind(), ErrorKind::Runtime);
    assert_eq!(error(x.try_add(&y)).kind(), ErrorKind::Runtime);
    assert_eq!((&y + 7.0).device(), DEVICE);
    assert_eq!((&y + Tensor::from_slice(&[8f32], [])).device(), DEVICE);
    let numbers = NUMBERS.lock();
    assert!(numbers.contains(&Scalar::Double(7.0)) && numbers.contains(&Scalar::Double(8.0)));
}

#[test]
fn types_and_devices_that_do_not_exist_are_reported() {
    let x = numbers();
    assert_eq!(error(x.try_to((DEVICE, ScalarType::Double))).kind(), ErrorKind::Type);
    let empty = |dtype, device| ops::empty::call(&[1], Some(dtype), None, Some(device), None, None);
    assert_eq!(error(empty(ScalarType::Double, DEVICE)).kind(), ErrorKind::Type);
    for dtype in [
        ScalarType::Char,
        ScalarType::Short,
        ScalarType::UInt16,
        ScalarType::UInt32,
        ScalarType::UInt64,
    ] {
        assert_eq!(empty(dtype, DEVICE).unwrap().dtype(), dtype);
    }
    let second = Device::new(DeviceType::MPS, 1);
    assert_eq!(error(empty(ScalarType::Float, second)).kind(), ErrorKind::Runtime);
    assert_eq!(error(x.try_to(second)).kind(), ErrorKind::Runtime);
    assert_eq!(error(x.try_to(DeviceType::CUDA)).kind(), ErrorKind::NotImplemented);
}

#[test]
fn memory_of_another_device_cannot_be_accessed_directly() {
    let y = numbers().to(DEVICE);
    assert_eq!(error(y.try_with_data(|_: &[f32]| ())).kind(), ErrorKind::Runtime);
    assert_eq!(error(y.try_with_data_mut(|_: &mut [f32]| ())).kind(), ErrorKind::Runtime);
}

#[test]
fn a_seed_reaches_every_device() {
    numbers();
    let generator = default_generator(DeviceType::MPS.into()).unwrap();
    assert_eq!(manual_seed(77), default_generator(DeviceType::CPU.into()).unwrap());
    assert_eq!((initial_seed(), generator.initial_seed()), (77, 77));
    let state = get_rng_state();
    let unpredictable = seed();
    assert_ne!(unpredictable, 77);
    assert_eq!((initial_seed(), generator.initial_seed()), (unpredictable, unpredictable));
    set_rng_state(&state);
    assert_eq!(initial_seed(), 77);
    let new = Generator::new_opts(GeneratorOpts { device: DEVICE });
    assert_eq!(new.initial_seed(), DEFAULT_RNG_SEED_VAL);
    synchronize(DeviceType::MPS.into()).unwrap();
    assert_eq!(SYNCHRONIZED.load(Ordering::SeqCst), 1);
}

#[test]
fn resizing_keeps_the_elements_on_the_device() {
    let y = numbers().to(DEVICE).view([6]);
    y.resize_([8]);
    assert_eq!(y.to_vec::<f32>()[..6], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
}
