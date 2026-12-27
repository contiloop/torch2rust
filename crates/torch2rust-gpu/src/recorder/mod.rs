// SPDX-License-Identifier: BSD-3-Clause

//! A stand-in for a GPU of NVIDIA that writes down the commands which it gets, and runs none of them.
//!
//! No machine of this project has such a GPU. But CubeCL makes the code for one on any computer, if it knows
//! the properties of the device. So these tests call the operators with tensors on this device, and look at
//! the kernels that would be launched. They say nothing about results.
//!
//! The calls are those of the suites that compare the kernels of `mps` with PyTorch. A list of kernels
//! would get old, and nobody would notice.

#[path = "../../tests/common/on_cuda.rs"]
mod on_cuda;
#[cfg(feature = "cuda")]
mod ptx;

use crate::command::{AnyKernel, MAX_GROUPS, ProgramId, Programs, SharedKernel, Target};
use crate::cuda::CUDA;
use crate::memory::{self, Block, Owners, downcast};
use crate::stream::{Call, CommandStream, Gpu, Queue};
use cubecl::ir::features::{AtomicUsage, Plane, TypeUsage};
use cubecl::ir::{
    AddressType, DeviceIdentity, DeviceProperties, ElemType, FloatKind, HardwareProperties,
    IntKind, MemoryDeviceProperties, PciVendor, PhysicalDevice, TargetProperties, Type, UIntKind,
    VectorSize,
};
use cubecl::prelude::CubeKernel;
use parking_lot::Mutex;
use serde_json::Value;
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{
    Access, Allocator, DataPtr, Device, DeviceType, Result, ScalarType, set_allocator, torch_check,
    torch_check_with,
};
use torch2rust_parity::Suite;
use torch2rust_parity::calls::{Setting, compare};

/// A kernel with everything that its commands had in common.
#[derive(Clone)]
struct Recorded {
    /// The type that implements [`crate::command::Kernel`], and its value.
    type_name: &'static str,
    value: String,
    kernel: Arc<dyn CubeKernel>,
    /// Pairs of a buffer that is read and one that is written, if they began at the same place in some command,
    /// except for calls whose result PyTorch does not define ([`HAS_RESULT`]).
    overlaps: BTreeSet<(usize, usize)>,
}

thread_local! {
    /// Whether the call of this thread has a result that PyTorch defines. Two families have outputs that share
    /// some elements with an input in another layout.
    static HAS_RESULT: Cell<bool> = const { Cell::new(true) };
}

static GPU: OnceLock<Gpu> = OnceLock::new();
static RECORDS: Mutex<Vec<Recorded>> = Mutex::new(Vec::new());

/// The stand-in, once a test has started it. The device `cuda` is this one then.
pub(crate) fn gpu() -> Option<&'static Gpu> {
    GPU.get()
}

fn start() {
    crate::register();
    torch2rust_parity::reference::register();
    set_allocator(DeviceType::CUDA, &Memory, 1);
    GPU.get_or_init(|| {
        Gpu::new(Queue::new(CUDA, Box::new(Recorder { kernels: Programs::default() })))
    });
}

/// What CubeCL finds out about a GeForce RTX 4090, as `cubecl-cuda` describes it.
fn rtx_4090() -> Target {
    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 1024,
        max_shared_memory_size: 99_328,
        max_cube_count: (i32::MAX as u32, MAX_GROUPS, MAX_GROUPS),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 64),
        num_streaming_multiprocessors: Some(128),
        num_tensor_cores: Some(4),
        min_tensor_cores_dim: Some(8),
        num_cpu_cores: None,
        last_level_cache_size: None,
        max_vector_size: VectorSize::MAX,
        cube_mma_reserved_shared_memory: 0,
    };
    let mut physical = PhysicalDevice::default();
    physical.vendor = Some(PciVendor::Nvidia);
    let identity = DeviceIdentity {
        name: "NVIDIA GeForce RTX 4090".to_owned(),
        fingerprint: "ptx_sm89".to_owned(),
        physical: Some(physical),
    };
    let memory = MemoryDeviceProperties::new(6 << 30, 512);
    let timing = cubecl::profile::TimingMethod::Device;
    let mut device = DeviceProperties::new(Default::default(), memory, hardware, timing, identity);
    device.register_address_type(AddressType::U32);
    let ints = [IntKind::I8, IntKind::I16, IntKind::I32, IntKind::I64].map(ElemType::Int);
    let uints = [UIntKind::U8, UIntKind::U16, UIntKind::U32, UIntKind::U64].map(ElemType::UInt);
    let floats = [FloatKind::F16, FloatKind::BF16, FloatKind::F32, FloatKind::F64];
    for ty in ints.into_iter().chain(uints).chain(floats.map(ElemType::Float)) {
        device.register_type_usage(ty, TypeUsage::all());
    }
    device.register_type_usage(ElemType::Bool, TypeUsage::all());
    for ty in [ElemType::Int(IntKind::I32), ElemType::UInt(UIntKind::U32)] {
        device.register_atomic_type_usage(Type::atomic(ty), AtomicUsage::all());
    }
    device.register_atomic_type_usage(
        Type::atomic(ElemType::Float(FloatKind::F32)),
        AtomicUsage::all(),
    );
    device.features.alignment = true;
    device.features.device_memory_scope = true;
    for plane in [Plane::Ops, Plane::Sync, Plane::NonUniformControlFlow] {
        device.features.plane.insert(plane);
    }
    Target::new(Arc::new(device), Arc::new(TargetProperties { mma: Default::default() }))
}

/// Memory of the CPU in place of that of the GPU.
#[derive(Debug)]
struct HostBlock {
    owners: Owners,
    bytes: Mutex<Vec<u8>>,
    /// Whether a kernel should have written there.
    has_results: AtomicBool,
}

impl Block for HostBlock {
    fn owners(&self) -> &Owners {
        &self.owners
    }

    fn nbytes(&self) -> usize {
        self.bytes.lock().len()
    }

    fn free(self: Arc<Self>) {}
}

struct Memory;

impl Allocator for Memory {
    fn allocate(&'static self, nbytes: usize) -> Result<DataPtr> {
        if nbytes == 0 {
            return Ok(DataPtr::null(CUDA));
        }
        // Some calls ask for more than any machine has.
        torch_check_with!(OutOfMemory, nbytes <= 1 << 30, "the stand-in has no {nbytes} bytes");
        let block = HostBlock {
            owners: Owners::default(),
            bytes: Mutex::new(vec![0; nbytes]),
            has_results: AtomicBool::new(false),
        };
        Ok(memory::own(Arc::new(block), CUDA))
    }

    fn copy_data(&self, dest: &mut DataPtr, src: &DataPtr, count: usize) -> Result<()> {
        if count == 0 { Ok(()) } else { crate::native::copy::copy_bytes(src, dest, count) }
    }
}

fn block_of(memory: &DataPtr) -> Result<&HostBlock> {
    downcast(memory::block_of(memory)?)
}

struct Recorder {
    /// The place of each kernel in [`RECORDS`] is that of its program.
    kernels: Programs<()>,
}

impl CommandStream for Recorder {
    fn can_join(&self) -> bool {
        false
    }

    fn program(&mut self, kernel: &dyn AnyKernel) -> Result<ProgramId> {
        self.kernels.get_or_compile(kernel, || {
            RECORDS.lock().push(Recorded {
                type_name: kernel.type_name(),
                value: format!("{kernel:?}"),
                kernel: Arc::from(kernel.build(&rtx_4090())),
                overlaps: BTreeSet::new(),
            });
            Ok(())
        })
    }

    fn kernel(&self, program: ProgramId) -> SharedKernel {
        self.kernels.kernel(program).clone()
    }

    fn compile_ahead(&mut self, _: SharedKernel) {
        unreachable!("no commands are joined")
    }

    fn take_compiled(&mut self) -> Option<Result<ProgramId>> {
        None
    }

    fn encode(&mut self, call: &Call) -> Result<()> {
        let [_, y, z] = call.groups;
        torch_check!(y.max(z) <= MAX_GROUPS, "CUDA cannot start {:?} groups", call.groups);
        let mut records = RECORDS.lock();
        let overlaps = &mut records[call.program.0 as usize].overlaps;
        for (written, to) in call.buffers.iter().enumerate() {
            if to.access != Access::Write {
                continue;
            }
            downcast::<HostBlock>(to.block)?.has_results.store(true, Ordering::Relaxed);
            for (other, from) in call.buffers.iter().enumerate().filter(|(i, _)| *i != written) {
                let is_same = std::ptr::addr_eq(from.block, to.block) && from.offset == to.offset;
                if is_same && HAS_RESULT.get() {
                    overlaps.insert((other, written));
                }
            }
        }
        Ok(())
    }

    fn send(&mut self) -> Result<()> {
        Ok(())
    }

    fn is_idle(&mut self) -> bool {
        false
    }

    fn finish(&mut self) {}

    fn take_error(&mut self) -> Result<()> {
        Ok(())
    }

    /// Every number of 32 bits that a kernel should have written is 1. So `nonzero` finds an element, and
    /// launches its last kernel.
    fn read(&mut self, memory: &DataPtr, offset: usize, to: &mut [u8]) -> Result<()> {
        if to.is_empty() {
            return Ok(());
        }
        let block = block_of(memory)?;
        if block.has_results.load(Ordering::Relaxed) {
            to.iter_mut().enumerate().for_each(|(i, byte)| *byte = u8::from(i % 4 == 0));
        } else {
            to.copy_from_slice(&block.bytes.lock()[offset..offset + to.len()]);
        }
        Ok(())
    }

    fn write(&mut self, memory: &DataPtr, offset: usize, from: &[u8]) -> Result<bool> {
        block_of(memory)?.bytes.lock()[offset..offset + from.len()].copy_from_slice(from);
        Ok(true)
    }

    fn unused_memory(&mut self, nbytes: usize) -> Result<DataPtr> {
        Memory.allocate(nbytes)
    }

    fn num_programs(&self) -> usize {
        self.kernels.len()
    }

    fn has_matrix_blocks(&self) -> bool {
        // CUDA has them for other types than `f32` only.
        false
    }
}

/// Makes calls and does not look at the results.
struct OnlyCalls;

impl Setting for OnlyCalls {
    fn device(&self, _: &Value) -> Device {
        CUDA
    }

    fn is_known_difference(&self, _: &str, _: &Value, _: &Value) -> bool {
        false
    }

    fn accepts(&self, call: &Value, actual: &Value, _: &Value) -> bool {
        // An error of a kernel is no difference to PyTorch.
        let message = actual["message"].as_str().unwrap_or("");
        assert!(!message.contains("CUDA cannot start"), "{call}: {message}");
        true
    }
}

fn numbers(sizes: &[i64]) -> Tensor {
    let count = sizes.iter().product::<i64>() as usize;
    Tensor::from_vec(vec![1f32; count], sizes).to(CUDA)
}

fn call_optimizers(dtype: ScalarType) -> Result<()> {
    let state = |used: bool| if used { vec![numbers(&[3]).to(dtype)] } else { vec![] };
    let flags = |bits: usize| -> [bool; 5] { std::array::from_fn(|i| bits >> i & 1 == 1) };
    for bits in 0..32 {
        let [has_decay, has_momentum, nesterov, maximize, is_first] = flags(bits);
        let (decay, momentum) = (f64::from(has_decay) * 0.1, f64::from(has_momentum) * 0.9);
        let (params, grads, buffers) = (state(true), state(true), state(has_momentum));
        let scale = is_first.then(|| numbers(&[]));
        ops::_fused_sgd_::call(
            &params,
            &grads,
            &buffers,
            decay,
            momentum,
            0.1,
            0.0,
            nesterov && has_momentum,
            maximize,
            is_first,
            scale.as_ref(),
            None,
        )?;
        let [has_decay, amsgrad, maximize, decouples, is_slow] = flags(bits);
        let update = if decouples { ops::_fused_adamw_::call } else { ops::_fused_adam_::call };
        update(
            &params,
            &grads,
            &state(true),
            &state(true),
            &state(amsgrad),
            &[Tensor::from_slice(&[1f32], [])],
            0.1,
            if is_slow { 0.9 } else { 0.1 },
            0.99,
            f64::from(has_decay) * 0.1,
            1e-8,
            amsgrad,
            maximize,
            None,
            None,
        )?;
    }
    let steps = [numbers(&[])];
    for update in [ops::_fused_adam__tensor_lr::call, ops::_fused_adamw__tensor_lr::call] {
        update(
            &state(true),
            &state(true),
            &state(true),
            &state(true),
            &[],
            &steps,
            &numbers(&[]),
            0.9,
            0.99,
            0.0,
            1e-8,
            false,
            false,
            None,
            None,
        )?;
    }
    ops::_fused_adagrad_::call(
        &state(true),
        &state(true),
        &state(true),
        &steps,
        0.1,
        0.01,
        0.0,
        1e-8,
        false,
        None,
        None,
    )?;
    ops::_fused_adagrad__tensor_lr::call(
        &state(true),
        &state(true),
        &state(true),
        &steps,
        &numbers(&[]),
        0.1,
        0.01,
        1e-8,
        true,
        None,
        None,
    )?;
    Ok(())
}

/// Calls that the two suites lack, or whose kernel depends on an earlier call.
fn call_others() -> Result<()> {
    record_complex()?;

    let key = Tensor::from_slice(&[42_u64, 0], [2]).to(CUDA);
    let split = ops::_philox_key_split::call(&key, 3)?;
    let folded = ops::_philox_key_fold_in::call(&split, 7)?;
    let row_keys = ops::unsqueeze::call(&folded, 1)?;
    for dtype in [
        ScalarType::Char,
        ScalarType::Short,
        ScalarType::UInt16,
        ScalarType::UInt32,
        ScalarType::UInt64,
        ScalarType::Float,
        ScalarType::Half,
        ScalarType::BFloat16,
        ScalarType::Double,
    ] {
        let x = ops::empty::call(&[33], Some(dtype), None, Some(CUDA), None, None)?;
        ops::random__from::call(&x, 3, Some(27), None)?;
        if dtype.is_floating_type() {
            ops::uniform_::call(&x, -1.0, 1.0, None)?;
            ops::normal_::call(&x, 0.0, 1.0, None)?;

            // Philox specializes on dtype, layout rank and distribution. Use odd
            // lengths for both a single key and one key per strided row.
            let rows = ops::empty::call(&[11, 3], Some(dtype), None, Some(CUDA), None, None)?.t();
            for (out, keys) in [(&x, &key), (&rows, &row_keys)] {
                ops::_philox_uniform_::call(out, keys, -1.0, 3.0)?;
                ops::_philox_normal_::call(out, keys, 2.0, 0.5)?;
            }
        }
    }
    let x = numbers(&[2, 3, 8, 8]);
    ops::pow::call(&numbers(&[17]).to(ScalarType::Half), 3.into())?;
    for exponent in [-2.0, 3.0] {
        ops::pow::call(&x, exponent.into())?;
    }
    ops::round_decimals::call(&x, -1)?;
    ops::gelu::call(&x, "tanh")?;
    ops::gelu_backward::call(&x, &x, "tanh")?;
    // The gradient of a maximum has a kernel of its own for indices that the pooling has just written.
    for (size, stride, padding) in [(2, 2, 0), (3, 2, 1), (3, 1, 1), (3, 3, 0)] {
        let [size, stride, padding] = [size, stride, padding].map(|number| [number; 2]);
        let (y, indices) =
            ops::max_pool2d_with_indices::call(&x, &size, &stride, &padding, &[1, 1], false)?;
        ops::max_pool2d_with_indices_backward::call(
            &y,
            &x,
            &size,
            &stride,
            &padding,
            &[1, 1],
            false,
            &indices,
        )?;
    }
    // A storage that grows is copied.
    for count in [4, 5] {
        ops::resize_::call(&numbers(&[count]), &[1000], None)?;
    }
    Ok(())
}

/// Representative double launches must succeed even if a suite records an error.
fn record_double() {
    let x = numbers(&[17, 33]).to(ScalarType::Double);
    let y = numbers(&[33, 16]).to(ScalarType::Double);
    let z = numbers(&[33, 3]).to(ScalarType::Double);
    for result in [
        ops::exp::call(&x),
        ops::gelu::call(&x, "tanh"),
        ops::add_scalar::call(&x, 1.00000000001.into(), 1.into()),
        ops::mm::call(&x, &y),
        ops::mm::call(&x, &z),
        ops::sum::call(&x, None),
        ops::mean_dim::call(&x, Some(&[0]), false, None),
        ops::zeros::call(&[2], Some(ScalarType::Double), None, Some(CUDA), None),
    ] {
        assert_eq!(result.unwrap().dtype(), ScalarType::Double);
    }
}

fn recorder_threads() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    std::env::var("CARGO_BUILD_JOBS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(cores)
        .clamp(1, cores)
}

/// All kernels that the operators launch on a GPU of NVIDIA.
fn record_all() -> Vec<Recorded> {
    start();
    let suites = ["gpu_aten_ops", "gpu_ops"].map(Suite::load);
    let cases = Mutex::new(suites.iter().flat_map(|suite| &suite.cases).collect::<Vec<_>>());
    let threads = recorder_threads();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let next = cases.lock().pop();
                    let Some(case) = next else { return };
                    HAS_RESULT.set(!["overlaps", "variants"].contains(&case.name.as_str()));
                    let mut case = on_cuda::on_cuda(case);
                    compare(&case, &OnlyCalls);
                    // The Mac suite has no doubles. Replay the same shapes on the
                    // CUDA recorder, leaving integer indices and masks alone.
                    let text = case.args["calls"].to_string();
                    if text.contains("\"float32\"") || text.contains("\"complex64\"") {
                        case.args["calls"] = serde_json::from_str(
                            &text
                                .replace("\"float32\"", "\"float64\"")
                                .replace("\"complex64\"", "\"complex128\""),
                        )
                        .unwrap();
                        compare(&case, &OnlyCalls);
                    }
                }
            });
        }
    });
    record_double();
    for dtype in [ScalarType::Float, ScalarType::Double, ScalarType::Half, ScalarType::BFloat16] {
        call_optimizers(dtype).unwrap();
    }
    call_others().unwrap();
    RECORDS.lock().clone()
}

/// What the files of the kernels define: each type of a kernel, and each operation of elementwise ones. For an
/// enumeration, there is a pair for each variant.
fn defined_kernels() -> BTreeSet<(String, Option<String>)> {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/native");
    let mut kernels = BTreeSet::new();
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        // The folder `registration` only connects kernels with operators.
        if path.is_dir() {
            continue;
        }
        let text = std::fs::read_to_string(path).unwrap();
        // The names at the beginning of the lines between two braces.
        let variants = |start: &str| -> Vec<String> {
            let Some((_, block)) = text.split_once(start) else { return Vec::new() };
            let lines = block.split("\n}\n").next().unwrap().lines();
            let names = lines.filter_map(|line| line.strip_prefix("    "));
            let names = names.filter(|line| line.starts_with(char::is_uppercase));
            let end = |c: char| !c.is_alphanumeric();
            names.map(|line| line.split(end).next().unwrap().to_owned()).collect()
        };
        for line in text.lines() {
            for start in ["impl Kernel for ", "impl Operation for "] {
                let name = line.strip_prefix(start).and_then(|rest| rest.strip_suffix(" {"));
                let Some(name) = name else { continue };
                let variants = variants(&format!("\nenum {name} {{\n"));
                if variants.is_empty() {
                    kernels.insert((name.to_owned(), None));
                }
                kernels
                    .extend(variants.into_iter().map(|variant| (name.to_owned(), Some(variant))));
            }
        }
        // `operations! { Name { Cos => cos(x), … } }` defines an enumeration.
        for block in text.split("\noperations! {\n").skip(1) {
            let lines = block.split("\n}\n").next().unwrap().lines().map(str::trim);
            let mut name = "";
            for line in lines {
                if let Some(start) = line.strip_suffix(" {") {
                    name = start;
                } else if let Some((variant, _)) = line.split_once(" => ") {
                    kernels.insert((name.to_owned(), Some(variant.to_owned())));
                }
            }
        }
    }
    kernels
}

/// The kernels that `cuda` never uses: those for blocks of `f32`, which GPUs of NVIDIA do not multiply, what
/// prepares tensors for them, and joined commands.
const NOT_ON_CUDA: &[&str] = &[
    "Attention",
    // Metal saves a buffer for log sigmoid. CUDA recomputes the derivative.
    "LogSigmoid",
    "Activation::LogSigmoidBackward",
    // Only Metal uses this truncation for signed 64-bit integers.
    "IntBinary::DivTrunc",
    // Metal defines Boolean shifts and remainders. CUDA rejects them.
    "Bits::BoolLeft",
    "IntBinary::BoolRemainder",
    // Device-specific rounding, signed zero, and integer division by zero.
    "IntBinary::MetalFloor",
    "IntBinary::MetalLongFloor",
    "IntBinary::MetalTrunc",
    "RealBinary::MetalFloor",
    "RealBinary::MetalRemainder",
    "Real::MetalLogit",
    "CorrelatePoints",
    "CorrelateSmallTiles",
    // The separable filter handles Lanczos and non-nearest byte input on Metal.
    // CUDA rejects both at dispatch, as in PyTorch 2.12.1.
    "FilterAxis",
    "FinishWeight",
    "GradTile",
    "JoinedLoops",
    "MultiplyPoints",
    "Nll::CrossEntropy",
    "Pack",
    "Prepare",
    // Only Metal uses the input dtype for these intermediate roundings.
    "ReducedGelu",
    "ReducedLerp",
    "Scaled",
    "SmallTiles",
    "Tile",
    "TransformTiles",
    "TransformWeight",
];

/// Whether a word is in a text, and not only as a part of a longer one.
fn has_word(text: &str, word: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric() && c != '_').any(|other| other == word)
}

/// Checks that the calls have reached every kernel.
fn check_is_complete(records: &[Recorded]) {
    let is_there = |(name, variant): &(String, Option<String>)| {
        let is_variant = |record: &Recorded| {
            variant.as_ref().is_none_or(|variant| has_word(&record.value, variant))
        };
        records.iter().any(|record| has_word(record.type_name, name) && is_variant(record))
    };
    let defined = defined_kernels();
    assert!(defined.len() > 100, "{defined:?}");
    let missing: BTreeSet<String> = defined
        .iter()
        .filter(|kernel| !is_there(kernel))
        .map(|(name, variant)| match variant {
            Some(variant) if name != "Attention" => format!("{name}::{variant}"),
            _ => name.clone(),
        })
        .collect();
    assert_eq!(missing, NOT_ON_CUDA.iter().map(|name| (*name).to_owned()).collect());
}

/// This makes 50,000 calls with all cores, next to which the tests of `mps` would be slow.
#[test]
#[cfg_attr(not(feature = "cuda"), ignore = "the job `cuda` on GitHub runs it")]
fn the_calls_reach_every_kernel() {
    let records = record_all();
    println!("{} kernels", records.len());
    check_is_complete(&records);
    for record in &records {
        // CubeCL refuses what the device cannot do.
        if let Err(error) = cubecl::define_kernel(&*record.kernel) {
            panic!("{}: {error}", record.value);
        }
    }
}

#[test]
fn many_groups_become_several_commands() {
    start();
    let many = i64::from(MAX_GROUPS) + 10;
    ops::bmm::call(&numbers(&[many, 2, 3]), &numbers(&[many, 3, 2])).unwrap();
    // More images times channels.
    let (x, weight) = (numbers(&[many / 8 + 1, 4, 3, 3]), numbers(&[8, 4, 2, 2]));
    let y = ops::conv2d::call(&x, &weight, None, &[1, 1], &[0, 0], &[1, 1], 1).unwrap();
    assert!(y.numel() / 4 > many);
}

/// The CUDA recorder must reach the double kernels without constructing a Metal program.
#[test]
fn double_tensors_and_results_keep_their_type() {
    start();
    record_double();
}

/// Record launches even when the reference CPU lacks a half-complex kernel.
fn record_complex() -> Result<()> {
    let index = numbers(&[512]).to(ScalarType::Long);
    for dtype in [ScalarType::ComplexHalf, ScalarType::ComplexFloat, ScalarType::ComplexDouble] {
        let component = numbers(&[512]).to(dtype.to_real_value_type());
        let x = ops::complex::call(&component, &component)?;
        let y = if dtype == ScalarType::ComplexHalf {
            // The CUDA dispatch tables exclude complex half for these operators.
            assert!(ops::polar::call(&component, &component).is_err());
            assert!(ops::log1p::call(&x).is_err());
            assert!(ops::reciprocal::call(&x).is_err());
            assert!(ops::mean_dim::call(&x, Some(&[0]), false, None).is_err());
            assert!(ops::dot::call(&x, &x).is_err());
            ops::clone::call(&x, None)?
        } else {
            ops::polar::call(&component, &component)?
        };
        let mask = ops::eq::call(&x, &y)?;
        ops::clone::call(&ops::_neg_view::call(&ops::conj::call(&x)?)?, None)?;
        ops::masked_fill__scalar::call(&x, &mask, 1.into())?;
        ops::add::call(&x, &y, 0.5.into())?;
        ops::lerp_scalar::call(&x, &y, 0.25.into())?;
        if dtype == ScalarType::ComplexHalf {
            assert!(ops::addcmul::call(&x, &x, &y, 0.5.into()).is_err());
            assert!(ops::addcdiv::call(&x, &x, &y, 0.5.into()).is_err());
        } else {
            ops::addcmul::call(&x, &x, &y, 0.5.into())?;
            ops::addcdiv::call(&x, &x, &y, 0.5.into())?;
        }
        ops::pow_tensor_tensor::call(&x, &y)?;
        ops::sigmoid_backward::call(&x, &y)?;
        ops::tanh_backward::call(&x, &y)?;
        ops::scatter::call(&x, 0, &index, &y)?;
        // ScatterGatherKernel.cu includes complex types for assignment, but
        // dispatches multiplication with AT_DISPATCH_ALL_TYPES_AND2(Half, BFloat16).
        let product = ops::scatter_with_reduce::call(&x, 0, &index, &y, "multiply");
        assert_eq!(product.unwrap_err().kind(), torch2rust_c10::ErrorKind::NotImplemented);
        ops::index_add::call(&x, 0, &index, &y, 1.into())?;
        ops::prod::call(&x, None)?;
        if dtype != ScalarType::ComplexHalf {
            ops::mean_dim::call(&x, Some(&[0]), false, None)?;
            ops::reciprocal::call(&x)?;
            ops::silu::call(&x)?;
            ops::log1p::call(&x)?;
            let matrix = ops::view::call(&x, &[16, 32])?;
            ops::mm::call(&matrix, &matrix.t())?;
        }
    }
    Ok(())
}

#[test]
fn complex_launches_reach_the_recorder() {
    start();
    record_complex().unwrap();
}

#[test]
fn integer_mean_validates_the_output_before_filling_it() {
    start();
    let x = numbers(&[2, 3]);
    let out = numbers(&[1]).to(ScalarType::Int);
    let expanded = ops::expand::call(&out, &[2], false).unwrap();
    let mean = |input: &Tensor, result: &Tensor| {
        ops::mean_out::call(input, Some(&[1]), false, None, result)
    };
    assert!(mean(&x, &expanded).is_err());
    let cpu = Tensor::from_slice(&[1f32; 6], [2, 3]);
    let result = numbers(&[2]).to(ScalarType::Int);
    assert!(mean(&cpu, &result).is_err());
    mean(&x, &result).unwrap();
}

#[test]
fn masked_reduced_attention_uses_the_efficient_layout() {
    start();
    for dtype in [ScalarType::Half, ScalarType::BFloat16] {
        let x = numbers(&[2, 3, 4, 16]).to(dtype);
        let mask = numbers(&[4, 4]).to(dtype);
        let attention = |mask: Option<&Tensor>, p| {
            ops::scaled_dot_product_attention::call(&x, &x, &x, mask, p, false, None, false)
        };
        let output = attention(Some(&mask), 0.0).unwrap();
        assert!(output.transpose(1, 2).is_contiguous(torch2rust_c10::MemoryFormat::Contiguous));
        for p in [1.0, 1.25] {
            let error = attention(None, p).unwrap_err();
            assert!(error.message().contains("p_dropout"), "{error}");
        }
    }
}

// Both dropout cases draw from the device's default generator.
static ATTENTION_RNG: Mutex<()> = Mutex::new(());

#[test]
fn flash_attention_preserves_query_layout_with_dropout() {
    let _turn = ATTENTION_RNG.lock();
    start();
    for dtype in [ScalarType::Half, ScalarType::BFloat16] {
        let q = numbers(&[2, 3, 4, 16]).to(dtype);
        for x in [q.shallow_clone(), q.transpose(1, 2)] {
            let y =
                ops::scaled_dot_product_attention::call(&x, &x, &x, None, 0.25, false, None, false)
                    .unwrap();
            assert_eq!(y.strides(), x.strides());
        }
    }
}

#[test]
fn flash_attention_checks_dropout_for_padded_heads() {
    start();
    for dtype in [ScalarType::Half, ScalarType::BFloat16] {
        let x = numbers(&[2, 3, 4, 13]).to(dtype);
        let attention =
            |p| ops::scaled_dot_product_attention::call(&x, &x, &x, None, p, false, None, false);
        assert!(attention(1.0).unwrap_err().message().contains("p_dropout"));
        let padded = numbers(&[2, 3, 4, 16]);
        let y = attention(0.0).unwrap();
        assert_eq!(y.sizes(), x.sizes());
        assert_eq!(y.strides(), padded.strides());
    }
}

#[test]
fn efficient_attention_treats_nan_dropout_as_nonzero() {
    let _turn = ATTENTION_RNG.lock();
    start();
    for dtype in [ScalarType::Half, ScalarType::BFloat16, ScalarType::Float] {
        let x = numbers(&[2, 3, 4, 16]).to(dtype);
        let mask = numbers(&[4, 4]).to(dtype);
        let bias = dtype.is_reduced_floating_type().then_some(&mask);
        let y =
            ops::scaled_dot_product_attention::call(&x, &x, &x, bias, f64::NAN, false, None, false)
                .unwrap();
        assert!(y.transpose(1, 2).is_contiguous(torch2rust_c10::MemoryFormat::Contiguous));
    }
}

#[test]
fn direct_efficient_attention_transposes_unmasked_reduced_outputs() {
    start();
    for dtype in [ScalarType::Half, ScalarType::BFloat16] {
        let x = numbers(&[2, 3, 4, 16]).to(dtype);
        let y = ops::_scaled_dot_product_efficient_attention::call(
            &x, &x, &x, None, false, 0.0, false, None,
        )
        .unwrap()
        .0;
        assert!(y.transpose(1, 2).is_contiguous(torch2rust_c10::MemoryFormat::Contiguous));
    }
}
