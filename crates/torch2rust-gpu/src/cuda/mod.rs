// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/cuda/__init__.py (missing: external streams, ipc_collect, the queries of nvidia-smi)
//   ported  torch/cuda/random.py
//   partial torch/cuda/memory.py (missing: complete allocator statistics, snapshots, the pinned memory of the host)

//! GPUs of NVIDIA (`torch.cuda`), an experiment.
//!
//! **Only part of the suite has run on hardware**, so results can be wrong. The kernels are those of `mps`, and
//! CubeCL compiles them for CUDA. They were checked on the GPU of a Mac, also through the same command stream,
//! and a test translates each of them to PTX, the assembly language of NVIDIA. That says nothing about their
//! results there.
//!
//! # Switching it on
//!
//! It takes two steps, so that `if is_available() { "cuda" } else { "cpu" }` never chooses untested code
//! without your knowledge:
//!
//! 1. The feature `cuda` compiles it in: `torch2rust = { version = "…", features = ["cuda"] }`.
//! 2. The program switches it on: with the environment variable `TORCH2RUST_EXPERIMENTAL_CUDA=1`, or with
//!    [`enable_experimental`]. Any crate of a program can turn on a feature, but this is up to you.
//!
//! Until then, [`is_available`] is `false`, and moving a tensor to `cuda` is an error of the kind
//! [`Assertion`](torch2rust_c10::ErrorKind::Assertion) that says what is missing. The switch works at any
//! time and from any thread, also after `is_available` was asked. Nothing switches the device off again. Of
//! the variable, only the value 1 counts; 0, an empty one and none are the same. The first use of the device
//! prints a warning.
//!
//! # What it needs
//!
//! - The driver of NVIDIA. Without one, or without a GPU, `is_available` is `false`.
//! - The CUDA Toolkit. Its file `nvvm/libdevice/libdevice.10.bc` has the functions `exp`, `log`, `sin`,
//!   `cos`, `tanh` and `pow`, which most networks need: `softmax`, `cross_entropy`, `gelu`, `sigmoid` and
//!   `randn` are made of them. Without the file, such an operator is an error of the kind `Runtime`. CubeCL
//!   looks for it in the folder that the environment variable `CUDA_PATH` names, or else in
//!   `/usr/local/cuda`, `/opt/cuda`, `/usr/lib/cuda` and `/usr`.
//! - To compile the program, a connection to the internet: a dependency downloads LLVM. If `nvcc` is in the
//!   `PATH`, its version has to be one from 11.4 to 13.4. It was compiled on Linux with x86-64 only.
//!
//! # What differs from PyTorch
//!
//! - Device indices follow the order the driver exposes through `CUDA_VISIBLE_DEVICES`.
//! - CUDA has double precision. Half precision reductions accumulate in float32.
//! - Random numbers have the distributions of PyTorch but not its values.
//! - One tensor can have a quarter of the memory of the GPU at most.
//! - Nothing here uses the special units for matrices of these GPUs, and commands are not joined as they are
//!   on `mps`. So expect it to be slower than PyTorch.
//! - An error on the GPU is reported when the program reads a result that depends on it. An index outside a
//!   tensor is reported by whatever waits next, as on `mps`.
//!
//! # Trying it
//!
//! Every report helps, also of what works: <https://github.com/contiloop/torch2rust/issues>. In a copy of
//! the repository, this compares more than 40,000 calls on the GPU with PyTorch:
//!
//! ```text
//! cargo xtask setup
//! uv sync --locked --project tests/nvidia
//! TORCH2RUST_EXPERIMENTAL_CUDA=1 cargo test -p torch2rust-gpu --features cuda --test ops --test special_values
//! ```

#[cfg_attr(feature = "cuda", path = "CUDAFunctions.rs")]
#[cfg_attr(not(feature = "cuda"), path = "missing.rs")]
mod device;

use crate::stream::Gpu;
#[cfg(feature = "cuda")]
pub(crate) use device::ALLOCATOR;
use device::CudaDevice;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Once, OnceLock};
use torch2rust_aten::{Backend as _, Generator, Tensor};
use torch2rust_c10::{Device, DeviceType, Result, torch_check, torch_check_with};

/// The device `cuda`.
pub const CUDA: Device = Device::new(DeviceType::CUDA, 0);

/// The environment variable that switches the device on.
const SWITCH: &str = "TORCH2RUST_EXPERIMENTAL_CUDA";

// Everything that this module knows about the program is here.

/// Whether the program has switched the device on. It never becomes false again.
static IS_ENABLED: AtomicBool = AtomicBool::new(false);
/// Whether the driver has a GPU. It is asked once, after the device was switched on.
static DRIVER: OnceLock<Result<usize>> = OnceLock::new();
pub(crate) const MAX_DEVICES: usize = i8::MAX as usize + 1;
static DEVICES: [OnceLock<Result<CudaDevice>>; MAX_DEVICES] =
    [const { OnceLock::new() }; MAX_DEVICES];

thread_local! {
    static CURRENT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn indexed(index: usize) -> Device {
    Device::new(DeviceType::CUDA, index as i8)
}

pub(crate) fn current() -> Device {
    indexed(CURRENT.get())
}

pub(crate) fn allocator(device: Device) -> Result<&'static dyn torch2rust_c10::Allocator> {
    #[cfg(feature = "cuda")]
    if device.index() > 0 {
        let index = device.index() as usize;
        check_index(index)?;
        return Ok(device::allocator(index));
    }
    torch2rust_c10::get_allocator(device.device_type())
}

/// Switches the device on, like the environment variable `TORCH2RUST_EXPERIMENTAL_CUDA=1`. See the
/// [module](self) for what that means. Further calls do nothing.
///
/// This succeeds without a GPU as well; [`is_available`] tells whether there is one.
///
/// # Panics
///
/// If torch2rust was compiled without the feature `cuda`.
#[track_caller]
pub fn enable_experimental() {
    try_enable_experimental().unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`enable_experimental`], but returns the error: `Assertion` without the feature `cuda`.
pub fn try_enable_experimental() -> Result<()> {
    check_is_compiled()?;
    IS_ENABLED.store(true, Ordering::Relaxed);
    Ok(())
}

fn check_is_compiled() -> Result<()> {
    torch_check_with!(
        Assertion,
        cfg!(feature = "cuda"),
        "Torch not compiled with CUDA enabled. It is an experiment, for which torch2rust has to be \
         compiled with its Cargo feature `cuda`."
    );
    Ok(())
}

fn is_enabled() -> bool {
    if IS_ENABLED.load(Ordering::Relaxed) {
        return true;
    }
    // It is read again until it switches the device on, so that nobody has to set it before some first call.
    let is_on = std::env::var_os(SWITCH).is_some_and(|value| is_one(&value));
    if is_on {
        IS_ENABLED.store(true, Ordering::Relaxed);
    }
    is_on
}

/// `c10::utils::check_env`.
fn is_one(value: &OsStr) -> bool {
    static WARNING: Once = Once::new();
    if !["", "0", "1"].iter().any(|known| value == *known) {
        WARNING.call_once(|| {
            eprintln!(
                "warning: Ignoring invalid value for boolean flag {SWITCH}: {}. Valid values are 0 or 1.",
                value.display()
            );
        });
    }
    value == "1"
}

/// Fails unless the device can be used, and says why not.
pub(crate) fn check() -> Result<()> {
    #[cfg(test)]
    if crate::recorder::gpu().is_some() {
        return Ok(());
    }
    check_is_compiled()?;
    torch_check_with!(
        Assertion,
        is_enabled(),
        "the device 'cuda' of torch2rust is an experiment with limited hardware testing, so it is \
         switched off. To try it, set the environment variable {SWITCH}=1, or call enable_experimental() of \
         the module cuda."
    );
    crate::refuse_copies(DeviceType::CUDA)?;
    DRIVER.get_or_init(device::check_driver).clone().map(drop)
}

/// The GPU, for everything that uses it. The first call starts it and prints the warning.
fn device_at(index: usize) -> Result<&'static CudaDevice> {
    check_index(index)?;
    let start = || {
        let device = device::start(index)?;
        eprintln!(
            "warning: The device 'cuda' of torch2rust is an experiment. Its hardware tests are incomplete on NVIDIA \
             GPUs, so results can be wrong. Please report what you find: {}/issues",
            env!("CARGO_PKG_REPOSITORY")
        );
        Ok(device)
    };
    DEVICES[index].get_or_init(start).as_ref().map_err(Clone::clone)
}

/// The GPU if something has used it.
fn started_device() -> Option<&'static CudaDevice> {
    DEVICES[CURRENT.get()].get()?.as_ref().ok()
}

pub(crate) fn gpu(device: Device) -> Result<&'static Gpu> {
    #[cfg(test)]
    if let Some(gpu) = crate::recorder::gpu() {
        return Ok(gpu);
    }
    let index = if device.has_index() { device.index() as usize } else { CURRENT.get() };
    Ok(device_at(index)?.gpu())
}

/// Whether the device can be used (`torch.cuda.is_available`): it is compiled in and switched on, and there
/// is a GPU with a driver. Asking does not use the GPU.
pub fn is_available() -> bool {
    check().is_ok()
}

/// The number of GPUs visible to the driver (`torch.cuda.device_count`).
pub fn device_count() -> usize {
    if !is_available() {
        return 0;
    }
    #[cfg(test)]
    if crate::recorder::gpu().is_some() {
        return 1;
    }
    DRIVER.get().and_then(|r| r.as_ref().ok()).copied().unwrap_or_default().min(MAX_DEVICES)
}

/// Starts the GPU, which otherwise happens at its first use (`torch.cuda.init`).
#[track_caller]
pub fn init() {
    try_init().unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`init`], but returns the error.
pub fn try_init() -> Result<()> {
    device_at(CURRENT.get()).map(|_| ())
}

/// Whether the program has used the GPU (`torch.cuda.is_initialized`).
pub fn is_initialized() -> bool {
    DEVICES.iter().any(|slot| matches!(slot.get(), Some(Ok(_))))
}

/// The number of the GPU that `cuda` stands for (`torch.cuda.current_device`).
#[track_caller]
pub fn current_device() -> usize {
    try_current_device().unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`current_device`], but returns the error if there is no GPU.
pub fn try_current_device() -> Result<usize> {
    check().map(|()| CURRENT.get())
}

/// Chooses the GPU that `cuda` stands for (`torch.cuda.set_device`).
#[track_caller]
pub fn set_device(device: usize) {
    try_set_device(device).unwrap_or_else(|error| panic!("{error}"));
}

fn check_index(index: usize) -> Result<()> {
    check()?;
    torch_check!(index < device_count(), "CUDA error: invalid device ordinal {index}");
    Ok(())
}

/// Like [`set_device`], with an error for an ordinal outside the visible devices.
pub fn try_set_device(device: usize) -> Result<()> {
    check_index(device)?;
    CURRENT.set(device);
    Ok(())
}

/// The name of the GPU, such as `NVIDIA GeForce RTX 4090` (`torch.cuda.get_device_name`).
#[track_caller]
pub fn get_device_name() -> String {
    try_get_device_name().unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`get_device_name`], but returns the error.
pub fn try_get_device_name() -> Result<String> {
    check()?;
    device::name(CURRENT.get())
}

/// Waits until the GPU has finished all commands (`torch.cuda.synchronize`). It reports an index outside a
/// tensor, like [`crate::mps::synchronize`], and a fault of the GPU.
#[track_caller]
pub fn synchronize() {
    try_synchronize().unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`synchronize`], but returns the error.
pub fn try_synchronize() -> Result<()> {
    gpu(current())?.lock().synchronize()
}

/// Gives memory that no tensor uses back to the system (`torch.cuda.empty_cache`). CubeCL may keep some
/// of it.
pub fn empty_cache() {
    if let Some(device) = started_device() {
        device.empty_cache();
    }
}

/// The bytes that tensors use now (`torch.cuda.memory_allocated`).
pub fn memory_allocated() -> usize {
    started_device().map_or(0, CudaDevice::allocated_memory)
}

/// The most bytes that tensors have used at the same time, since the start of the program or the last
/// [`reset_peak_memory_stats`] (`torch.cuda.max_memory_allocated`).
pub fn max_memory_allocated() -> usize {
    started_device().map_or(0, CudaDevice::max_allocated_memory)
}

/// Lets [`max_memory_allocated`] start again from what tensors use now (`torch.cuda.reset_peak_memory_stats`).
pub fn reset_peak_memory_stats() {
    if let Some(device) = started_device() {
        device.reset_max_allocated_memory();
    }
}

/// The bytes that were taken from the system (`torch.cuda.memory_reserved`).
pub fn memory_reserved() -> usize {
    started_device().map_or(0, CudaDevice::reserved_memory)
}

/// The generator of the device. It is there without a GPU too, so that a seed holds for later.
fn generator() -> Result<Generator> {
    crate::CUDA.default_generator(current())
}

/// Sets the seed for the random numbers of the GPU (`torch.cuda.manual_seed`). Without a GPU, this does
/// nothing that a program could notice.
pub fn manual_seed(seed: u64) {
    if let Ok(generator) = generator() {
        generator.manual_seed(seed);
    }
}

/// [`manual_seed`] for all visible GPUs (`torch.cuda.manual_seed_all`).
pub fn manual_seed_all(seed: u64) {
    for index in 0..device_count().max(1) {
        if let Ok(generator) = crate::CUDA.default_generator(indexed(index)) {
            generator.manual_seed(seed);
        }
    }
}

/// Sets the seed to a random number (`torch.cuda.seed`).
pub fn seed() {
    if let Ok(generator) = generator() {
        generator.seed();
    }
}

/// [`seed`] for all GPUs (`torch.cuda.seed_all`).
pub fn seed_all() {
    if let Ok(generator) = generator() {
        manual_seed_all(generator.seed());
    }
}

/// The seed with which the random numbers of the GPU started (`torch.cuda.initial_seed`).
#[track_caller]
pub fn initial_seed() -> u64 {
    try_initial_seed().unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`initial_seed`], but returns the error if there is no GPU.
pub fn try_initial_seed() -> Result<u64> {
    check()?;
    Ok(generator()?.initial_seed())
}

/// The state of the random numbers as a tensor of bytes (`torch.cuda.get_rng_state`).
#[track_caller]
pub fn get_rng_state() -> Tensor {
    try_get_rng_state().unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`get_rng_state`], but returns the error.
pub fn try_get_rng_state() -> Result<Tensor> {
    check()?;
    generator()?.try_get_state()
}

/// Goes back to a state from [`get_rng_state`] (`torch.cuda.set_rng_state`).
#[track_caller]
pub fn set_rng_state(new_state: &Tensor) {
    try_set_rng_state(new_state).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`set_rng_state`], but returns the error for a tensor that is no state.
pub fn try_set_rng_state(new_state: &Tensor) -> Result<()> {
    generator()?.try_set_state(new_state)
}

/// The generator states in visible device order.
pub fn get_rng_state_all() -> Vec<Tensor> {
    try_get_rng_state_all().unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_get_rng_state_all() -> Result<Vec<Tensor>> {
    (0..device_count())
        .map(|index| crate::CUDA.default_generator(indexed(index))?.try_get_state())
        .collect()
}

/// Restores states in visible device order without changing the current device.
pub fn set_rng_state_all(states: &[Tensor]) {
    try_set_rng_state_all(states).unwrap_or_else(|error| panic!("{error}"));
}

pub fn try_set_rng_state_all(states: &[Tensor]) -> Result<()> {
    for (index, state) in states.iter().enumerate() {
        check_index(index)?;
        crate::CUDA.default_generator(indexed(index))?.try_set_state(state)?;
    }
    Ok(())
}

/// Information reported by the NVIDIA driver for the selected visible device.
#[derive(Debug, Clone)]
pub struct DeviceProperties {
    pub name: String,
    pub major: i32,
    pub minor: i32,
    pub multi_processor_count: i32,
    pub total_memory: usize,
}

pub fn get_device_properties() -> DeviceProperties {
    try_get_device_properties().unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_get_device_properties() -> Result<DeviceProperties> {
    device::properties(try_current_device()?)
}

pub fn get_device_capability() -> (i32, i32) {
    try_get_device_capability().unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_get_device_capability() -> Result<(i32, i32)> {
    let properties = try_get_device_properties()?;
    Ok((properties.major, properties.minor))
}

pub fn is_bf16_supported(including_emulation: bool) -> bool {
    try_get_device_capability().is_ok_and(|(major, _)| major >= 8 || including_emulation)
}

pub fn is_tf32_supported() -> bool {
    is_bf16_supported(false)
}

/// Free and total bytes in the current driver's context.
pub fn mem_get_info() -> (usize, usize) {
    try_mem_get_info().unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_mem_get_info() -> Result<(usize, usize)> {
    try_init()?;
    device::memory_info(CURRENT.get())
}

static FRACTIONS: [std::sync::atomic::AtomicU64; MAX_DEVICES] =
    [const { std::sync::atomic::AtomicU64::new(1.0f64.to_bits()) }; MAX_DEVICES];

pub fn get_per_process_memory_fraction() -> f64 {
    f64::from_bits(FRACTIONS[CURRENT.get()].load(Ordering::Relaxed))
}

pub fn set_per_process_memory_fraction(fraction: f64) {
    try_set_per_process_memory_fraction(fraction).unwrap_or_else(|error| panic!("{error}"));
}

pub fn try_set_per_process_memory_fraction(fraction: f64) -> Result<()> {
    torch2rust_c10::torch_check_value!(
        (0.0..=1.0).contains(&fraction),
        "Invalid fraction value: {fraction}. Allowed range: 0~1"
    );
    let total = try_get_device_properties()?.total_memory;
    let index = CURRENT.get();
    device_at(index)?.set_limit((fraction * total as f64) as usize);
    FRACTIONS[index].store(fraction.to_bits(), Ordering::Relaxed);
    Ok(())
}

/// Figures the CubeCL allocator can report for the current device.
pub fn memory_stats() -> std::collections::BTreeMap<&'static str, usize> {
    let Some(device) = started_device() else { return Default::default() };
    let (allocated, freed) = device.allocated_totals();
    std::collections::BTreeMap::from([
        ("allocated_bytes.all.allocated", allocated),
        ("allocated_bytes.all.freed", freed),
        ("allocated_bytes.all.current", memory_allocated()),
        ("allocated_bytes.all.peak", max_memory_allocated()),
        ("reserved_bytes.all.current", memory_reserved()),
    ])
}

pub fn reset_accumulated_memory_stats() {
    if let Some(device) = started_device() {
        device.reset_totals();
    }
}

pub fn memory_summary() -> String {
    format!(
        "CUDA device {}\nAllocated: {} bytes\nPeak allocated: {} bytes\nReserved: {} bytes",
        CURRENT.get(),
        memory_allocated(),
        max_memory_allocated(),
        memory_reserved()
    )
}

/// A logical stream on a visible GPU. Streams on the same GPU share its single
/// ordered queue. Waiting may therefore wait for other streams as well.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Stream {
    device: Device,
    id: u64,
}

pub type Event = crate::event::Event;

thread_local! {
    static STREAMS: std::cell::Cell<[u64; MAX_DEVICES]> = const { std::cell::Cell::new([0; MAX_DEVICES]) };
}

impl Default for Stream {
    fn default() -> Self {
        default_stream()
    }
}

impl Stream {
    pub fn new() -> Self {
        Self::try_new().unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_new() -> Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        try_init()?;
        Ok(Self { device: current(), id: NEXT.fetch_add(1, Ordering::Relaxed) })
    }

    pub fn device(self) -> Device {
        self.device
    }
    pub fn id(self) -> u64 {
        self.id
    }

    pub fn try_synchronize(self) -> Result<()> {
        crate::stream::queue(self.device)?.synchronize()
    }

    pub fn synchronize(self) {
        self.try_synchronize().unwrap_or_else(|error| panic!("{error}"));
    }

    /// The runtime has no nonblocking poll. A successful query waits for the queue.
    pub fn try_query(self) -> Result<bool> {
        self.try_synchronize().map(|()| true)
    }

    pub fn query(self) -> bool {
        self.try_query().unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_record_event(self, event: &mut Event) -> Result<()> {
        event.try_record(self.device)
    }

    pub fn record_event(self, event: &mut Event) {
        self.try_record_event(event).unwrap_or_else(|error| panic!("{error}"));
    }

    pub fn wait_event(self, event: &Event) {
        event.wait();
    }

    pub fn try_wait_stream(self, other: Self) -> Result<()> {
        if self.device == other.device { Ok(()) } else { other.try_synchronize() }
    }

    pub fn wait_stream(self, other: Self) {
        self.try_wait_stream(other).unwrap_or_else(|error| panic!("{error}"));
    }
}

pub fn try_current_stream() -> Result<Stream> {
    let index = try_current_device()?;
    Ok(Stream { device: indexed(index), id: STREAMS.get()[index] })
}

pub fn current_stream() -> Stream {
    try_current_stream().unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_default_stream() -> Result<Stream> {
    Ok(Stream { device: indexed(try_current_device()?), id: 0 })
}

pub fn default_stream() -> Stream {
    try_default_stream().unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_set_stream(stream: Stream) -> Result<()> {
    let index = stream.device.index() as usize;
    try_set_device(index)?;
    let mut ids = STREAMS.get();
    ids[index] = stream.id;
    STREAMS.set(ids);
    Ok(())
}

pub fn set_stream(stream: Stream) {
    try_set_stream(stream).unwrap_or_else(|error| panic!("{error}"));
}

/// CUDA draws use the grid of the input's device, independently of the current device.
pub(crate) fn random_grid_threads(device: Device, count: u32) -> Result<u32> {
    if count <= 256 {
        return Ok(256);
    }
    #[cfg(test)]
    if crate::recorder::gpu().is_some() {
        return Ok(128 * 1536);
    }
    #[cfg(feature = "cuda")]
    {
        let index = if device.has_index() { device.index() as usize } else { CURRENT.get() };
        device::random_grid_threads(index)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        check()?;
        unreachable!()
    }
}
