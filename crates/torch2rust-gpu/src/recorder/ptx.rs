// SPDX-License-Identifier: BSD-3-Clause

//! Translates the kernels to PTX, the assembly language of NVIDIA, with the compiler that CubeCL has for it.
//!
//! The driver would translate PTX to the code of a GPU. That step needs one, and so nothing here shows that
//! a kernel computes the right thing.

use super::{Recorded, record_all};
use crate::cubecl_stream::describe_failure;
use cubecl::Compiler;
use cubecl::cuda::{CudaCompilationOptions, CudaCompiler, CudaRepresentation};
use cubecl::ir::attributes::BufferIOAttr;
use cubecl::ir::nvidia::SmArch;
use cubecl_llvm::nvptx::ptx_version::PtxVersion;
use llvm_sys::bit_writer::LLVMWriteBitcodeToFile;
use llvm_sys::core::{
    LLVMContextCreate, LLVMContextDispose, LLVMDisposeModule, LLVMModuleCreateWithNameInContext,
    LLVMSetTarget,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use torch2rust_c10::ErrorKind;

/// A kind of GPU: its compute capability, and the newest version of CUDA that its driver knows.
struct Model {
    name: &'static str,
    capability: u32,
    driver: i32,
}

/// From Volta on, the numbers of a kernel are passed in another way, and the threads of a plane may run apart.
/// So there is one from before.
const MODELS: [Model; 3] = [
    Model { name: "GeForce RTX 5090", capability: 120, driver: 12_080 },
    Model { name: "GeForce RTX 4090", capability: 89, driver: 12_080 },
    Model { name: "GeForce GTX 1080", capability: 61, driver: 12_020 },
];

impl Model {
    /// The options that `cubecl-cuda` would choose.
    fn options(&self) -> CudaCompilationOptions {
        let mut options = CudaCompilationOptions {
            arch: Some(SmArch::new(self.capability, self.capability >= 70)),
            ptx_version: PtxVersion::for_driver(self.driver),
            ..Default::default()
        };
        options.cpp.supports_features.grid_constants = self.capability >= 70;
        options
    }
}

/// The result for one kernel.
struct Code {
    definition_time: Duration,
    compilation_time: Duration,
    ptx: String,
    entry: String,
    io: Vec<BufferIOAttr>,
    shared_nbytes: usize,
}

fn compile(record: &Recorded, model: &Model) -> Result<Code, String> {
    let start = Instant::now();
    let definition = cubecl::define_kernel(&*record.kernel).map_err(|error| error.to_string())?;
    let definition_time = start.elapsed();
    let start = Instant::now();
    let code = CudaCompiler::default()
        .compile(definition, &model.options())
        .map_err(|error| error.to_string())?;
    let compilation_time = start.elapsed();
    let CudaRepresentation::Llvm(module) = code else {
        return Err("CubeCL does not use LLVM".to_owned());
    };
    // SAFETY: CubeCL ends the text with a zero, as the driver wants it.
    let ptx = unsafe { CStr::from_ptr(module.ptx.as_ptr()) }.to_string_lossy().into_owned();
    Ok(Code {
        definition_time,
        compilation_time,
        ptx,
        entry: module.entrypoint,
        io: module.io,
        shared_nbytes: module.shared_memory_size,
    })
}

/// The functions that the code calls without having them.
fn missing_functions(ptx: &str) -> BTreeSet<String> {
    // Such as `.extern .func  (.param .b32 func_retval0) __nv_expf` and the arguments in further lines.
    let declarations = ptx.split(".extern .func").skip(1);
    let names = declarations.map(|rest| {
        let rest = rest.trim_start();
        let rest = match rest.strip_prefix('(') {
            Some(result) => result.split_once(')').map_or("", |(_, name)| name),
            None => rest,
        };
        rest.trim_start().split(|c: char| !c.is_alphanumeric() && c != '_').next().unwrap_or("")
    });
    names.map(str::to_owned).collect()
}

/// Kernels whose output can be one of their inputs, as in `x.add_(1)` and `x.addmm_(a, b)`. Somebody has to
/// look at a kernel before it comes here, for the reason in [`crate::command`].
const IN_PLACE: &[&str] = &["Elementwise", "Element"];

fn check(record: &Recorded, code: &Code, model: &Model) -> Result<(), String> {
    let Code { ptx, entry, io, shared_nbytes, .. } = code;
    if !ptx.contains(&format!(".entry {entry}(")) {
        return Err(format!("the code has no entry point {entry}"));
    }
    if !ptx.contains(&format!(".target sm_{}", model.capability)) {
        return Err("the code is for another GPU".to_owned());
    }
    if let Some(name) = missing_functions(ptx).iter().find(|name| !name.starts_with("__nv_")) {
        return Err(format!("nobody has the function {name}"));
    }
    if *shared_nbytes > 48 << 10 {
        return Err(format!("{shared_nbytes} bytes of shared memory are too many for older GPUs"));
    }
    let is_used = |&&(from, to): &&(usize, usize)| {
        io[from] != BufferIOAttr::Dead && io[to] != BufferIOAttr::Dead
    };
    let may_overlap = IN_PLACE.iter().any(|name| super::has_word(record.type_name, name));
    match record.overlaps.iter().find(is_used) {
        Some(pair) if !may_overlap => Err(format!("the buffers {pair:?} overlap: {io:?}")),
        _ => Ok(()),
    }
}

/// Runs a function on every kernel, with all cores.
fn for_all(records: &[Recorded], body: impl Fn(&Recorded) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            // The compiler calls itself for nested blocks.
            let thread = std::thread::Builder::new().stack_size(64 << 20);
            let work = || {
                while let Some(record) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
                    body(record);
                }
            };
            thread.spawn_scoped(scope, work).unwrap();
        }
    });
}

/// The variable that says to a test that it runs in a process of its own.
const ALONE: &str = "TORCH2RUST_TEST_ALONE";

/// Runs a test in a process of its own, for which `CUDA_PATH` names a new folder that `fill` has filled.
/// Returns false in that process.
fn starts_alone(test: &str, fill: impl FnOnce(&Path)) -> bool {
    if std::env::var_os(ALONE).is_some() {
        return false;
    }
    let folder = std::env::temp_dir().join(format!("torch2rust-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    fill(&folder);
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("recorder::ptx::{test}"), "--nocapture"])
        .env(ALONE, "1")
        .env("CUDA_PATH", &folder)
        .status();
    std::fs::remove_dir_all(&folder).unwrap();
    assert!(status.unwrap().success(), "{test} failed in its own process");
    true
}

/// Writes a file in the format of LLVM without any function. It takes the place of `libdevice.10.bc`, which
/// only NVIDIA has. The functions that kernels need from there are missing in the code then, by name.
fn write_empty_library(path: &Path) {
    let path = CString::new(path.to_str().unwrap()).unwrap();
    // SAFETY: the context and its module are made here and used by nobody else.
    let result = unsafe {
        let context = LLVMContextCreate();
        let module = LLVMModuleCreateWithNameInContext(c"empty".as_ptr(), context);
        LLVMSetTarget(module, c"nvptx64-nvidia-cuda".as_ptr());
        let result = LLVMWriteBitcodeToFile(module, path.as_ptr());
        LLVMDisposeModule(module);
        LLVMContextDispose(context);
        result
    };
    assert_eq!(result, 0);
}

/// All three channel counts use the scalar kernel on NVIDIA. TwoSum needs four subtractions
/// on floating point registers. Reassociation would erase the residual entirely.
#[test]
fn weight_gradient_keeps_rounding_error() {
    if starts_alone("weight_gradient_keeps_rounding_error", |_| {}) {
        return;
    }
    super::start();
    for (images, inputs, channels) in [(16, 40, 40), (16, 40, 48), (3, 70, 72)] {
        let ones = &[1, 1];
        torch2rust_aten::ops::convolution_backward::call(
            &super::numbers(&[images, channels, 18, 19]),
            &super::numbers(&[images, inputs, 18, 19]),
            &super::numbers(&[channels, inputs, 3, 3]),
            None,
            ones,
            ones,
            ones,
            false,
            &[0, 0],
            1,
            [false, true, false],
        )
        .unwrap();
    }
    // A strided sum of 32 values uses the compensated Each reduction (Kahan).
    torch2rust_aten::ops::sum_intlist_out::call(
        &super::numbers(&[32, 128]),
        Some(&[0]),
        false,
        None,
        &super::numbers(&[128]),
    )
    .unwrap();
    let records = super::RECORDS.lock();
    for (name, minimum) in [("GradEach", 4), ("FinishGrad", 4), ("is_compensated: true", 3)] {
        let record = records
            .iter()
            .find(|r| r.value.contains(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        for capability in [86, 89] {
            let model = Model { name: "RTX", capability, driver: 12_080 };
            let code = compile(record, &model).unwrap();
            let arithmetic: Vec<_> =
                code.ptx.lines().filter(|line| line.contains(".f32")).collect();
            println!("sm_{capability} {name} {arithmetic:#?}");
            assert!(
                arithmetic.iter().filter(|line| line.trim_start().starts_with("sub.")).count()
                    >= minimum
            );
        }
    }
}

#[test]
fn every_kernel_becomes_gpu_code() {
    let toolkit = |folder: &Path| {
        let folder = folder.join("nvvm/libdevice");
        std::fs::create_dir_all(&folder).unwrap();
        write_empty_library(&folder.join("libdevice.10.bc"));
    };
    if starts_alone("every_kernel_becomes_gpu_code", toolkit) {
        return;
    }
    let records = record_all();
    super::check_is_complete(&records);
    // For a look at the code.
    let dump = std::env::var_os("TORCH2RUST_PTX_DIR").map(PathBuf::from);
    for model in &MODELS {
        let start = Instant::now();
        let totals = parking_lot::Mutex::new((Duration::ZERO, Duration::ZERO));
        let failures = parking_lot::Mutex::new(BTreeMap::new());
        let functions = parking_lot::Mutex::new(BTreeMap::<String, BTreeSet<String>>::new());
        for_all(&records, |record| {
            let result = compile(record, model).and_then(|code| {
                {
                    let mut times = totals.lock();
                    times.0 += code.definition_time;
                    times.1 += code.compilation_time;
                }
                check(record, &code, model)?;
                if let Some(dump) = &dump {
                    let text =
                        format!("// {}\n// {}\n{}", record.type_name, record.value, code.ptx);
                    let name = format!("sm_{}_{}.ptx", model.capability, code.entry);
                    std::fs::write(dump.join(name), text).unwrap();
                }
                let names = missing_functions(&code.ptx);
                if !names.is_empty() {
                    let kernel = record.type_name.replace("torch2rust_gpu::native::", "");
                    let value = record.value.split([',', '{']).take(2).collect::<String>();
                    functions.lock().entry(format!("{kernel}: {value}")).or_default().extend(names);
                }
                Ok(())
            });
            if let Err(error) = result {
                failures.lock().insert(format!("{}: {}", record.type_name, record.value), error);
            }
        });
        let (definition, compilation) = totals.into_inner();
        println!(
            "{} kernels for {} in {:?}, summed worker time {definition:?} defining kernels and {compilation:?} compiling to PTX (no driver)",
            records.len(),
            model.name,
            start.elapsed()
        );
        for (kernel, names) in functions.into_inner() {
            println!("  {kernel} needs {names:?}");
        }
        let failures = failures.into_inner();
        let examples: Vec<_> = failures.iter().take(50).collect();
        assert!(failures.is_empty(), "{} kernels failed: {examples:#?}", failures.len());
    }
}

#[test]
fn a_missing_toolkit_is_an_error_that_says_what_to_install() {
    if starts_alone("a_missing_toolkit_is_an_error_that_says_what_to_install", |_| {}) {
        return;
    }
    super::start();
    torch2rust_aten::ops::tanh::call(&super::numbers(&[3])).unwrap();
    torch2rust_aten::ops::sqrt::call(&super::numbers(&[3])).unwrap();
    let records = super::RECORDS.lock();
    let compile = |name: &str| {
        let record = records.iter().find(|record| super::has_word(&record.value, name)).unwrap();
        compile(record, &MODELS[0]).map(|_| ())
    };
    let error = describe_failure(&compile("Tanh").unwrap_err());
    assert_eq!(error.kind(), ErrorKind::Runtime);
    for part in ["nvvm/libdevice/libdevice.10.bc", "CUDA Toolkit", "CUDA_PATH"] {
        assert!(error.message().contains(part), "{error}");
    }
    compile("Sqrt").unwrap();
}
