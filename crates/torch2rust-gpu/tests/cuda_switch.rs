// SPDX-License-Identifier: BSD-3-Clause

//! The switch of the experimental device `cuda`, and machines whose driver is missing or broken.
//!
//! The switch belongs to the whole process, so every test runs in one of its own ([`alone`]). They also look at
//! what that process prints, because nobody who only asks for a GPU wants to read about a missing one.

use std::process::{Command, Output};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Error, ErrorKind, Result, ScalarType};
use torch2rust_gpu::cuda::{self, CUDA};

const SWITCH: &str = "TORCH2RUST_EXPERIMENTAL_CUDA";

/// Whether the device is compiled in.
const IS_COMPILED: bool = cfg!(feature = "cuda");

/// Runs a test again in a process of its own, with these environment variables, and returns what it did. In
/// that process, this returns `None`.
fn alone(test: &str, variables: &[(&str, &str)]) -> Option<Output> {
    const ALONE: &str = "TORCH2RUST_TEST_ALONE";
    if std::env::var_os(ALONE).is_some() {
        torch2rust_parity::reference::register();
        torch2rust_gpu::register();
        return None;
    }
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", test, "--nocapture"]).env_remove(SWITCH).env(ALONE, "1");
    let output = command.envs(variables.iter().copied()).output().unwrap();
    let text = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{}{text}", String::from_utf8_lossy(&output.stdout));
    Some(output)
}

#[track_caller]
fn assert_silent(output: &Output) {
    assert_eq!(String::from_utf8_lossy(&output.stderr), "");
}

fn numbers() -> Tensor {
    Tensor::from_slice(&[1f32, 2.0], [2])
}

/// The errors of calls that need the device, which are all the same.
fn errors() -> Vec<Error> {
    let results: [Result<()>; 6] = [
        numbers().try_to(CUDA).map(drop),
        ops::zeros::call(&[2], Some(ScalarType::Float), None, Some(CUDA), None).map(drop),
        cuda::try_synchronize(),
        cuda::try_init(),
        cuda::try_current_device().map(drop),
        cuda::try_get_device_name().map(drop),
    ];
    results.into_iter().map(Result::unwrap_err).collect()
}

#[track_caller]
fn assert_is_off() {
    assert!(!cuda::is_available() && !cuda::is_initialized());
    assert_eq!(cuda::device_count(), 0);
    for error in errors() {
        assert_eq!(error.kind(), ErrorKind::Assertion, "{error}");
        let hint = if IS_COMPILED { SWITCH } else { "Cargo feature `cuda`" };
        assert!(error.message().contains(hint), "{error}");
    }
    // Nothing is there to report or to give back.
    cuda::empty_cache();
    cuda::reset_peak_memory_stats();
    let memory = [cuda::memory_allocated(), cuda::max_memory_allocated(), cuda::memory_reserved()];
    assert_eq!(memory, [0; 3]);
}

#[test]
fn it_is_off_from_the_start() {
    let Some(output) = alone("it_is_off_from_the_start", &[]) else {
        assert_is_off();
        return;
    };
    assert_silent(&output);
}

#[test]
fn only_the_value_1_switches_it_on() {
    for value in ["", "0", "yes"] {
        let Some(output) = alone("only_the_value_1_switches_it_on", &[(SWITCH, value)]) else {
            assert_is_off();
            assert_is_off();
            return;
        };
        let text = String::from_utf8_lossy(&output.stderr);
        // Other values than 0 and 1 are a mistake, which is worth one line.
        let warnings = usize::from(value == "yes" && IS_COMPILED);
        assert_eq!(text.lines().count(), warnings, "{text}");
        assert_eq!(text.matches("Ignoring invalid value").count(), warnings, "{text}");
    }
}

/// A seed holds for the numbers of a device that is switched on later.
#[test]
fn seeds_need_no_gpu() {
    let Some(output) = alone("seeds_need_no_gpu", &[]) else {
        cuda::manual_seed(1);
        cuda::manual_seed_all(2);
        cuda::seed();
        cuda::seed_all();
        assert_eq!(cuda::try_initial_seed().unwrap_err().kind(), ErrorKind::Assertion);
        assert_eq!(cuda::try_get_rng_state().unwrap_err().kind(), ErrorKind::Assertion);
        return;
    };
    assert_silent(&output);
}

#[cfg(not(feature = "cuda"))]
mod without_the_feature {
    use super::*;

    #[test]
    fn switching_it_on_is_an_error_that_names_the_feature() {
        let test = "without_the_feature::switching_it_on_is_an_error_that_names_the_feature";
        let Some(output) = alone(test, &[(SWITCH, "1")]) else {
            let error = cuda::try_enable_experimental().unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Assertion);
            assert!(error.message().starts_with("Torch not compiled with CUDA enabled"), "{error}");
            assert!(error.message().contains("Cargo feature `cuda`"), "{error}");
            assert_is_off();
            return;
        };
        assert_silent(&output);
    }
}

/// `libcuda.so` is made here, because no machine of the project has the real one. These libraries are as
/// useless as the driver of a machine whose GPU is gone or whose installation is broken.
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod with_the_feature {
    use super::*;
    use std::path::PathBuf;

    const NO_DRIVER: &str = "Found no NVIDIA driver on your system";

    /// After the device was switched on, on a machine without a GPU.
    #[track_caller]
    fn assert_has_no_gpu(says: &str) {
        assert!(!cuda::is_available() && !cuda::is_initialized());
        assert_eq!(cuda::device_count(), 0);
        for error in errors() {
            assert_eq!(error.kind(), ErrorKind::Runtime, "{error}");
            assert!(error.message().contains(says), "{error}");
        }
    }

    /// Runs a test in a process that finds this library as the driver.
    fn with_driver(test: &str, source: &str) -> Option<Output> {
        let folder = std::env::temp_dir().join(format!("{test}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (code, library) = (folder.join("driver.rs"), folder.join("libcuda.so"));
        std::fs::write(&code, source).unwrap();
        let rustc = std::env::var_os("RUSTC").map_or_else(|| PathBuf::from("rustc"), PathBuf::from);
        let mut command = Command::new(rustc);
        command.args(["--crate-type", "cdylib", "--edition", "2024", "-Cpanic=abort", "-o"]);
        let status = command.args([&library, &code]).status().unwrap();
        assert!(status.success());
        let folder_text = folder.to_str().unwrap();
        let output =
            alone(&format!("with_the_feature::{test}"), &[("LD_LIBRARY_PATH", folder_text)]);
        std::fs::remove_dir_all(&folder).unwrap();
        output
    }

    /// Functions of the driver that do nothing and return a code. `get_count` finds `count` GPUs.
    fn driver(init: u32, count: i32, context: u32) -> String {
        let others = [
            ("cuCtxGetCurrent", 0),
            ("cuCtxSetCurrent", 0),
            ("cuDeviceGet", 0),
            ("cuDeviceGetAttribute", 0),
            ("cuDeviceGetName", 0),
            ("cuDeviceGetPCIBusId", 0),
            ("cuDevicePrimaryCtxRelease_v2", 0),
            ("cuDevicePrimaryCtxRetain", context),
            ("cuDeviceTotalMem_v2", 0),
            ("cuMemGetInfo_v2", 0),
            ("cuDriverGetVersion", 0),
            ("cuGetErrorString", 1),
            ("cuInit", init),
            ("cuStreamCreate", 0),
            ("cuStreamDestroy_v2", 0),
        ];
        let functions = others.map(|(name, code)| {
            format!("#[unsafe(no_mangle)] pub extern \"C\" fn {name}() -> u32 {{ {code} }}\n")
        });
        let count = format!(
            "#[unsafe(no_mangle)] pub unsafe extern \"C\" fn cuDeviceGetCount(to: *mut i32) -> u32 {{\n\
             unsafe {{ to.write({count}) }}; 0 }}\n"
        );
        functions.concat() + &count
    }

    #[test]
    fn a_machine_without_a_driver_has_no_gpu() {
        let test = "with_the_feature::a_machine_without_a_driver_has_no_gpu";
        for variable in [vec![], vec![(SWITCH, "1")]] {
            let Some(output) = alone(test, &variable) else {
                // The answer from before the switch must not stay.
                if std::env::var_os(SWITCH).is_none() {
                    assert_is_off();
                    std::thread::scope(|scope| {
                        for _ in 0..8 {
                            scope.spawn(|| cuda::try_enable_experimental().unwrap());
                        }
                    });
                    cuda::enable_experimental();
                }
                if cuda::is_available() {
                    return println!("skipped, because this machine has an NVIDIA GPU");
                }
                assert_has_no_gpu(NO_DRIVER);
                return;
            };
            assert_silent(&output);
        }
    }

    #[test]
    fn a_driver_without_functions_is_no_driver() {
        let test = "a_driver_without_functions_is_no_driver";
        let Some(output) = with_driver(test, "") else {
            cuda::enable_experimental();
            return assert_has_no_gpu("it has no function cu");
        };
        assert_silent(&output);
    }

    #[test]
    fn a_driver_that_fails_is_no_driver() {
        // CUDA_ERROR_UNKNOWN
        let test = "a_driver_that_fails_is_no_driver";
        let Some(output) = with_driver(test, &driver(999, 1, 0)) else {
            cuda::enable_experimental();
            return assert_has_no_gpu("the NVIDIA driver reports an error");
        };
        assert_silent(&output);
    }

    #[test]
    fn a_driver_without_a_gpu_is_no_error() {
        // CUDA_ERROR_NO_DEVICE, which `CUDA_VISIBLE_DEVICES=` causes as well.
        for (init, count) in [(100, 0), (0, 0)] {
            let test = "a_driver_without_a_gpu_is_no_error";
            let Some(output) = with_driver(test, &driver(init, count, 0)) else {
                cuda::enable_experimental();
                return assert_has_no_gpu("No CUDA GPUs are available");
            };
            assert_silent(&output);
        }
    }

    /// The GPU can be there and yet have no memory left. That is an error of the first use, not a panic.
    #[test]
    fn a_gpu_that_cannot_be_used_is_an_error() {
        // CUDA_ERROR_OUT_OF_MEMORY
        let test = "a_gpu_that_cannot_be_used_is_an_error";
        let Some(output) = with_driver(test, &driver(0, 1, 2)) else {
            // The seed from before the switch holds for the GPU as well.
            torch2rust_aten::manual_seed(7);
            cuda::enable_experimental();
            assert!(cuda::is_available());
            assert_eq!(cuda::initial_seed(), 7);
            let state = cuda::get_rng_state();
            cuda::manual_seed(8);
            assert_eq!(cuda::initial_seed(), 8);
            cuda::set_rng_state(&state);
            assert_eq!(cuda::initial_seed(), 7);
            assert_eq!((cuda::current_device(), cuda::device_count()), (0, 1));
            assert_eq!(cuda::try_set_device(1).unwrap_err().kind(), ErrorKind::Runtime);
            cuda::set_device(0);
            for result in [numbers().try_to(CUDA).map(drop), cuda::try_synchronize()] {
                let error = result.unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Runtime);
                assert!(error.message().contains("OUT_OF_MEMORY"), "{error}");
            }
            assert!(!cuda::is_initialized());
            return;
        };
        assert_silent(&output);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn hiding_all_devices_disables_cuda() {
    let Some(output) = alone(
        "hiding_all_devices_disables_cuda",
        &[(SWITCH, "1"), ("CUDA_VISIBLE_DEVICES", "")],
    ) else {
        assert!(!cuda::is_available());
        assert_eq!(cuda::device_count(), 0);
        assert!(!cuda::is_initialized());
        return;
    };
    assert_silent(&output);
}
