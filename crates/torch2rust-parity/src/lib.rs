// SPDX-License-Identifier: BSD-3-Clause

//! Loads results computed by the reference PyTorch and compares values with them.
//!
//! `Suite::load("name")` runs `tests/parity/suites/name.py` when its stored results are missing or
//! older than the suite. The expected values therefore always come from the pinned PyTorch on the
//! same machine; no test states them by hand.
//!
//! With the feature `operators`, [`calls`] makes the calls of a suite and compares them, and
//! [`reference`] is a CPU backend with plain loops. [`tensors`] turns the data of a suite into tensors.

#[cfg(feature = "operators")]
include!(concat!(env!("OUT_DIR"), "/suite_cases.rs"));
#[cfg(feature = "operators")]
pub mod boxed;
#[cfg(feature = "operators")]
pub mod calls;
#[cfg(feature = "operators")]
pub mod interpolation;
#[cfg(feature = "operators")]
pub mod reference;
#[cfg(feature = "operators")]
pub mod tensors;

use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

/// A dense tensor in row-major order.
#[derive(Debug, Clone)]
pub struct TensorData {
    /// PyTorch's name of the data type, such as `float32`.
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Little-endian elements. `bool` takes one byte.
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Case {
    pub name: String,
    pub op: String,
    pub args: serde_json::Value,
    pub inputs: BTreeMap<String, TensorData>,
    pub outputs: Vec<TensorData>,
    pub grads: BTreeMap<String, TensorData>,
    /// Python name of the exception, when the call must fail.
    pub error: Option<String>,
}

#[derive(Debug)]
pub struct Suite {
    pub cases: Vec<Case>,
}

#[derive(Deserialize)]
struct RawSuite {
    cases: Vec<RawCase>,
}

#[derive(Deserialize)]
struct RawCase {
    name: String,
    op: String,
    args: serde_json::Value,
    inputs: BTreeMap<String, RawTensor>,
    outputs: Vec<RawTensor>,
    grads: BTreeMap<String, RawTensor>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

/// The unpacked test bundle, or the checkout in which Cargo built the tests.
pub fn root() -> PathBuf {
    std::env::var_os("TORCH2RUST_TEST_ROOT")
        .map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."), PathBuf::from)
}

fn cuda() -> bool {
    std::env::var("TORCH2RUST_EXPERIMENTAL_CUDA").as_deref() == Ok("1")
}

impl Suite {
    /// Panics with an explanation when the suite cannot be produced, so that no test passes without
    /// its reference.
    pub fn load(name: &str) -> Suite {
        let root = root();
        let mut folder = root.join("target/parity");
        if cuda() {
            folder.push("cuda");
            if name.starts_with("gpu_")
                && let Ok(family) = std::env::var("TORCH2RUST_TEST_FAMILY")
            {
                assert!(family.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
                folder.push(family);
            }
        }
        let json = folder.join(format!("{name}.json"));
        if is_stale(&json, &root, name) {
            // Tests in several threads and programs want the same suite, and one of them makes it.
            std::fs::create_dir_all(&folder).expect("the folder for suites can be made");
            let lock =
                File::create(folder.join(format!("{name}.lock"))).expect("a file for the lock");
            lock.lock().expect("the lock can be taken");
            if is_stale(&json, &root, name) {
                generate(&root, name, &folder);
            }
        }
        let text = std::fs::read(&json).expect("the generator wrote the suite");
        let blob = std::fs::read(json.with_extension("bin")).expect("the generator wrote the data");
        let raw: RawSuite = serde_json::from_slice(&text).expect("the suite is valid JSON");
        assert!(!raw.cases.is_empty(), "suite {name} has no cases");
        Suite { cases: raw.cases.into_iter().map(|case| case.resolve(&blob)).collect() }
    }
}

impl RawCase {
    fn resolve(self, blob: &[u8]) -> Case {
        let tensor = |raw: RawTensor| TensorData {
            bytes: blob[raw.offset..raw.offset + raw.nbytes].to_vec(),
            dtype: raw.dtype,
            shape: raw.shape,
        };
        let named = |map: BTreeMap<String, RawTensor>| {
            map.into_iter().map(|(name, raw)| (name, tensor(raw))).collect()
        };
        Case {
            name: self.name,
            op: self.op,
            args: self.args,
            inputs: named(self.inputs),
            outputs: self.outputs.into_iter().map(tensor).collect(),
            grads: named(self.grads),
            error: self.error,
        }
    }
}

fn is_stale(json: &Path, root: &Path, name: &str) -> bool {
    let modified = |path: PathBuf| std::fs::metadata(path).and_then(|m| m.modified()).ok();
    let Some(written) = modified(json.to_owned()) else { return true };
    let parity = root.join("tests/parity");
    let mut sources =
        vec![parity.join("generate.py"), parity.join("parity.py"), root.join("uv.lock")];
    if cuda() {
        sources.push(root.join("tests/nvidia/uv.lock"));
    }
    sources.extend(suites_of(&parity, name));
    sources.into_iter().any(|path| modified(path).unwrap_or_else(SystemTime::now) > written)
}

/// The file of a suite, those of the suites that it imports, and those that it names in lines such as
/// `# Depends on examples/python/mnist_mlp.py`.
fn suites_of(parity: &Path, name: &str) -> Vec<PathBuf> {
    let path = parity.join(format!("suites/{name}.py"));
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let imports = text.lines().filter_map(|line| line.strip_prefix("from suites import "));
    let imported = imports.flat_map(|names| names.split(", "));
    let mut files: Vec<PathBuf> = imported.flat_map(|name| suites_of(parity, name)).collect();
    let others = text.lines().filter_map(|line| line.strip_prefix("# Depends on "));
    for other in others {
        let source = parity.join("../..").join(other);
        if source.is_dir() {
            // The directory timestamp catches a removed module. Ignore compiled Python caches.
            for entry in std::fs::read_dir(&source).expect("the suite folder exists") {
                let path = entry.unwrap().path();
                if path.is_file() {
                    files.push(path);
                }
            }
        }
        files.push(source);
    }
    files.push(path);
    files
}

fn generate(root: &Path, name: &str, folder: &Path) {
    let python =
        root.join(if cuda() { "tests/nvidia/.venv/bin/python" } else { ".venv/bin/python" });
    assert!(python.exists(), "no Python environment; run `cargo xtask setup`");
    let output = Command::new(python)
        .arg(root.join("tests/parity/generate.py"))
        .arg(name)
        .arg(folder)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("Python starts");
    if !output.status.success() {
        // The reason comes last, after any number of warnings.
        let text = String::from_utf8_lossy(&output.stderr);
        let lines: Vec<&str> = text.lines().collect();
        let end = lines[lines.len().saturating_sub(40)..].join("\n");
        panic!("cannot generate suite {name} ({}):\n{end}", output.status);
    }
}

/// How far a value may be from the reference: `|actual - expected| <= atol + rtol * |expected|`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance {
    pub rtol: f64,
    pub atol: f64,
}

impl Tolerance {
    pub const EXACT: Tolerance = Tolerance { rtol: 0.0, atol: 0.0 };

    /// The defaults of `torch.testing.assert_close`.
    pub fn cpu(dtype: &str) -> Tolerance {
        match dtype {
            "float64" | "complex128" => Tolerance { rtol: 1e-7, atol: 1e-7 },
            "float32" | "complex64" => Tolerance { rtol: 1.3e-6, atol: 1e-5 },
            "bfloat16" => Tolerance { rtol: 1.6e-2, atol: 1e-5 },
            "float16" | "complex32" => Tolerance { rtol: 1e-3, atol: 1e-5 },
            _ => Tolerance::EXACT,
        }
    }

    pub fn gpu(dtype: &str) -> Tolerance {
        match dtype {
            "float32" | "complex64" => Tolerance { rtol: 1e-4, atol: 1e-4 },
            other => Tolerance::cpu(other),
        }
    }
}

/// The tolerance of the CPU for a result of the type: that of the requirements ([`Tolerance::cpu`]), and at
/// most this part of the number, or of 1 if it is smaller.
pub fn cpu_tolerance(dtype: &str, expected: f64) -> f64 {
    let part = match dtype {
        "float16" | "complex32" => 1e-3,
        "bfloat16" => 1e-2,
        "float32" | "complex64" => 1e-5,
        _ => 1e-9,
    };
    let Tolerance { rtol, atol } = Tolerance::cpu(dtype);
    let size = expected.abs();
    let most = part * size.max(1.0);
    if dtype.contains("float") || dtype.starts_with("complex") {
        most.min(atol + rtol * size)
    } else {
        0.0
    }
}

impl TensorData {
    /// The elements as `f64`. Integers beyond 2^53 lose precision; compare their bytes instead.
    pub fn to_f64(&self) -> Vec<f64> {
        fn read<const N: usize>(bytes: &[u8], convert: impl Fn([u8; N]) -> f64) -> Vec<f64> {
            bytes.as_chunks::<N>().0.iter().map(|chunk| convert(*chunk)).collect()
        }
        match self.dtype.as_str() {
            "float64" | "complex128" => read(&self.bytes, f64::from_le_bytes),
            "float32" | "complex64" => read(&self.bytes, |b| f32::from_le_bytes(b).into()),
            "bfloat16" => {
                read(&self.bytes, |b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16).into())
            }
            "float16" | "complex32" => read(&self.bytes, |b| half_to_f64(u16::from_le_bytes(b))),
            "int8" => read(&self.bytes, |b| i8::from_le_bytes(b).into()),
            "int16" => read(&self.bytes, |b| i16::from_le_bytes(b).into()),
            "uint16" => read(&self.bytes, |b| u16::from_le_bytes(b).into()),
            "uint32" => read(&self.bytes, |b| u32::from_le_bytes(b).into()),
            "uint64" => read(&self.bytes, |b| u64::from_le_bytes(b) as f64),
            "int64" => read(&self.bytes, |b| i64::from_le_bytes(b) as f64),
            "int32" => read(&self.bytes, |b| i32::from_le_bytes(b).into()),
            "uint8" | "bool" => self.bytes.iter().map(|b| f64::from(*b)).collect(),
            other => panic!("the comparison does not know dtype {other}"),
        }
    }

    /// Compares shape, data type and values with the reference.
    pub fn check(&self, expected: &TensorData, tolerance: Tolerance) -> Result<(), String> {
        if (&self.dtype, &self.shape) != (&expected.dtype, &expected.shape) {
            return Err(format!(
                "got {} {:?}, expected {} {:?}",
                self.dtype, self.shape, expected.dtype, expected.shape
            ));
        }
        if self.bytes == expected.bytes {
            return Ok(());
        }
        if tolerance == Tolerance::EXACT {
            return Err(format!("{:?} differs from {:?}", self.to_f64(), expected.to_f64()));
        }
        let (actual, expected) = (self.to_f64(), expected.to_f64());
        let is_close = |a: f64, e: f64| {
            if a == e || (a.is_nan() && e.is_nan()) {
                return true;
            }
            // An infinite reference would make the allowed distance infinite as well.
            e.is_finite() && (a - e).abs() <= tolerance.atol + tolerance.rtol * e.abs()
        };
        let wrong: Vec<usize> =
            (0..expected.len()).filter(|&i| !is_close(actual[i], expected[i])).collect();
        match wrong.first() {
            None => Ok(()),
            Some(&i) => Err(format!(
                "{} of {} elements differ; element {i} is {}, expected {}",
                wrong.len(),
                expected.len(),
                actual[i],
                expected[i]
            )),
        }
    }
}

fn half_to_f64(bits: u16) -> f64 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let (exponent, fraction) = (i32::from(bits >> 10 & 0x1f), f64::from(bits & 0x3ff));
    match exponent {
        0 => sign * fraction * 2f64.powi(-24),
        31 if fraction == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s(values: &[f32]) -> TensorData {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        TensorData { dtype: "float32".into(), shape: vec![values.len()], bytes }
    }

    #[test]
    fn loads_values_gradients_and_errors_from_pytorch() {
        let suite = Suite::load("smoke");
        let case = |name: &str| suite.cases.iter().find(|case| case.name == name).unwrap();

        let mul = case("mul");
        let (a, b) = (mul.inputs["self"].to_f64(), mul.inputs["other"].to_f64());
        let product: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a * b).collect();
        assert_eq!(mul.outputs[0].to_f64(), product);
        assert_eq!(mul.outputs[0].shape, [2, 3]);
        let weight = |i: usize| i as f64 / 6.0 + 0.5;
        for (i, grad) in mul.grads["self"].to_f64().into_iter().enumerate() {
            assert!((grad - b[i] * weight(i)).abs() < 1e-6);
        }

        assert_eq!(case("empty").outputs[0].shape, [0, 3]);
        assert_eq!(case("bool").outputs[0].to_f64(), [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(case("bool").args["other"], 2);
        assert_eq!(case("half").outputs[0].to_f64(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(case("shape").error.as_deref(), Some("RuntimeError"));
    }

    #[test]
    fn a_suite_depends_on_those_it_imports() {
        let parity = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity");
        for (suite, dependency) in [
            ("gpu_aten_ops", "aten/pointwise.py"),
            ("gpu_aten_ops", "gpu_aten/shapes.py"),
            ("gpu_autograd_ops", "autograd/layers.py"),
            ("gpu_autograd_ops", "gpu_autograd/random.py"),
            ("cpu_ops", "cpu/reductions.py"),
            ("gpu_ops", "gpu/convolution.py"),
            ("capi_ops", "families/linalg.txt"),
        ] {
            let files = suites_of(&parity, suite);
            assert!(files.iter().any(|path| path.ends_with(dependency)), "{suite}: {dependency}");
            assert!(files.iter().all(|file| file.exists()), "{files:?}");
        }
        let files = suites_of(&parity, "mnist_mlp");
        assert_eq!(files.len(), 2);
        assert!(files.iter().all(|file| file.exists()), "{files:?}");
    }

    #[test]
    fn comparison_catches_differences() {
        let tolerance = Tolerance::cpu("float32");
        let expected = f32s(&[1.0, f32::NAN, f32::INFINITY]);
        assert!(f32s(&[1.000001, f32::NAN, f32::INFINITY]).check(&expected, tolerance).is_ok());
        assert!(f32s(&[1.001, f32::NAN, f32::INFINITY]).check(&expected, tolerance).is_err());
        assert!(f32s(&[1.0, 0.0, f32::INFINITY]).check(&expected, tolerance).is_err());
        assert!(f32s(&[1.0, f32::NAN, f32::NEG_INFINITY]).check(&expected, tolerance).is_err());
        assert!(f32s(&[1.0]).check(&expected, tolerance).is_err());
    }

    #[test]
    fn reads_half_precision() {
        for (bits, value) in
            [(0x3c00, 1.0), (0xc000, -2.0), (0x0001, 2f64.powi(-24)), (0x7bff, 65504.0)]
        {
            assert_eq!(half_to_f64(bits), value);
        }
        assert!(half_to_f64(0x7e00).is_nan());
    }
}
