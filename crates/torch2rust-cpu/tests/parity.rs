// SPDX-License-Identifier: BSD-3-Clause

//! The products of the reference PyTorch, on every kernel level.

mod common;

use common::capabilities;
use torch2rust_cpu::engine::CpuCapability;
use torch2rust_cpu::gemm::{BatchMut, BatchRef, MatMut, MatRef, Numeric, bmm, gemm_with};
use torch2rust_parity::{Case, Suite, TensorData, Tolerance};

/// An element type as it is stored in a suite.
trait Stored: Numeric {
    fn read(bytes: &[u8]) -> Self;
    fn write(self) -> Vec<u8>;
    fn from_i64(value: i64) -> Self;
}

macro_rules! stored {
    ($($ty:ty)*) => {
        $(impl Stored for $ty {
            fn read(bytes: &[u8]) -> $ty {
                <$ty>::from_le_bytes(bytes.try_into().unwrap())
            }
            fn write(self) -> Vec<u8> {
                self.to_le_bytes().to_vec()
            }
            fn from_i64(value: i64) -> $ty {
                value as $ty
            }
        })*
    };
}

stored!(f32 f64 i64 i32 u8);

fn elements<T: Stored>(tensor: &TensorData) -> Vec<T> {
    tensor.bytes.chunks_exact(size_of::<T>()).map(T::read).collect()
}

/// The result of the operator, or the error message.
fn run<T: Stored>(capability: CpuCapability, case: &Case) -> Result<TensorData, String> {
    let scale = |name: &str, default| {
        T::from_i64(case.args.get(name).map_or(default, |value| value.as_i64().unwrap()))
    };
    let (alpha, beta) = (scale("alpha", 1), scale("beta", 0));
    let is_batch = case.op == "bmm";
    let (left, right) = if is_batch { ("batch1", "batch2") } else { ("mat1", "mat2") };
    let (left, right) = (&case.inputs[left], &case.inputs[right]);
    let (a, b) = (elements::<T>(left), elements::<T>(right));
    let batch = if is_batch { left.shape[0] } else { 1 };
    let [.., m, k] = left.shape[..] else { panic!("a matrix has two dimensions") };
    let [.., k2, n] = right.shape[..] else { panic!("a matrix has two dimensions") };
    let mut c = match case.inputs.get("self") {
        Some(tensor) => elements::<T>(tensor),
        None => vec![T::ZERO; batch * m * n],
    };
    if is_batch {
        bmm(
            alpha,
            BatchRef::new(&a, (batch, m * k), m, k, k, 1).unwrap(),
            BatchRef::new(&b, (batch, k2 * n), k2, n, n, 1).unwrap(),
            beta,
            BatchMut::new(&mut c, (batch, m * n), m, n, n, 1).unwrap(),
        )
    } else {
        let a = MatRef::new(&a, m, k, k, 1).unwrap();
        let b = MatRef::new(&b, k2, n, n, 1).unwrap();
        gemm_with(capability, alpha, a, b, beta, MatMut::new(&mut c, m, n, n, 1).unwrap())
    }
    .map_err(|error| error.kind().python_name().to_owned())?;
    let shape = if is_batch { vec![batch, m, n] } else { vec![m, n] };
    let bytes = c.into_iter().flat_map(T::write).collect();
    Ok(TensorData { dtype: left.dtype.clone(), shape, bytes })
}

/// The tolerance of `assert_close`, or what two correct sums of `k` products may differ by if that is
/// more.
///
/// PyTorch and the kernels add the products in different orders. The rounding errors of a sum grow
/// like a random walk: each of the two is within `λ √k u` of the exact value with near certainty for
/// `λ = 4`, where `u` is the unit roundoff (Higham and Mary, A New Approach to Probabilistic Rounding
/// Error Analysis, SIAM J. Sci. Comput. 41(5), 2019). The default of 1.3e-6 for `f32` is below that
/// from `k = 8` on.
fn tolerance(dtype: &str, k: usize) -> Tolerance {
    let default = Tolerance::cpu(dtype);
    let unit_roundoff = match dtype {
        "float32" => f64::from(f32::EPSILON) / 2.0,
        "float64" => f64::EPSILON / 2.0,
        _ => return default,
    };
    let difference = 2.0 * 4.0 * (k as f64).sqrt() * unit_roundoff;
    Tolerance { rtol: default.rtol.max(difference), ..default }
}

#[test]
fn products_match_pytorch() {
    let suite = Suite::load("cpu_gemm");
    for capability in capabilities() {
        for case in &suite.cases {
            let right = case.inputs.get("mat2").unwrap_or_else(|| &case.inputs["batch2"]);
            let dtype = right.dtype.as_str();
            let k = right.shape[right.shape.len() - 2];
            let result = match dtype {
                "float32" => run::<f32>(capability, case),
                "float64" => run::<f64>(capability, case),
                "int64" => run::<i64>(capability, case),
                "int32" => run::<i32>(capability, case),
                "uint8" => run::<u8>(capability, case),
                other => panic!("no kernel for {other}"),
            };
            let context = format!("{} with {}", case.name, capability.name());
            match (result, &case.error) {
                (Ok(result), None) => {
                    if let Err(why) = result.check(&case.outputs[0], tolerance(dtype, k)) {
                        panic!("{context}: {why}");
                    }
                }
                (Err(kind), Some(expected)) => assert_eq!(&kind, expected, "{context}"),
                (result, expected) => panic!("{context}: got {result:?}, expected {expected:?}"),
            }
        }
    }
}
