// SPDX-License-Identifier: BSD-3-Clause

//! The real matrices in this family have distinct singular values and eigenvalues.
//! Match each vector up to sign, keeping both factors of a product consistent.

use serde_json::Value;
use torch2rust_aten::Tensor;
use torch2rust_c10::{Result, ScalarType};
use torch2rust_parity::boxed::{Arguments, IValue};
use torch2rust_parity::calls::{Setting, difference};
use torch2rust_parity::cpu_tolerance;

pub struct LinearAlgebra<S>(pub S);

impl<S: Setting> Setting for LinearAlgebra<S> {
    fn call(&self, name: &str, arguments: &Arguments) -> Option<Result<Vec<IValue>>> {
        let result = self.0.call(name, arguments)?;
        if let Ok(values) = &result {
            check_product(name.split('.').next().unwrap(), arguments, values);
        }
        Some(result)
    }

    fn is_known_difference(&self, _: &str, _: &Value, _: &Value) -> bool {
        false
    }

    fn align_factors(&self, call: &Value, actual: &mut Value, expected: &Value) {
        let name = call["op"].as_str().unwrap().split('.').next().unwrap();
        let first = match name {
            "linalg_eigh" | "linalg_eig" => 1,
            "svd" | "linalg_svd" | "qr" | "linalg_qr" => 0,
            _ => return,
        };
        if difference(call, actual, expected, self).as_deref() != Some("values") {
            return;
        }
        let matrices = &mut actual["results"];
        let vector = &expected["results"][first];
        let shape = vector["size"].as_array().unwrap();
        let rows = shape[shape.len() - 2].as_u64().unwrap() as usize;
        let cols = shape.last().unwrap().as_u64().unwrap() as usize;
        let width = if name == "linalg_eig" { 2 } else { 1 };
        let block = rows * cols * width;
        let reference = vector["values"].as_array().unwrap();
        for start in (0..reference.len()).step_by(block) {
            for col in 0..cols {
                let indices = (0..rows).flat_map(|row| {
                    let i = start + (row * cols + col) * width;
                    i..i + width
                });
                let dot: f64 = indices
                    .clone()
                    .map(|i| {
                        reference[i].as_f64().unwrap()
                            * matrices[first]["values"][i].as_f64().unwrap()
                    })
                    .sum();
                if dot < 0.0 {
                    for i in indices {
                        flip(&mut matrices[first]["values"][i]);
                    }
                    // Reduced QR and SVD here have an unbatched square right factor.
                    if first == 0 {
                        let right = if matches!(name, "qr" | "linalg_qr") { 1 } else { 2 };
                        for j in 0..cols {
                            let i = if name == "svd" { j * cols + col } else { col * cols + j };
                            flip(&mut matrices[right]["values"][i]);
                        }
                    }
                }
            }
        }
    }
}

fn flip(value: &mut Value) {
    *value = Value::from(-value.as_f64().unwrap());
}

fn check_product(name: &str, args: &Arguments, results: &[IValue]) {
    let tensor = |i: usize| match &results[i] {
        IValue::Tensor(t) => t,
        _ => panic!("expected a factor for {name}"),
    };
    let orthogonal = |q: &Tensor| {
        let gram = q.adjoint().matmul(q);
        let n = gram.size(-1) as usize;
        for (i, value) in gram.to(ScalarType::Double).to_vec::<f64>().into_iter().enumerate() {
            let identity = f64::from((i / n) % n == i % n);
            assert!(
                (value - identity).abs() <= cpu_tolerance(q.dtype().name(), identity),
                "{name}: non-orthogonal factor"
            );
        }
    };
    let product = match name {
        "qr" | "linalg_qr" => {
            orthogonal(tensor(0));
            tensor(0).matmul(tensor(1))
        }
        "linalg_eigh" => {
            orthogonal(tensor(1));
            tensor(1).mul(&tensor(0).unsqueeze(-2)).matmul(&tensor(1).adjoint())
        }
        "svd" | "linalg_svd" => {
            orthogonal(tensor(0));
            orthogonal(tensor(2));
            let u = tensor(0).mul(&tensor(1).unsqueeze(-2));
            if name == "svd" { u.matmul(&tensor(2).adjoint()) } else { u.matmul(tensor(2)) }
        }
        _ => return,
    };
    let key = if matches!(name, "linalg_qr" | "linalg_svd") { "A" } else { "self" };
    let input: Tensor = args.get(key).unwrap();
    assert_eq!(input.sizes(), product.sizes(), "{name}");
    let doubles = |t: &Tensor| t.to(ScalarType::Double).to_vec::<f64>();
    for (a, e) in doubles(&product).into_iter().zip(doubles(&input)) {
        assert!((a - e).abs() <= cpu_tolerance(input.dtype().name(), e), "{name}: {a} != {e}");
    }
}

#[test]
fn svd_signs_must_agree_across_both_factors() {
    use torch2rust_parity::{Suite, calls::AtenOps};

    let suite = Suite::load("capi_ops");
    let case = suite.cases.iter().find(|case| case.name == "linear_algebra").unwrap();
    let expected: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
    let calls = case.args["calls"].as_array().unwrap();
    let i = calls.iter().position(|call| call["op"] == "linalg_svd").unwrap();
    let (call, reference) = (&calls[i], &expected[i]);
    let setting = LinearAlgebra(AtenOps { has_all_types: false });
    let mut changed = reference.clone();
    let cols = reference["results"][0]["size"][1].as_u64().unwrap() as usize;
    for entry in changed["results"][0]["values"].as_array_mut().unwrap().iter_mut().step_by(cols) {
        flip(entry);
    }
    let mut unpaired = changed.clone();
    setting.align_factors(call, &mut unpaired, reference);
    assert_eq!(difference(call, &unpaired, reference, &setting).as_deref(), Some("values"));
    for entry in &mut changed["results"][2]["values"].as_array_mut().unwrap()[..cols] {
        flip(entry);
    }
    setting.align_factors(call, &mut changed, reference);
    assert_eq!(difference(call, &changed, reference, &setting), None);
}
