// SPDX-License-Identifier: BSD-3-Clause

//! Whatever a program does first, everything is registered by then.
//!
//! What is registered stays for the rest of a program, so each case starts this program again and is
//! the only thing that the new one does. `tests/linking` has the same question for other kinds of
//! programs.

use std::process::Command;
use std::sync::Barrier;
use torch::nn::{self, Module, Parameter};
use torch::utils::data::{DataLoader, DataLoaderOpts, List, TensorDataset};
use torch::{Dict, IValue, Tensor};
use torch2rust as torch;

/// Tells the new program which case it is.
const CASE: &str = "TORCH2RUST_FIRST_USE";

const CASES: &[(&str, fn())] = &[
    ("an operator", || {
        assert_eq!((torch::ones([2]) + 1.0).to_vec::<f32>(), [2.0, 2.0]);
    }),
    ("a tensor from a slice", || {
        let x = Tensor::from_slice(&[1f32, 2.0], [2]);
        assert_eq!((&x * &x).sum().item().to_double(), 5.0);
    }),
    ("a tensor that needs a gradient", || {
        let x = Tensor::from_slice(&[3f32], [1]).requires_grad_();
        x.square().sum().backward();
        assert_eq!(x.grad().unwrap().to_vec::<f32>(), [6.0]);
    }),
    ("a parameter", || {
        let x = Parameter::new(Tensor::from_slice(&[3f32], [1]));
        assert!(x.requires_grad() && x.square().requires_grad());
    }),
    ("a question about the history", || {
        assert!(Tensor::from_slice(&[1f32], [1]).grad_fn().is_none());
        assert!(Tensor::from_slice(&[1f32], [1]).requires_grad_().exp().grad_fn().is_some());
    }),
    ("a module", || {
        assert_eq!(nn::Linear::new(4, 2).parameters().len(), 2);
    }),
    ("a seed", || {
        torch::manual_seed(3);
        let first = torch::rand([4]).to_vec::<f32>();
        torch::manual_seed(3);
        assert_eq!(torch::rand([4]).to_vec::<f32>(), first);
        if torch::mps::is_available() || torch::cuda::is_available() {
            // The seed has to reach a GPU that was not used yet.
            let on_gpu = || {
                torch::rand([4])
                    .to(torch::device(if torch::cuda::is_available() { "cuda" } else { "mps" }))
                    .uniform_()
                    .to_vec::<f32>()
            };
            torch::manual_seed(3);
            let first = on_gpu();
            torch::manual_seed(3);
            assert_eq!(on_gpu(), first);
        }
    }),
    ("a loader with workers", || {
        let data = TensorDataset::new([Tensor::from_slice(&[1i64, 2, 3, 4], [4])]);
        let opts = DataLoaderOpts { batch_size: Some(2), num_workers: 2, ..Default::default() };
        let batches: Vec<Vec<i64>> =
            DataLoader::new(data, opts).iter().map(|[x]| x.to_vec()).collect();
        assert_eq!(batches, [[1, 2], [3, 4]]);
    }),
    ("a loader with a list", || {
        let opts = DataLoaderOpts { batch_size: Some(3), shuffle: true, ..Default::default() };
        let loader = DataLoader::new(List(vec![1i64, 2, 3]), opts);
        assert_eq!(loader.iter().next().unwrap().sum().item().to_long(), 6);
    }),
    ("a file", || {
        let mut file = Vec::new();
        torch::save_to(Dict::from([("x", IValue::from(1.5))]), &mut file);
        let value = torch::load_from(std::io::Cursor::new(file));
        assert_eq!(value["x"].to_double(), 1.5);
    }),
    ("a device", || {
        let result = Tensor::from_slice(&[1f32], [1])
            .try_to(torch::device(if torch::cuda::is_available() { "cuda" } else { "mps" }));
        match torch::mps::is_available() || torch::cuda::is_available() {
            true => assert_eq!(result.unwrap().to_vec::<f32>(), [1.0]),
            false => assert_eq!(result.unwrap_err().kind(), torch::ErrorKind::NotImplemented),
        }
    }),
    ("many threads at once", || {
        let start = Barrier::new(16);
        std::thread::scope(|scope| {
            for i in 0..16 {
                let start = &start;
                scope.spawn(move || {
                    let x = Tensor::from_slice(&[i as f32], [1]);
                    start.wait();
                    match i % 4 {
                        0 => x.requires_grad_().exp().backward(),
                        1 => assert_eq!((&x + &x).to_vec::<f32>(), [2.0 * i as f32]),
                        2 => assert!(x.grad_fn().is_none()),
                        _ => assert!(Parameter::new(x).exp().requires_grad()),
                    }
                });
            }
        });
    }),
    ("the function for other languages", || {
        torch::register();
        torch::register();
        assert_eq!(torch::ones([2]).sum().item().to_double(), 2.0);
    }),
];

#[test]
fn nothing_has_to_be_called_first() {
    if let Ok(name) = std::env::var(CASE) {
        let (_, case) = CASES.iter().find(|(case, _)| *case == name).expect("the case exists");
        return case();
    }
    let program = std::env::current_exe().unwrap();
    let start = |name| Command::new(&program).env(CASE, name).output().unwrap();
    std::thread::scope(|scope| {
        for (name, _) in CASES {
            scope.spawn(move || {
                let output = start(name);
                let text = String::from_utf8_lossy(&output.stderr).into_owned()
                    + &String::from_utf8_lossy(&output.stdout);
                assert!(output.status.success(), "{name} does not work as the first use:\n{text}");
            });
        }
    });
}
