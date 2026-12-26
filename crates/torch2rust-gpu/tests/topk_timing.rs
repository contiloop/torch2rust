// SPDX-License-Identifier: BSD-3-Clause

//! Run explicitly in release mode on a GPU. Waiting after each call
//! measures latency, including command submission but excluding compilation.

mod common;

use std::time::Instant;
use torch2rust_aten::{Tensor, ops};
use torch2rust_gpu::{cuda, mps};

#[test]
#[ignore = "manual GPU measurement"]
fn topk_million() {
    let Some(device) = common::gpu() else { return };
    let wait = if device.is_cuda() { cuda::synchronize } else { mps::synchronize };
    let data: Vec<f32> = (0..1_000_000u64).map(|i| ((i * 999_983) % 1_000_000) as f32).collect();
    let x = Tensor::from_vec(data, [1_000_000]).to(device);
    for k in [1, 10, 32] {
        let run = || {
            let result = ops::topk::call(&x, k, 0, true, true).unwrap();
            wait();
            result
        };
        for _ in 0..5 {
            run();
        }
        let mut times = Vec::new();
        for _ in 0..19 {
            let start = Instant::now();
            run();
            times.push(start.elapsed());
        }
        times.sort_unstable();
        let (v, i) = run();
        println!(
            "{device} k={k} median {:?} values {:?} indices {:?}",
            times[9],
            v.to_vec::<f32>(),
            i.to_vec::<i64>()
        );
    }
}
