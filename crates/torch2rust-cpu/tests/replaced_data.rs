// SPDX-License-Identifier: BSD-3-Clause

//! Operators on a tensor whose data another thread replaces by data of another shape. Each call sees either of
//! them, and an error is one that the call has with one of them, or says that another thread replaced the data
//! while the call was running (`c10/core/arguments.rs`). It never reaches memory outside of its tensors,
//! which would end this program or give numbers that are in neither.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use torch2rust_aten::{Tensor, functions};
use torch2rust_c10::Result;

const ROWS: i64 = 1024;
const COLUMNS: i64 = 256;
const REPLACED: &str = "another thread has given a tensor of this operation another shape";
const TIME: Duration = Duration::from_millis(700);

/// Each test begins with this, whichever of them is the first.
fn ones(sizes: impl AsRef<[i64]>) -> Tensor {
    torch2rust_cpu::register();
    functions::ones(sizes.as_ref())
}

fn zeros(sizes: &[i64]) -> Tensor {
    ones(sizes).mul_scalar(0.0).to(torch2rust_c10::ScalarType::Long)
}

/// Ends the thread that replaces the data, also if the test fails. The test would wait for it forever otherwise.
struct Ends<'a>(&'a AtomicBool);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Every element of a result has to be `expected`.
fn race(operator: impl Fn(&Tensor) -> Result<Tensor>, expected: f32) {
    let (large, small, x) = (ones([ROWS, COLUMNS]), ones([1, 1]), ones([ROWS, COLUMNS]));
    let is_over = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !is_over.load(Ordering::Relaxed) {
                x.set_data(&small);
                x.set_data(&large);
                // Leaves a moment in which calls can succeed.
                std::thread::yield_now();
            }
        });
        let _ends = Ends(&is_over);
        let start = Instant::now();
        while start.elapsed() < TIME {
            match operator(&x) {
                Ok(result) => {
                    assert!(result.to_vec::<f32>().iter().all(|value| *value == expected))
                }
                Err(error) if error.message().starts_with(REPLACED) => {}
                // The operator has this one with the small matrix as well.
                Err(error) => {
                    let expected = operator(&small).unwrap_err();
                    assert_eq!(error.message(), expected.message());
                }
            }
        }
    });
    x.set_data(&large);
    assert!(operator(&x).is_ok());
}

#[test]
fn gather() {
    let index = zeros(&[ROWS, 1]);
    race(|x| x.try_gather(1, &index), 1.0);
}

#[test]
fn index_select() {
    let index = zeros(&[ROWS]);
    race(|x| x.try_index_select(0, &index), 1.0);
}

#[test]
fn layer_norm() {
    race(|x| functions::try_layer_norm(x, [COLUMNS]), 0.0);
}

#[test]
fn matrix_product() {
    let other = ones([COLUMNS, 2]);
    race(|x| x.try_mm(&other), COLUMNS as f32);
}

#[test]
fn elementwise() {
    let other = ones([ROWS, COLUMNS]);
    race(|x| x.try_mul(&other), 1.0);
}

#[test]
fn sum() {
    race(|x| x.try_softmax(1)?.try_sum_dim_intlist(1)?.try_round(), 1.0);
}

#[test]
fn foreign_release_can_read_another_tensor() {
    use torch2rust_c10::{DataPtr, DeviceType, Storage};

    let other = ones([1]);
    let (sent, received) = std::sync::mpsc::channel();
    // SAFETY: the storage is empty. Its release function only reads a separate tensor.
    let data = unsafe {
        DataPtr::external(std::ptr::null_mut(), 0, DeviceType::CPU.into(), move || {
            other.with_data(|values: &[f32]| sent.send(values.len()).unwrap());
        })
    };
    let borrowed = Storage::new(0, data, None, false).unwrap();
    let worker = std::thread::spawn(move || drop(borrowed));
    assert_eq!(received.recv_timeout(Duration::from_secs(10)).unwrap(), 1);
    worker.join().unwrap();
}
