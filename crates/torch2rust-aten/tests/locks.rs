// SPDX-License-Identifier: BSD-3-Clause

//! Operators on the same memory from several threads. No call may hang, and every kernel call must
//! see and leave the memory as a whole.

mod common;

use common::random::Choices;
use common::within;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use torch2rust_aten::{Tensor, TensorIteratorConfig, functions};

const LIMIT: Duration = Duration::from_secs(60);
const LENGTH: usize = 64;

fn filled(value: f32) -> Tensor {
    common::reference::register();
    Tensor::from_slice(&[value; LENGTH], [LENGTH as i64])
}

fn is_uniform(values: &[f32]) -> bool {
    values.iter().all(|value| *value == values[0])
}

#[test]
fn a_tensor_can_be_every_operand() {
    within(LIMIT, || {
        let x = filled(1.0);
        x.add_(&x).mul_(&x);
        functions::add_out(&x, &x, &x);
        assert_eq!(x.to_vec::<f32>(), [8.0; LENGTH]);
        x.copy_(&x);
        let (front, back) = (x.narrow(0, 0, 32), x.narrow(0, 32, 32));
        front.add_(&back);
        back.sub_(&back);
        assert_eq!((front.to_vec::<f32>(), back.to_vec::<f32>()), (vec![16.0; 32], vec![0.0; 32]));
    });
}

#[test]
fn overlapping_views_fail_and_do_not_hang() {
    within(LIMIT, || {
        let x = filled(1.0);
        let (a, b) = (x.narrow(0, 0, 60), x.narrow(0, 4, 60));
        assert!(a.try_add_(&b).is_err() && a.try_copy_(&b).is_err());
        assert_eq!(a.add(&b).to_vec::<f32>(), [2.0; 60]);
    });
}

/// Every operator keeps all elements of a tensor equal, so a reader that finds different ones has
/// seen a kernel in the middle of its work. The operands come in every order, which would lead to a
/// deadlock if locks were taken one by one.
#[test]
fn threads_share_tensors() {
    within(LIMIT, || {
        let tensors: Vec<Tensor> = (0..4).map(|i| filled(i as f32)).collect();
        std::thread::scope(|scope| {
            for seed in 0..8 {
                let tensors = &tensors;
                scope.spawn(move || {
                    let mut choices = Choices::new(seed);
                    for _ in 0..1500 {
                        let mut pick = || &tensors[choices.below(tensors.len())];
                        let (a, b, c) = (pick(), pick(), pick());
                        match choices.below(7) {
                            0 => drop(a.add_(b)),
                            1 => drop(a.copy_(b)),
                            2 => drop(functions::add_out(b, c, a)),
                            3 => assert!(is_uniform(&a.add(b).to_vec::<f32>())),
                            4 => drop(a.fill__scalar(choices.below(9) as f32)),
                            5 => a.with_data_mut(|x: &mut [f32]| {
                                assert!(is_uniform(x));
                                x.iter_mut().for_each(|x| *x += 1.0);
                            }),
                            _ => assert!(a.with_data(is_uniform)),
                        }
                    }
                });
            }
        });
    });
}

/// Views of one storage lock the same memory.
#[test]
fn threads_share_views() {
    within(LIMIT, || {
        let x = filled(0.0);
        std::thread::scope(|scope| {
            for part in 0..4 {
                let view = x.narrow(0, part * 16, 16);
                scope.spawn(move || {
                    for _ in 0..1000 {
                        view.add_(&view.mul_scalar(0.0)).add__scalar(1.0);
                    }
                });
            }
        });
        assert_eq!(x.to_vec::<f32>(), [1000.0; LENGTH]);
    });
}

/// A reader and a writer of the metadata.
#[test]
fn threads_resize_a_tensor_that_others_read() {
    within(LIMIT, || {
        let x = filled(1.0);
        let is_done = Arc::new(AtomicBool::new(false));
        let reader = {
            let (x, is_done) = (x.shallow_clone(), Arc::clone(&is_done));
            std::thread::spawn(move || {
                while !is_done.load(Ordering::Relaxed) {
                    let sum: f32 = x.add_scalar(0.0).to_vec::<f32>().iter().sum();
                    assert!(sum == 64.0 || sum == 16.0, "{sum}");
                }
            })
        };
        for _ in 0..2000 {
            x.resize_([4, 4]);
            x.resize_([64]);
        }
        is_done.store(true, Ordering::Relaxed);
        reader.join().unwrap();
    });
}

/// A kernel may use threads while the one that called it holds the locks.
#[test]
fn a_kernel_can_use_threads() {
    within(LIMIT, || {
        let (x, y) = (filled(1.0), filled(0.0));
        TensorIteratorConfig::unary_op(Some(&y), &x)
            .build()
            .unwrap()
            .run(|iterator| {
                let locked = iterator.lock()?;
                let nest = &*locked;
                std::thread::scope(|scope| {
                    for part in 0..4 {
                        scope.spawn(move || {
                            nest.serial_for_each(part * 16..(part + 1) * 16, |ptrs, _, size, _| {
                                let (to, from) = (ptrs[0].cast::<f32>(), ptrs[1].cast::<f32>());
                                for i in 0..size as usize {
                                    // SAFETY: both are contiguous and locked, and no other thread
                                    // has this part.
                                    unsafe { to.add(i).write(from.add(i).read() + 1.0) };
                                }
                            });
                        });
                    }
                });
                Ok(())
            })
            .unwrap();
        assert_eq!(y.to_vec::<f32>(), [2.0; LENGTH]);
    });
}
