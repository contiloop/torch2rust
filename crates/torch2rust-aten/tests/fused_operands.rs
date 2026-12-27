// SPDX-License-Identifier: BSD-3-Clause

//! Check the actual operands before submitting a command. No test launches an aliasing kernel.

use torch2rust_aten::{Tensor, native::foreach_utils::with_fused_operands};
use torch2rust_c10::Access;
use torch2rust_parity::reference;

#[test]
fn broadcast_numbers_are_disjoint_from_every_write() {
    reference::register();
    let vector = || Tensor::from_slice(&[1f32; 16], [16]);
    let params = [vector(), vector()];
    let grads = [vector(), vector()];
    let sums = [vector(), vector()];
    let read_only = Tensor::from_slice(&[0.25f32], []);
    for source in [&params, &grads, &sums] {
        let steps = [source[0].narrow(0, 7, 1), source[0].narrow(0, 0, 1)];
        let rate = [source[1].narrow(0, 15, 1)];
        let lists =
            [(&params[..], Access::Write), (&grads[..], Access::Write), (&sums[..], Access::Write)];
        with_fused_operands(
            &lists,
            &[&steps, &rate, std::slice::from_ref(&read_only)],
            |entries| {
                assert_eq!(entries.len(), 2);
                for entry in entries {
                    for i in 3..6 {
                        let number = entry.meta(i).storage()?;
                        assert_eq!(entry.access(i), Access::Read);
                        for writer in entries {
                            for j in 0..3 {
                                assert!(!number.is_alias_of(writer.meta(j).storage()?));
                            }
                        }
                    }
                    assert!(entry.meta(5).storage()?.is_alias_of(&read_only.storage()));
                }
                assert!(entries[0].meta(4).storage()?.is_alias_of(entries[1].meta(4).storage()?));
                Ok(())
            },
        )
        .unwrap();
    }
}

#[test]
fn invalid_scalar_shape_does_not_reach_the_kernel() {
    reference::register();
    let params = [Tensor::from_slice(&[0f32; 4], [4])];
    let counts = [Tensor::from_slice(&[1f32; 2], [2])];
    let result = with_fused_operands(&[(&params, Access::Write)], &[&counts], |_| {
        panic!("multi-element step reached the fused kernel")
    });
    assert!(result.is_err());
}

#[test]
fn overlapping_outputs_are_not_bound_for_two_writes() {
    reference::register();
    let x = [Tensor::from_slice(&[1f32; 16], [16])];
    let outputs = [(&x[..], Access::Write), (&x[..], Access::Write)];
    with_fused_operands(&outputs, &[], |entries| {
        let row = &entries[0];
        assert!(!row.meta(0).storage()?.is_alias_of(row.meta(1).storage()?));
        Ok(())
    })
    .unwrap();
}

#[test]
fn a_broadcast_destination_fails_before_other_parameters_are_updated() {
    reference::register();
    let x = Tensor::from_slice(&[1f32], [1]);
    let expanded = torch2rust_aten::ops::expand::call(&x, &[4], false).unwrap();
    let params = [Tensor::from_slice(&[1f32; 4], [4]), expanded];
    let result = with_fused_operands(&[(&params, Access::Write)], &[], |_| {
        panic!("an internally overlapping output reached the kernel")
    });
    assert!(result.is_err());
}

#[test]
fn replacing_parameter_storage_cannot_change_which_numbers_need_a_snapshot() {
    reference::register();
    let make = || Tensor::from_slice(&[1f32; 4], [4]);
    let params = [make(), make()];
    let shared = make();
    let separate = make();
    let steps = [separate.narrow(0, 1, 1), shared.narrow(0, 2, 1)];
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for storage in [&shared, &separate].into_iter().cycle().take(4096) {
                params[0].set_data(storage);
            }
        });
        for _ in 0..1024 {
            with_fused_operands(&[(&params, Access::Write)], &[&steps], |rows| {
                let first = rows[0].meta(0).storage()?;
                for row in rows {
                    assert!(!first.is_alias_of(row.meta(1).storage()?));
                }
                Ok(())
            })
            .unwrap();
        }
    });
}
