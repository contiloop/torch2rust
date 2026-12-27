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
