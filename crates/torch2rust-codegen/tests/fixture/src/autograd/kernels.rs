// SPDX-License-Identifier: BSD-3-Clause

//! The kernels that are written by hand (`torch/csrc/autograd/VariableTypeManual.cpp`), and the
//! registration of all.

use super::variable::Factory;
use super::{ManualADInplaceOrViewKernels, ManualAutogradKernels};
use crate::aten;
use std::sync::Once;
use torch2rust_c10::{Error, set_autograd_meta_factory, torch_error};

fn missing(name: &str) -> Error {
    torch_error!(NotImplemented, "the fixture has no autograd kernel for {name}")
}

/// Registers the kernels of the CPU and of autograd. Only the first call has an effect.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        set_autograd_meta_factory(&Factory);
        aten::kernels::register();
        super::register(
            ManualAutogradKernels {
                copy_: |_, _, _, _| Err(missing("copy_")),
                detach: |_, _| Err(missing("detach")),
                detach_: |_, _| Err(missing("detach_")),
                resize_as_: |_, _, _, _| Err(missing("resize_as_")),
                resize_: |_, _, _, _| Err(missing("resize_")),
            },
            ManualADInplaceOrViewKernels {
                copy_: |_, _, _, _| Err(missing("copy_")),
                detach: |_, _| Err(missing("detach")),
                resize_as_: |_, _, _, _| Err(missing("resize_as_")),
                resize_: |_, _, _, _| Err(missing("resize_")),
            },
        );
    });
}
