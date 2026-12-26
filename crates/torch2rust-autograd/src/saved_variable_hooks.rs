// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/autograd/saved_variable_hooks.h

//! Thread-local stack of saved tensor hooks. A node retains the corresponding
//! unpack callback even if the context ends before backward.

use std::cell::RefCell;
use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_c10::{Result, torch_check};

pub type Unpack = Arc<dyn Fn() -> Result<Tensor> + Send + Sync>;
pub type Pack = Arc<dyn Fn(&Tensor) -> Result<Unpack> + Send + Sync>;
#[derive(Clone)]
enum Entry {
    Hooks(Pack),
    Disabled(String),
}
thread_local! {
    static STACK:RefCell<Vec<Entry>>=const{RefCell::new(Vec::new())};
}
pub fn push(pack: Pack) -> Result<()> {
    let disabled = STACK.with_borrow(|s| {
        s.iter().rev().find_map(|e| match e {
            Entry::Disabled(reason) => Some(reason.clone()),
            _ => None,
        })
    });
    if let Some(reason) = disabled {
        return Err(torch2rust_c10::torch_error!(Runtime, "{reason}"));
    }
    STACK.with_borrow_mut(|s| s.push(Entry::Hooks(pack)));
    Ok(())
}
pub fn disable(reason: String) -> Result<()> {
    torch_check!(
        !STACK.with_borrow(|s| s.iter().any(|e| matches!(e, Entry::Hooks(_)))),
        "{reason}"
    );
    STACK.with_borrow_mut(|s| s.push(Entry::Disabled(reason)));
    Ok(())
}
pub fn pop() {
    let old = STACK.with_borrow_mut(Vec::pop);
    drop(old);
}
pub(crate) fn pack(t: &Tensor) -> Result<Option<Unpack>> {
    let Some(Entry::Hooks(pack)) = STACK.with_borrow(|s| s.last().cloned()) else {
        return Ok(None);
    };
    let version = t.as_impl().current_version()?;
    let _guard = crate::no_grad();
    let unpack = pack(t)?;
    torch_check!(
        version == t.as_impl().current_version()?,
        "A saved tensor pack hook is modifying its input in place."
    );
    Ok(Some(unpack))
}
