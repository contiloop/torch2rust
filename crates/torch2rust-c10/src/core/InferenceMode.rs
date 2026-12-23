// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/InferenceMode.h
//   ported  c10/core/InferenceMode.cpp

//! A stricter form of disabled gradients: tensors made in it never take part in autograd.

use crate::dispatch_key_set::AUTOGRAD_DISPATCH_KEYSET;
use crate::local_dispatch_key_set::{
    ForceDispatchKeyGuard, LocalDispatchKeySet, tls_local_dispatch_key_set,
};
use crate::{AutogradState, DispatchKey};

/// Turns inference mode on or off until the guard is dropped. Turning it on turns gradients off,
/// and turning it off turns them on.
#[must_use = "the change ends when the guard is dropped"]
pub struct InferenceMode {
    previous: AutogradState,
    _keys: ForceDispatchKeyGuard,
}

impl InferenceMode {
    pub fn new(enabled: bool) -> InferenceMode {
        let previous = AutogradState::get_tls_state();
        AutogradState::set_tls_state(AutogradState {
            grad_mode: !enabled,
            inference_mode: enabled,
            fw_grad_mode: !enabled,
            multithreading_enabled: !enabled,
        });
        let LocalDispatchKeySet { included, excluded } = tls_local_dispatch_key_set();
        // The invariants of this state are in Note [Expected TLS state in InferenceMode] of the
        // original.
        let keys = if enabled {
            LocalDispatchKeySet {
                included: included.remove(DispatchKey::ADInplaceOrView),
                excluded: excluded | AUTOGRAD_DISPATCH_KEYSET,
            }
        } else {
            LocalDispatchKeySet {
                included: included.add(DispatchKey::ADInplaceOrView),
                excluded: excluded - AUTOGRAD_DISPATCH_KEYSET,
            }
        };
        InferenceMode { previous, _keys: ForceDispatchKeyGuard::new(keys) }
    }

    #[inline]
    pub fn is_enabled() -> bool {
        AutogradState::get_tls_state().inference_mode
    }
}

impl Drop for InferenceMode {
    fn drop(&mut self) {
        AutogradState::set_tls_state(self.previous);
    }
}
