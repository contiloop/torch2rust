// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/AutogradState.h (missing: graph_exec_group, view_replay_enabled)
//   ported  c10/core/AutogradState.cpp

//! What a thread wants autograd to do.

use std::cell::Cell;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutogradState {
    pub grad_mode: bool,
    pub inference_mode: bool,
    pub fw_grad_mode: bool,
    pub multithreading_enabled: bool,
}

thread_local! {
    static STATE: Cell<AutogradState> = const {
        Cell::new(AutogradState {
            grad_mode: true,
            inference_mode: false,
            fw_grad_mode: true,
            multithreading_enabled: true,
        })
    };
}

impl AutogradState {
    #[inline]
    pub fn get_tls_state() -> AutogradState {
        STATE.get()
    }

    pub fn set_tls_state(state: AutogradState) {
        STATE.set(state);
    }
}
