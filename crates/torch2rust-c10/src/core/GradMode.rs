// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/GradMode.h
//   ported  c10/core/GradMode.cpp

//! Whether operations of this thread record gradients.

use crate::AutogradState;
use std::marker::PhantomData;

pub struct GradMode;

impl GradMode {
    #[inline]
    pub fn is_enabled() -> bool {
        AutogradState::get_tls_state().grad_mode
    }

    pub fn set_enabled(enabled: bool) {
        AutogradState::set_tls_state(AutogradState {
            grad_mode: enabled,
            ..AutogradState::get_tls_state()
        });
    }
}

/// Turns recording on or off until the guard is dropped.
#[must_use = "the change ends when the guard is dropped"]
pub struct AutoGradMode {
    previous: bool,
    not_send: PhantomData<*const ()>,
}

impl AutoGradMode {
    pub fn new(enabled: bool) -> AutoGradMode {
        let previous = GradMode::is_enabled();
        GradMode::set_enabled(enabled);
        AutoGradMode { previous, not_send: PhantomData }
    }

    /// `NoGradGuard`.
    pub fn no_grad() -> AutoGradMode {
        AutoGradMode::new(false)
    }
}

impl Drop for AutoGradMode {
    fn drop(&mut self) {
        GradMode::set_enabled(self.previous);
    }
}

/// Turns forward gradients on or off until the guard is dropped.
#[must_use = "the change ends when the guard is dropped"]
pub struct AutoFwGradMode {
    previous: bool,
    not_send: PhantomData<*const ()>,
}

fn set_fw_grad_mode(enabled: bool) {
    AutogradState::set_tls_state(AutogradState {
        fw_grad_mode: enabled,
        ..AutogradState::get_tls_state()
    });
}

impl AutoFwGradMode {
    pub fn new(enabled: bool) -> AutoFwGradMode {
        let previous = AutogradState::get_tls_state().fw_grad_mode;
        set_fw_grad_mode(enabled);
        AutoFwGradMode { previous, not_send: PhantomData }
    }
}

impl Drop for AutoFwGradMode {
    fn drop(&mut self) {
        set_fw_grad_mode(self.previous);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::InferenceMode;

    #[test]
    fn guards_nest_and_restore() {
        assert!(GradMode::is_enabled());
        {
            let _outer = AutoGradMode::no_grad();
            {
                let _inner = AutoGradMode::new(true);
                assert!(GradMode::is_enabled());
            }
            assert!(!GradMode::is_enabled());
            std::thread::spawn(|| assert!(GradMode::is_enabled())).join().unwrap();
        }
        assert!(GradMode::is_enabled());
        {
            let _inference = InferenceMode::new(true);
            assert!(InferenceMode::is_enabled() && !GradMode::is_enabled());
            {
                let _normal = InferenceMode::new(false);
                assert!(!InferenceMode::is_enabled() && GradMode::is_enabled());
            }
            assert!(InferenceMode::is_enabled());
        }
        assert!(!InferenceMode::is_enabled() && GradMode::is_enabled());
    }
}
