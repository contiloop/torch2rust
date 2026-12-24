// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/autograd/grad_mode.h
//   merged  torch/csrc/autograd/InferenceMode.h
//   partial torch/autograd/grad_mode.py (missing: decorators, set_multithreading_enabled, _force_original_view_tracking, _unsafe_preserve_version_counter)

//! Turns the recording of gradients on and off.
//!
//! Each function returns a guard. The change holds for the current thread until the guard is dropped.
//!
//! ```
//! # use torch2rust_aten::Tensor;
//! # torch2rust_autograd::register();
//! # torch2rust_parity::reference::register();
//! use torch2rust_autograd::no_grad;
//!
//! let x = Tensor::from_slice(&[1f32, 2.0], [2]).requires_grad_();
//! {
//!     let _guard = no_grad();
//!     assert!(!(&x * 2.0).requires_grad());
//! }
//! assert!((&x * 2.0).requires_grad());
//! ```
//!
//! `let _ = no_grad();` drops the guard at once and has no effect.

pub use torch2rust_c10::{AutoGradMode, GradMode, InferenceMode};

/// Whether operators record gradients now.
pub fn is_grad_enabled() -> bool {
    GradMode::is_enabled()
}

/// Whether the thread is in inference mode.
pub fn is_inference_mode_enabled() -> bool {
    InferenceMode::is_enabled()
}

/// Results of operators need no gradient, and operators remember nothing.
pub fn no_grad() -> AutoGradMode {
    AutoGradMode::new(false)
}

/// Records gradients again inside [`no_grad`]. It has no effect in [`inference_mode`].
pub fn enable_grad() -> AutoGradMode {
    AutoGradMode::new(true)
}

/// [`enable_grad`] or [`no_grad`].
pub fn set_grad_enabled(mode: bool) -> AutoGradMode {
    AutoGradMode::new(mode)
}

/// Like [`no_grad`], and tensors that are made meanwhile can never take part in recorded operators.
/// They do not count their changes, which saves a little time.
pub fn inference_mode() -> InferenceMode {
    InferenceMode::new(true)
}
