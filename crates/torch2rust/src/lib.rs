// SPDX-License-Identifier: BSD-3-Clause
//! PyTorch ported to pure Rust.

/// Neural network modules, functional API and initialization.
pub mod nn {
    /// Makes a structure a [`trait@Module`].
    // This one writes `::torch2rust::nn`, so that programs need no other crate.
    pub use torch2rust_macros::Module;
    pub use torch2rust_nn::*;
}
