// SPDX-License-Identifier: BSD-3-Clause

//! Connects the operators with the CPU, the GPUs and autograd, without a call by the user.
//!
//! The crates look for what is registered in [`torch2rust_c10::first_use`], and run the function noted
//! there before the first operator. The loader of the operating system calls [`note`] before `main`, or
//! while it loads a shared library, because a static with its address stands in the list of functions
//! for that. `#[used]` keeps the static in every program that names this crate, although nothing refers
//! to it.

use torch2rust_c10::register_on_first_use;

/// Registers the CPU, the GPUs and autograd.
///
/// Programs and shared libraries in Rust need no call, because this happens by itself at the first use.
/// It is for the two cases without that mechanism: a static library that a linker for another language
/// takes apart, and systems other than macOS, Linux and their relatives. Later calls do nothing.
pub fn register() {
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    torch2rust_gpu::register();
}

extern "C" fn note() {
    register_on_first_use(register);
}

// SAFETY: the sections hold addresses of functions that the loader calls once, with the C calling
// convention. `note` needs nothing that `main` sets up first: it stores an address.
#[allow(unsafe_code, reason = "Rust has no other way to run code before the first use")]
#[cfg_attr(target_vendor = "apple", unsafe(link_section = "__DATA,__mod_init_func,mod_init_funcs"))]
#[cfg_attr(all(unix, not(target_vendor = "apple")), unsafe(link_section = ".init_array"))]
#[used]
static NOTE_WHEN_LOADED: extern "C" fn() = note;
