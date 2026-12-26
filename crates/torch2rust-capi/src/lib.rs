// SPDX-License-Identifier: BSD-3-Clause

//! # torch2rust: PyTorch 2.12.1 in pure Rust, for programs in C
//!
//! ```c
//! #include <stdio.h>
//! #include "torch2rust.h"
//!
//! int main(void) {
//!     float numbers[] = {1, 2, 3, 4};
//!     int64_t sizes[] = {2, 2};
//!     t2r_tensor *x = NULL, *y = NULL;
//!     t2r_status status =
//!         t2r_tensor_from_data(numbers, sizeof numbers, sizes, 2, T2R_FLOAT32, &x);
//!     if (status == T2R_OK) status = t2r_matmul(x, x, &y);
//!     if (status == T2R_OK) status = t2r_tensor_to_data(y, T2R_FLOAT32, numbers, sizeof numbers);
//!     if (status == T2R_OK) {
//!         printf("%g %g\n%g %g\n", numbers[0], numbers[1], numbers[2], numbers[3]);
//!     } else {
//!         fprintf(stderr, "error %d: %s\n", (int)status, t2r_last_error());
//!     }
//!     t2r_tensor_free(x);
//!     t2r_tensor_free(y);
//!     return status;
//! }
//! ```
//!
//! The repository has a complete program in examples/c/mnist_mlp.c, which trains a network.
//!
//! ## Compiling
//!
//! With the folder of the download as DIR, which has include/ and lib/:
//!
//! ```text
//! cc -std=c11 -IDIR/include program.c -LDIR/lib -ltorch2rust_c -Wl,-rpath,DIR/lib -o program
//! ```
//!
//! The program finds the dynamic library through the rpath, so DIR has to be an absolute path there. If the
//! library stands in a folder lib next to the program, use @executable_path/lib on macOS and '$ORIGIN/lib' on
//! Linux instead of DIR/lib. A program with the static library runs alone, but the static library needs those
//! of the system. On Linux, that of C++ is among them, because the experiment with GPUs of NVIDIA brings LLVM:
//!
//! ```text
//! macOS: cc -std=c11 -IDIR/include program.c DIR/lib/libtorch2rust_c.a -framework Metal \
//!            -framework Foundation -framework CoreFoundation -framework IOKit -lobjc -liconv -o program
//! Linux: cc -std=c11 -IDIR/include program.c DIR/lib/libtorch2rust_c.a \
//!            -lstdc++ -lm -ldl -lpthread -o program
//! ```
//!
//! ## Rules
//!
//! - **Ownership.** The program owns every pointer that a function writes to its last arguments, and frees it
//!   once with the function that the comment names. All of these accept NULL. No function takes an argument
//!   away: what a program passes still belongs to it, and it can be freed as soon as the function has
//!   returned.
//! - **Pointers.** A pointer is NULL only where the comment allows it. NULL elsewhere is an error, and so is a
//!   number that stands for nothing. What a library in C cannot notice is a pointer to something else, one that
//!   was freed already, or a length that is too large.
//! - **Lists.** A list is a pointer and the number of its items, `name` and `name_len`. For no items the
//!   pointer can be NULL.
//! - **Threads.** All handles can be used by several threads at the same time, also the same one, as long as
//!   none of them frees it. Which of two changes to a tensor comes first is not determined. The message of
//!   t2r_last_error() and the switch of t2r_set_grad_enabled() belong to their thread.
//! - **Names.** Everything begins with t2r_ or T2R_. An operator has the name that it has in PyTorch.
//! - **Versions.** A program works with a library that has the T2R_ABI_VERSION with which it was compiled,
//!   whatever t2r_version() says. The number is raised whenever something changes that a program could have
//!   used.
#![allow(non_camel_case_types, reason = "the types have the names that C has")]
#![allow(non_snake_case, reason = "so have some arguments")]
#![allow(clippy::missing_safety_doc, reason = "the rules for all functions are above")]
#![allow(clippy::too_many_arguments, reason = "C has no optional arguments")]

#[doc(hidden)]
pub mod autograd;
#[doc(hidden)]
pub mod device;
#[doc(hidden)]
pub mod error;
mod get;
#[doc(hidden)]
pub mod give;
#[doc(hidden)]
pub mod layers;
#[doc(hidden)]
pub mod losses;
#[doc(hidden)]
pub mod module;
#[doc(hidden)]
pub mod operators;
#[doc(hidden)]
pub mod optim;
#[doc(hidden)]
pub mod random;
#[doc(hidden)]
pub mod safetensors;
#[doc(hidden)]
pub mod tensor;
#[doc(hidden)]
pub mod types;

use std::ffi::{CStr, c_char};

/// The version of this interface.
pub const T2R_ABI_VERSION: u32 = 1;

/// The T2R_ABI_VERSION of the library that the program has found.
#[unsafe(no_mangle)]
pub extern "C" fn t2r_abi_version() -> u32 {
    T2R_ABI_VERSION
}

/// The version of torch2rust, such as "0.1.0". The text belongs to the library.
#[unsafe(no_mangle)]
pub extern "C" fn t2r_version() -> *const c_char {
    const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
    match CStr::from_bytes_with_nul(VERSION.as_bytes()) {
        Ok(version) => version.as_ptr(),
        Err(_) => c"".as_ptr(),
    }
}
