// SPDX-License-Identifier: BSD-3-Clause

//! Reading and writing `.pt` and safetensors files.
//!
//! - [`save`] and [`load`] exchange any [`torch2rust_aten::IValue`] with `torch.save` and `torch.load`.
//! - [`save_file`] and [`load_file`] exchange named tensors with the package `safetensors`.
//!
//! Every function exists twice: `load(path)` panics with the message, and `try_load(path)` returns the
//! error.
//!
//! Files are not trusted. Neither format can run code here. Every size and position in a file is
//! compared with the file itself before memory is reserved, and what a file can make the reader do is
//! limited by its size.
#![forbid(unsafe_code)]

mod atomic_file;
mod caffe2;
pub mod safetensors;
mod torch;

pub use safetensors::{
    LoadFileOpts, SaveFileOpts, load_file, load_file_opts, save_file, save_file_opts,
    try_load_file, try_load_file_opts, try_save_file, try_save_file_opts,
};
pub use torch::serialization::{
    LoadOpts, MapLocation, load, load_from, load_from_opts, load_opts, save, save_to, try_load,
    try_load_from, try_load_from_opts, try_load_opts, try_save, try_save_to,
};
