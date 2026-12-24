// SPDX-License-Identifier: BSD-3-Clause

//! The C interface, which has no counterpart in the original.
//!
//! [`functions`] writes a function in Rust with the C calling convention for every operator. The other
//! functions of the interface are written by hand in `torch2rust-capi`. [`source`] reads the signatures of
//! both from the Rust code, and [`header`] turns them into `torch2rust.h`, so a declaration cannot differ
//! from its function. [`calls`] writes the glue with which the tests call the operators from C.

pub mod calls;
pub mod functions;
pub mod header;
pub mod source;

use crate::{Codegen, Context, Error, Result, ensure};
use source::Source;
use std::path::Path;

/// The files of `torch2rust-capi` with functions for C, in the order in which the header has them.
const FILES: &[&str] = &[
    "lib.rs",
    "error.rs",
    "types.rs",
    "tensor.rs",
    "autograd.rs",
    "device.rs",
    "random.rs",
    "module.rs",
    "layers.rs",
    "losses.rs",
    "optim.rs",
    "safetensors.rs",
];

/// Everything that a program in C can use. `folder` has the code that is written by hand.
pub fn interface(folder: &Path, codegen: &Codegen) -> Result<Vec<Source>> {
    let mut sources = Vec::new();
    for name in FILES {
        let path = folder.join(name);
        let code = std::fs::read_to_string(&path)
            .map_err(|error| Error::new(format!("{}: {error}", path.display())))?;
        sources.push(Source::parse(&code).context(|| format!("in {name}"))?);
    }
    for entry in std::fs::read_dir(folder)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        let code = std::fs::read_to_string(folder.join(&name)).unwrap_or_default();
        ensure!(
            FILES.contains(&name.as_str()) || !code.contains("#[unsafe(no_mangle)]"),
            "{name} has functions for C, but is not in the list of crates/torch2rust-codegen/src/c/mod.rs"
        );
    }
    for (doc, with_names) in [(functions::SECTION, false), (functions::SECTION_WITH_NAMES, true)] {
        let mut source = Source::parse(&codegen.c_functions(with_names)?)?;
        source.doc = doc.lines().map(str::to_owned).collect();
        sources.push(source);
    }
    Ok(sources)
}
