// SPDX-License-Identifier: BSD-3-Clause

//! The pinned PyTorch version and the rule that selects the files to port.
//! Every other place that needs these values reads them here.

use crate::util::{capture, root};
use std::path::{Path, PathBuf};

pub const TAG: &str = "v2.12.1";
pub const COMMIT: &str = "7269437d655783a26cba32aa88195b741ff496aa";
pub const URL: &str = "https://github.com/pytorch/pytorch";

/// Folders fetched for reading while porting. The list of files covers the whole repository.
pub const CHECKOUT: &[&str] = &[
    "aten/src/ATen",
    "c10",
    "caffe2/serialize",
    "tools/autograd",
    // Cone mode includes the files directly in torch/ (including _lobpcg and _lowrank).
    "torch/_refs",
    "torch/accelerator",
    "torch/amp",
    "torch/autograd",
    "torch/backends",
    "torch/cpu",
    "torch/csrc/api",
    "torch/csrc/autograd",
    "torch/csrc/jit/passes",
    "torch/csrc/tensor",
    "torch/csrc/utils",
    "torch/cuda",
    "torch/distributions",
    "torch/fft",
    "torch/linalg",
    "torch/mps",
    "torch/nn",
    "torch/optim",
    "torch/signal",
    "torch/sparse",
    "torch/special",
    "torch/testing",
    "torch/utils",
    "torchgen",
];

const EXTENSIONS: &[&str] = &[
    "cpp", "cc", "c", "h", "hpp", "cu", "cuh", "mm", "m", "metal", "py", "pyi", "yaml", "glsl",
    "S", "in",
];

const EXCLUDED_TOP_FOLDERS: &[&str] = &[
    "test",
    "third_party",
    "docs",
    "benchmarks",
    ".ci",
    ".github",
    "scripts",
    "android",
    "ios",
    "binaries",
    "cmake",
    "mypy_plugins",
    ".circleci",
    ".devcontainer",
    ".claude",
];

pub fn source_dir() -> PathBuf {
    root().join(".cache/pytorch")
}

pub fn is_port_target(path: &str) -> bool {
    let in_excluded_folder =
        path.split_once('/').is_some_and(|(top, _)| EXCLUDED_TOP_FOLDERS.contains(&top));
    let extension = Path::new(path).extension().and_then(|e| e.to_str());
    !in_excluded_folder && extension.is_some_and(|e| EXTENSIONS.contains(&e))
}

/// Lists the port targets of the pinned commit from the fetched source.
pub fn list_from_source() -> Result<Vec<String>, String> {
    let dir = source_dir();
    let names =
        capture("git", &["-C", &dir.to_string_lossy(), "ls-tree", "-r", "--name-only", COMMIT])?;
    let mut files: Vec<String> =
        names.lines().filter(|path| is_port_target(path)).map(str::to_owned).collect();
    files.sort();
    Ok(files)
}
