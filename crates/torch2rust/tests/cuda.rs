// SPDX-License-Identifier: BSD-3-Clause

//! What a program sees of the experimental device `cuda` that asks for a GPU as programs in Python do. The tests
//! of `torch2rust-gpu` have the other cases.

use torch2rust as torch;

#[test]
fn a_program_that_prefers_cuda_does_not_get_it_by_accident() {
    let name = if torch::cuda::is_available() { "cuda" } else { "cpu" };
    assert_eq!(name, "cpu");
    let x = torch::ones([2, 2]).to(torch::device(name));
    assert_eq!(x.sum().item().to_double(), 4.0);

    let is_built = torch::backends::cuda::is_built();
    assert_eq!(is_built, cfg!(feature = "cuda"));
    let error = x.try_to(torch::device("cuda")).unwrap_err();
    assert_eq!(error.kind(), torch::ErrorKind::Assertion);
    let hint = if is_built { "TORCH2RUST_EXPERIMENTAL_CUDA=1" } else { "Cargo feature `cuda`" };
    assert!(error.message().contains(hint), "{error}");
    assert_eq!(torch::cuda::try_enable_experimental().is_ok(), is_built);
}
