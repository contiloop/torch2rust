// SPDX-License-Identifier: BSD-3-Clause

//! How tensors are printed. The tests in `python/tests/test_repr.py` compare the same code with PyTorch
//! for many more tensors; here the texts are those of PyTorch.

use torch2rust as torch;
use torch2rust::Tensor;

/// `{x}` and the options, which belong to the whole program and so to one test.
#[test]
fn a_tensor_shows_its_elements() {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, f32::INFINITY], [2, 2]);
    assert_eq!(x.to_string(), "tensor([[1., 2.],\n        [3., inf]])");
    assert_eq!(Tensor::from_slice(&[1i64, -20], [2]).to_string(), "tensor([  1, -20])");
    assert_eq!(Tensor::from_slice(&[true, false], [2]).to_string(), "tensor([ True, False])");
    assert_eq!(
        Tensor::from_slice(&[1e-5f32, 1.0], [2]).to_string(),
        "tensor([1.0000e-05, 1.0000e+00])"
    );
    assert_eq!(
        Tensor::from_slice(&[0.5f64], [1]).to_string(),
        "tensor([0.5000], dtype=torch.float64)"
    );
    assert_eq!(torch::zeros([0, 3]).to_string(), "tensor([], size=(0, 3))");
    assert_eq!(Tensor::from_slice(&[2.5f32], []).to_string(), "tensor(2.5000)");
    let long = torch::arange(1001).to_string();
    assert_eq!(long, "tensor([   0,    1,    2,  ...,  998,  999, 1000])");

    let leaf = torch::ones([2]).requires_grad_();
    assert_eq!(leaf.to_string(), "tensor([1., 1.], requires_grad=True)");
    assert_eq!((&leaf * &leaf).to_string(), "tensor([1., 1.], grad_fn=<MulBackward0>)");

    let opts = torch::PrintOpts { precision: 2, ..Default::default() };
    torch::set_printoptions(opts);
    let text = Tensor::from_slice(&[0.125f32, 3.0], [2]).to_string();
    torch::set_printoptions(torch::PrintOpts::default());
    assert_eq!(text, "tensor([0.12, 3.00])");
    assert!(!format!("{leaf:?}").contains("1."));
}
