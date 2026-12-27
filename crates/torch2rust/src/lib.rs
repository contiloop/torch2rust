// SPDX-License-Identifier: BSD-3-Clause

//! PyTorch 2.12.1 in pure Rust: tensors, automatic differentiation, neural networks and optimizers, on
//! the CPU and on the GPU of a Mac.
//!
//! A program needs this crate and no other. Everything is where Python has it, so with
//! `use torch2rust as torch;` the paths are those of PyTorch: [`torch::randn`](randn()),
//! [`torch::nn::Linear`](nn::Linear), [`torch::optim::SGD`](optim::SGD),
//! [`torch::utils::data::DataLoader`](utils::data::DataLoader).
//!
//! # A training
//!
//! ```
//! use torch2rust as torch;
//!
//! use torch::nn::{self, Forward, Module, functional as F};
//! use torch::optim::{SGD, SGDOpts};
//! use torch::{Result, Tensor};
//!
//! // class Net(nn.Module)
//! #[derive(Module)]
//! struct Net {
//!     hidden: nn::Linear,
//!     output: nn::Linear,
//! }
//!
//! impl Forward<&Tensor> for Net {
//!     type Output = Tensor;
//!
//!     fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
//!         self.output.try_forward(&self.hidden.try_forward(x)?.try_tanh()?)
//!     }
//! }
//!
//! torch::manual_seed(0);
//! let x = torch::linspace(-1.0, 1.0, 100).unsqueeze(1);
//! let y = x.square();
//!
//! let model = Net { hidden: nn::Linear::new(1, 16), output: nn::Linear::new(16, 1) };
//! let mut optimizer = SGD::new(model.parameters(), SGDOpts { lr: 0.1, ..Default::default() });
//! let mut last = f64::INFINITY;
//! for step in 0..500 {
//!     optimizer.zero_grad();
//!     let loss = F::mse_loss(&model.forward(&x), &y);
//!     loss.backward();
//!     optimizer.step();
//!     if step % 100 == 0 {
//!         println!("step {step}: loss {:.4}", loss.item());
//!     }
//!     last = loss.item().to_double();
//! }
//! assert!(last < 0.02);
//! ```
//!
//! The repository has complete programs: `examples/rust/mnist_mlp` and `examples/rust/mnist_cnn` read the
//! digits of MNIST, the second with convolutions, and `examples/rust/char_gpt` trains a small language
//! model.
//!
//! # From Python to Rust
//!
//! Names, arguments, defaults, results and errors are those of PyTorch. Rust has no overloading and no
//! optional arguments, so one function of Python can have several names here:
//!
//! - **`f`** takes the arguments that Python requires.
//! - **`f_opts`** also takes the optional ones, in a structure with the name of the function and `Opts`.
//!   What it does not name has the default of PyTorch.
//! - **`try_f`** and **`try_f_opts`** return a [`Result`] where the others panic.
//! - A function with several forms, such as `x.sum()` and `x.sum(dim)`, adds to the name what PyTorch's
//!   `native_functions.yaml` calls the form: `sum` and `sum_dim_intlist`. An operator with a number
//!   instead of a second tensor ends with `_scalar`.
//! - As in Python, a function whose name ends with `_` changes its tensor.
//!
//! ```
//! use torch2rust as torch;
//! use torch::{RandnOpts, SumDimIntlistOpts, Tensor};
//!
//! // x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
//! let x = Tensor::from_slice(&[1f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
//! // noise = torch.randn(2, 3, dtype=torch.float64)
//! let noise =
//!     torch::randn_opts([2, 3], RandnOpts { dtype: Some(torch::float64), ..Default::default() });
//! // y = x @ x.T; z = 2 * x + 1
//! let (y, z) = (x.matmul(&x.t()), 2.0 * &x + 1.0);
//! // rows = x.sum(1, keepdim=True)
//! let opts = SumDimIntlistOpts { keepdim: true, ..Default::default() };
//! let rows = x.sum_dim_intlist_opts(1, opts);
//! assert_eq!((&rows.shape()[..], rows.to_vec::<f32>()), (&[2, 1][..], vec![6.0, 15.0]));
//! // x[0, 1:]
//! assert_eq!(x.i((0, 1..)).to_vec::<f32>(), [2.0, 3.0]);
//! // x.to(torch.int64), (x + noise).dtype
//! assert_eq!(x.to(torch::int64).to_vec::<i64>(), [1, 2, 3, 4, 5, 6]);
//! assert_eq!((&x + &noise).dtype(), torch::float64);
//! // x.max().item()
//! let largest: f64 = x.max().item().to_double();
//! assert_eq!(largest, 6.0);
//! // with torch.no_grad(): ...
//! {
//!     let _guard = torch::no_grad();
//!     x.mul__scalar(2.0);
//! }
//! # assert_eq!((y.numel(), z.numel()), (4, 6));
//! ```
//!
//! A [`Tensor`] is a handle, as in Python: [`x.shallow_clone()`](Tensor::shallow_clone) is the same
//! tensor again, and `x.clone()` copies the data, as it does in PyTorch.
//!
//! # Data types and devices
//!
//! The data types are constants with their names in Python, such as [`torch::float32`](float32) and
//! [`torch::int64`](int64). They are lower-case, which causes no warning in a program that writes them
//! with their path. Their type is [`ScalarType`], which is `torch.dtype`.
//!
//! [`torch::device("mps")`](device()) is a [`Device`]. [`Tensor::to`] and
//! [`Module::to`](nn::Module::to) take a device, a data type or a pair of both. `mps` is the GPU of a Mac
//! with an Apple processor and macOS 15 or later; [`backends::mps::is_available`] tells whether it is
//! there. An operator that a device does not have is an error; it is never computed on the CPU instead.
//!
//! `cuda`, for GPUs of NVIDIA, is an experiment. **Hardware testing is incomplete.** It is switched off
//! until you compile this crate with the feature `cuda` and your program also calls
//! [`cuda::enable_experimental`] or gets the environment variable `TORCH2RUST_EXPERIMENTAL_CUDA=1`. Before
//! that, [`cuda::is_available`] is `false`. It needs the CUDA Toolkit. See [`cuda`].
//!
//! # Errors
//!
//! `x.matmul(&y)` panics with the message of PyTorch when the shapes do not fit, like the operators `+`,
//! `-`, `*` and `/`. `x.try_matmul(&y)` returns the [`Error`], whose [`ErrorKind`] corresponds to the
//! exception in Python:
//!
//! ```
//! use torch2rust as torch;
//!
//! let error = torch::ones([2, 3]).try_matmul(&torch::ones([2, 3])).unwrap_err();
//! assert_eq!(error.kind(), torch::ErrorKind::Runtime);
//! assert_eq!(error.message(), "mat1 and mat2 shapes cannot be multiplied (2x3 and 2x3)");
//! ```
//!
//! [`nn::Forward`] asks for `try_forward`, in which `?` passes errors on. `forward` comes with it.
//!
//! # Threads
//!
//! Operators on large tensors use several threads, one for each fast core. [`set_num_threads`] changes
//! that. Tensors, modules and optimizers can be sent to other threads, and threads can share tensors:
//! an operator locks the memory that it uses. The guards of [`no_grad`] and [`inference_mode`] hold for
//! their own thread.
//!
//! # Files
//!
//! [`save`] and [`load`] exchange `.pt` files with `torch.save` and `torch.load`, and [`safetensors`] reads
//! and writes that format. A file cannot run code.
//!
//! ```
//! use torch2rust as torch;
//! use torch::nn::{Linear, Module};
//!
//! # let path = std::env::temp_dir().join(format!("torch2rust-{}.pt", std::process::id()));
//! let model = Linear::new(4, 2);
//! // torch.save(model.state_dict(), path)
//! torch::save(model.state_dict(), &path);
//! // model.load_state_dict(torch.load(path))
//! model.load_state_dict(torch::load(&path).to_dict());
//! # std::fs::remove_file(path).unwrap();
//! ```
//!
//! # What is missing
//!
//! This is the first stage of the port. Transposed convolutions and those over three dimensions are
//! missing. An embedding has no sparse gradients, and of the transformer there is the encoder, with which a
//! language model like GPT can be built, but no decoder. Learning rate schedulers, GPU complex arithmetic, quantized
//! numbers and distributed training are missing as well. An operator that has a name here but no
//! computation returns an error of the kind [`ErrorKind::NotImplemented`].
//!
//! # Printing
//!
//! `{x}` shows what `print(x)` shows in Python, as [`set_printoptions`] wants it. `{x:?}` shows the shape
//! and the type of a tensor but not its elements, which [`x.to_vec()`](Tensor::to_vec) returns.
//!
//! ```
//! use torch2rust as torch;
//!
//! let x = torch::arange(6).reshape([2, 3]).to(torch::float32) / 4;
//! assert_eq!(format!("{x}"), "tensor([[0.0000, 0.2500, 0.5000],\n        [0.7500, 1.0000, 1.2500]])");
//! ```
#![deny(unsafe_code)]

// The examples in the pages of the repository, which the package on crates.io does not have.
#[cfg(doctest)]
mod documentation {
    #[doc = include_str!("../../../README.md")]
    struct Readme;
    #[doc = include_str!("../../../docs-site/getting-started-rust.md")]
    struct GettingStarted;
    #[doc = include_str!("../../../docs-site/custom-gradients.md")]
    struct CustomGradients;
    #[doc = include_str!("../../../docs-site/saving-and-loading.md")]
    struct SavingAndLoading;
}

mod constants;
mod device;
mod registration;

#[doc(inline)]
pub use constants::{
    bfloat16, bool, cdouble, cfloat, chalf, channels_last, channels_last_3d, complex32, complex64,
    complex128, contiguous_format, double, float, float16, float32, float64, half, int, int8,
    int16, int32, int64, long, preserve_format, short, strided, uint8, uint16, uint32, uint64,
};
#[doc(inline)]
pub use device::{device, try_device};
pub use registration::register;

// Tensors and the operators of `torch`.
pub use torch2rust_aten::functions::{
    range, range_opts, range_step, range_step_opts, try_range, try_range_opts, try_range_step,
    try_range_step_opts,
};
pub use torch2rust_aten::lowrank::*;
pub use torch2rust_aten::options::{RangeOpts, RangeStepOpts};
#[doc(inline)]
pub use torch2rust_aten::torch::*;
#[doc(inline)]
pub use torch2rust_aten::{
    BackwardOpts, Dict, DictKey, Ellipsis, ExpandingArray, Generator, GeneratorOpts, IValue,
    IntArrayRef, NewAxis, OptionalExpandingArray, OptionalIntArrayRef, PrintOpts, Slice, Tensor,
    TensorHook, TensorIndex, ToOpts, set_printoptions, tensor_indexing::IntoTensorIndices,
    to::ToOptions,
};
#[doc(inline)]
pub use torch2rust_c10::{
    Complex, Device, DeviceType, Element, Error, ErrorKind, Layout, MemoryFormat, Result, Scalar,
    ScalarType, bf16, can_cast, f16, get_default_dtype, promote_types, set_default_dtype,
    try_set_default_dtype,
};

#[doc(inline)]
pub use random::{
    default_generator, get_rng_state, initial_seed, manual_seed, seed, set_rng_state,
    try_get_rng_state, try_manual_seed, try_seed, try_set_rng_state,
};
#[doc(inline)]
pub use torch2rust_aten::random;

#[doc(inline)]
pub use torch2rust_autograd::lobpcg::*;
#[doc(inline)]
pub use torch2rust_autograd::{
    enable_grad, inference_mode, is_grad_enabled, is_inference_mode_enabled, no_grad,
    set_grad_enabled,
};

#[doc(inline)]
pub use torch2rust_cpu::engine::{get_num_threads, set_num_threads, try_set_num_threads};

#[doc(inline)]
pub use torch2rust_serialize::{
    LoadOpts, MapLocation, load, load_from, load_from_opts, load_opts, save, save_to, try_load,
    try_load_from, try_load_from_opts, try_load_opts, try_save, try_save_to,
};

/// Automatic differentiation (`torch.autograd`).
///
/// ```
/// use torch2rust as torch;
///
/// let x = torch::ones([3]).requires_grad_();
/// let y = (&x * &x).sum();
/// // torch.autograd.grad(y, x)
/// let grads = torch::autograd::grad(&[y.shallow_clone()], &[x.shallow_clone()]);
/// assert_eq!(grads[0].to_vec::<f32>(), [2.0; 3]);
///
/// // y.backward() adds to x.grad
/// (&x * 3.0).sum().backward();
/// assert_eq!(x.grad().unwrap().to_vec::<f32>(), [3.0; 3]);
/// ```
pub mod autograd {
    pub use torch2rust_autograd::anomaly_mode::detect_anomaly;
    pub use torch2rust_autograd::custom_function::{Function, FunctionCtx, apply, try_apply};
    pub use torch2rust_autograd::forward_ad;
    #[doc(inline)]
    pub use torch2rust_autograd::{
        BackwardOpts, GradOpts, backward, backward_opts, enable_grad, grad, grad_opts,
        inference_mode, no_grad, set_grad_enabled, try_backward, try_backward_opts, try_grad,
        try_grad_opts,
    };
}

/// Special functions (`torch.special`).
pub mod special {
    pub use torch2rust_aten::functions::{
        special_airy_ai as airy_ai, special_bessel_j0 as bessel_j0, special_bessel_j1 as bessel_j1,
        special_bessel_y0 as bessel_y0, special_bessel_y1 as bessel_y1,
        special_modified_bessel_i0 as modified_bessel_i0,
        special_modified_bessel_i1 as modified_bessel_i1,
        special_modified_bessel_k0 as modified_bessel_k0,
        special_modified_bessel_k1 as modified_bessel_k1,
        special_scaled_modified_bessel_k0 as scaled_modified_bessel_k0,
        special_scaled_modified_bessel_k1 as scaled_modified_bessel_k1,
        special_spherical_bessel_j0 as spherical_bessel_j0, try_special_airy_ai as try_airy_ai,
        try_special_bessel_j0 as try_bessel_j0, try_special_bessel_j1 as try_bessel_j1,
        try_special_bessel_y0 as try_bessel_y0, try_special_bessel_y1 as try_bessel_y1,
        try_special_modified_bessel_i0 as try_modified_bessel_i0,
        try_special_modified_bessel_i1 as try_modified_bessel_i1,
        try_special_modified_bessel_k0 as try_modified_bessel_k0,
        try_special_modified_bessel_k1 as try_modified_bessel_k1,
        try_special_scaled_modified_bessel_k0 as try_scaled_modified_bessel_k0,
        try_special_scaled_modified_bessel_k1 as try_scaled_modified_bessel_k1,
        try_special_spherical_bessel_j0 as try_spherical_bessel_j0,
    };
    #[doc(inline)]
    pub use torch2rust_aten::functions::{
        special_chebyshev_polynomial_t as chebyshev_polynomial_t,
        special_chebyshev_polynomial_u as chebyshev_polynomial_u,
        special_chebyshev_polynomial_v as chebyshev_polynomial_v,
        special_chebyshev_polynomial_w as chebyshev_polynomial_w, special_entr as entr,
        special_erf as erf, special_erfc as erfc, special_erfcx as erfcx, special_erfinv as erfinv,
        special_exp2 as exp2, special_expit as expit, special_expm1 as expm1,
        special_hermite_polynomial_h as hermite_polynomial_h,
        special_hermite_polynomial_he as hermite_polynomial_he,
        special_laguerre_polynomial_l as laguerre_polynomial_l,
        special_legendre_polynomial_p as legendre_polynomial_p, special_log_ndtr as log_ndtr,
        special_log1p as log1p, special_ndtr as ndtr, special_ndtri as ndtri,
        special_round as round,
        special_shifted_chebyshev_polynomial_t as shifted_chebyshev_polynomial_t,
        special_shifted_chebyshev_polynomial_u as shifted_chebyshev_polynomial_u,
        special_shifted_chebyshev_polynomial_v as shifted_chebyshev_polynomial_v,
        special_shifted_chebyshev_polynomial_w as shifted_chebyshev_polynomial_w,
        special_sinc as sinc, try_special_chebyshev_polynomial_t as try_chebyshev_polynomial_t,
        try_special_chebyshev_polynomial_u as try_chebyshev_polynomial_u,
        try_special_chebyshev_polynomial_v as try_chebyshev_polynomial_v,
        try_special_chebyshev_polynomial_w as try_chebyshev_polynomial_w,
        try_special_entr as try_entr, try_special_erf as try_erf, try_special_erfc as try_erfc,
        try_special_erfcx as try_erfcx, try_special_erfinv as try_erfinv,
        try_special_exp2 as try_exp2, try_special_expit as try_expit,
        try_special_expm1 as try_expm1,
        try_special_hermite_polynomial_h as try_hermite_polynomial_h,
        try_special_hermite_polynomial_he as try_hermite_polynomial_he,
        try_special_laguerre_polynomial_l as try_laguerre_polynomial_l,
        try_special_legendre_polynomial_p as try_legendre_polynomial_p,
        try_special_log_ndtr as try_log_ndtr, try_special_log1p as try_log1p,
        try_special_ndtr as try_ndtr, try_special_ndtri as try_ndtri,
        try_special_round as try_round,
        try_special_shifted_chebyshev_polynomial_t as try_shifted_chebyshev_polynomial_t,
        try_special_shifted_chebyshev_polynomial_u as try_shifted_chebyshev_polynomial_u,
        try_special_shifted_chebyshev_polynomial_v as try_shifted_chebyshev_polynomial_v,
        try_special_shifted_chebyshev_polynomial_w as try_shifted_chebyshev_polynomial_w,
        try_special_sinc as try_sinc,
    };
    pub use torch2rust_aten::functions::{
        special_digamma as digamma, special_gammainc as gammainc, special_gammaincc as gammaincc,
        special_gammaln as gammaln, special_i0 as i0, special_i0e as i0e, special_i1 as i1,
        special_i1e as i1e, special_multigammaln as multigammaln, special_polygamma as polygamma,
        special_psi as psi, special_zeta as zeta, try_special_digamma as try_digamma,
        try_special_gammainc as try_gammainc, try_special_gammaincc as try_gammaincc,
        try_special_gammaln as try_gammaln, try_special_i0 as try_i0, try_special_i0e as try_i0e,
        try_special_i1 as try_i1, try_special_i1e as try_i1e,
        try_special_multigammaln as try_multigammaln, try_special_polygamma as try_polygamma,
        try_special_psi as try_psi, try_special_zeta as try_zeta,
    };
    pub use torch2rust_aten::functions::{
        special_log_softmax as log_softmax, special_log_softmax_opts as log_softmax_opts,
        special_logit as logit, special_logit_opts as logit_opts, special_logsumexp as logsumexp,
        special_logsumexp_opts as logsumexp_opts, special_round_opts as round_opts,
        special_softmax as softmax, special_softmax_opts as softmax_opts,
        special_xlog1py as xlog1py, special_xlogy as xlogy,
        try_special_log_softmax as try_log_softmax,
        try_special_log_softmax_opts as try_log_softmax_opts, try_special_logit as try_logit,
        try_special_logit_opts as try_logit_opts, try_special_logsumexp as try_logsumexp,
        try_special_logsumexp_opts as try_logsumexp_opts, try_special_round_opts as try_round_opts,
        try_special_softmax as try_softmax, try_special_softmax_opts as try_softmax_opts,
        try_special_xlog1py as try_xlog1py, try_special_xlogy as try_xlogy,
    };
    pub use torch2rust_aten::options::{
        SpecialLogSoftmaxOpts as LogSoftmaxOpts, SpecialLogitOpts as LogitOpts,
        SpecialLogsumexpOpts as LogsumexpOpts, SpecialRoundOpts as RoundOpts,
        SpecialSoftmaxOpts as SoftmaxOpts,
    };
}

/// Discrete Fourier transforms (`torch.fft`).
pub mod fft {
    pub use torch2rust_aten::functions::{
        fft_fft as fft, fft_fft_opts as fft_opts, fft_fft2 as fft2, fft_fft2_opts as fft2_opts,
        fft_fftfreq as fftfreq, fft_fftfreq_opts as fftfreq_opts, fft_fftn as fftn,
        fft_fftn_opts as fftn_opts, fft_fftshift as fftshift, fft_fftshift_opts as fftshift_opts,
        fft_hfft as hfft, fft_hfft_opts as hfft_opts, fft_hfft2 as hfft2,
        fft_hfft2_opts as hfft2_opts, fft_hfftn as hfftn, fft_hfftn_opts as hfftn_opts,
        fft_ifft as ifft, fft_ifft_opts as ifft_opts, fft_ifft2 as ifft2,
        fft_ifft2_opts as ifft2_opts, fft_ifftn as ifftn, fft_ifftn_opts as ifftn_opts,
        fft_ifftshift as ifftshift, fft_ifftshift_opts as ifftshift_opts, fft_ihfft as ihfft,
        fft_ihfft_opts as ihfft_opts, fft_ihfft2 as ihfft2, fft_ihfft2_opts as ihfft2_opts,
        fft_ihfftn as ihfftn, fft_ihfftn_opts as ihfftn_opts, fft_irfft as irfft,
        fft_irfft_opts as irfft_opts, fft_irfft2 as irfft2, fft_irfft2_opts as irfft2_opts,
        fft_irfftn as irfftn, fft_irfftn_opts as irfftn_opts, fft_rfft as rfft,
        fft_rfft_opts as rfft_opts, fft_rfft2 as rfft2, fft_rfft2_opts as rfft2_opts,
        fft_rfftfreq as rfftfreq, fft_rfftfreq_opts as rfftfreq_opts, fft_rfftn as rfftn,
        fft_rfftn_opts as rfftn_opts, try_fft_fft as try_fft, try_fft_fft_opts as try_fft_opts,
        try_fft_fft2 as try_fft2, try_fft_fft2_opts as try_fft2_opts,
        try_fft_fftfreq as try_fftfreq, try_fft_fftfreq_opts as try_fftfreq_opts,
        try_fft_fftn as try_fftn, try_fft_fftn_opts as try_fftn_opts,
        try_fft_fftshift as try_fftshift, try_fft_fftshift_opts as try_fftshift_opts,
        try_fft_hfft as try_hfft, try_fft_hfft_opts as try_hfft_opts, try_fft_hfft2 as try_hfft2,
        try_fft_hfft2_opts as try_hfft2_opts, try_fft_hfftn as try_hfftn,
        try_fft_hfftn_opts as try_hfftn_opts, try_fft_ifft as try_ifft,
        try_fft_ifft_opts as try_ifft_opts, try_fft_ifft2 as try_ifft2,
        try_fft_ifft2_opts as try_ifft2_opts, try_fft_ifftn as try_ifftn,
        try_fft_ifftn_opts as try_ifftn_opts, try_fft_ifftshift as try_ifftshift,
        try_fft_ifftshift_opts as try_ifftshift_opts, try_fft_ihfft as try_ihfft,
        try_fft_ihfft_opts as try_ihfft_opts, try_fft_ihfft2 as try_ihfft2,
        try_fft_ihfft2_opts as try_ihfft2_opts, try_fft_ihfftn as try_ihfftn,
        try_fft_ihfftn_opts as try_ihfftn_opts, try_fft_irfft as try_irfft,
        try_fft_irfft_opts as try_irfft_opts, try_fft_irfft2 as try_irfft2,
        try_fft_irfft2_opts as try_irfft2_opts, try_fft_irfftn as try_irfftn,
        try_fft_irfftn_opts as try_irfftn_opts, try_fft_rfft as try_rfft,
        try_fft_rfft_opts as try_rfft_opts, try_fft_rfft2 as try_rfft2,
        try_fft_rfft2_opts as try_rfft2_opts, try_fft_rfftfreq as try_rfftfreq,
        try_fft_rfftfreq_opts as try_rfftfreq_opts, try_fft_rfftn as try_rfftn,
        try_fft_rfftn_opts as try_rfftn_opts,
    };
    pub use torch2rust_aten::options::{
        FftFft2Opts as Fft2Opts, FftFftOpts as FftOpts, FftFftfreqOpts as FftfreqOpts,
        FftFftnOpts as FftnOpts, FftFftshiftOpts as FftshiftOpts, FftHfft2Opts as Hfft2Opts,
        FftHfftOpts as HfftOpts, FftHfftnOpts as HfftnOpts, FftIfft2Opts as Ifft2Opts,
        FftIfftOpts as IfftOpts, FftIfftnOpts as IfftnOpts, FftIfftshiftOpts as IfftshiftOpts,
        FftIhfft2Opts as Ihfft2Opts, FftIhfftOpts as IhfftOpts, FftIhfftnOpts as IhfftnOpts,
        FftIrfft2Opts as Irfft2Opts, FftIrfftOpts as IrfftOpts, FftIrfftnOpts as IrfftnOpts,
        FftRfft2Opts as Rfft2Opts, FftRfftOpts as RfftOpts, FftRfftfreqOpts as RfftfreqOpts,
        FftRfftnOpts as RfftnOpts,
    };
}

/// Linear algebra (`torch.linalg`).
pub mod linalg {
    #[doc(inline)]
    pub use torch2rust_aten::functions::{
        linalg_cholesky as cholesky, linalg_cholesky_ex as cholesky_ex,
        linalg_cholesky_ex_opts as cholesky_ex_opts, linalg_cholesky_opts as cholesky_opts,
        linalg_cond as cond, linalg_cond_opts as cond_opts, linalg_cond_p_str as cond_str,
        linalg_cross as cross, linalg_cross_opts as cross_opts, linalg_det as det,
        linalg_diagonal as diagonal, linalg_diagonal_opts as diagonal_opts, linalg_eig as eig,
        linalg_eigh as eigh, linalg_eigh_opts as eigh_opts, linalg_eigvals as eigvals,
        linalg_eigvalsh as eigvalsh, linalg_eigvalsh_opts as eigvalsh_opts,
        linalg_householder_product as householder_product, linalg_inv as inv,
        linalg_inv_ex as inv_ex, linalg_inv_ex_opts as inv_ex_opts,
        linalg_ldl_factor as ldl_factor, linalg_ldl_factor_ex as ldl_factor_ex,
        linalg_ldl_factor_ex_opts as ldl_factor_ex_opts, linalg_ldl_factor_opts as ldl_factor_opts,
        linalg_ldl_solve as ldl_solve, linalg_ldl_solve_opts as ldl_solve_opts,
        linalg_lstsq as lstsq, linalg_lstsq_opts as lstsq_opts, linalg_lu as lu,
        linalg_lu_factor as lu_factor, linalg_lu_factor_ex as lu_factor_ex,
        linalg_lu_factor_ex_opts as lu_factor_ex_opts, linalg_lu_factor_opts as lu_factor_opts,
        linalg_lu_opts as lu_opts, linalg_lu_solve as lu_solve,
        linalg_lu_solve_opts as lu_solve_opts, linalg_matmul as matmul,
        linalg_matrix_exp as matrix_exp, linalg_matrix_norm as matrix_norm_scalar,
        linalg_matrix_norm_opts as matrix_norm_scalar_opts,
        linalg_matrix_norm_str_ord as matrix_norm,
        linalg_matrix_norm_str_ord_opts as matrix_norm_opts, linalg_matrix_power as matrix_power,
        linalg_matrix_rank as matrix_rank_tol, linalg_matrix_rank_atol_rtol_float as matrix_rank,
        linalg_matrix_rank_atol_rtol_float_opts as matrix_rank_opts,
        linalg_matrix_rank_opts as matrix_rank_tol_opts, linalg_multi_dot as multi_dot,
        linalg_norm as norm, linalg_norm_opts as norm_opts, linalg_norm_ord_str as norm_str,
        linalg_norm_ord_str_opts as norm_str_opts, linalg_pinv as pinv_rcond,
        linalg_pinv_atol_rtol_float as pinv, linalg_pinv_atol_rtol_float_opts as pinv_opts,
        linalg_pinv_opts as pinv_rcond_opts, linalg_qr as qr, linalg_qr_opts as qr_opts,
        linalg_slogdet as slogdet, linalg_solve as solve, linalg_solve_ex as solve_ex,
        linalg_solve_ex_opts as solve_ex_opts, linalg_solve_opts as solve_opts,
        linalg_solve_triangular as solve_triangular,
        linalg_solve_triangular_opts as solve_triangular_opts, linalg_svd as svd,
        linalg_svd_opts as svd_opts, linalg_svdvals as svdvals,
        linalg_svdvals_opts as svdvals_opts, linalg_tensorinv as tensorinv,
        linalg_tensorinv_opts as tensorinv_opts, linalg_tensorsolve as tensorsolve,
        linalg_tensorsolve_opts as tensorsolve_opts, linalg_vander as vander,
        linalg_vander_opts as vander_opts, linalg_vecdot as vecdot,
        linalg_vecdot_opts as vecdot_opts, linalg_vector_norm as vector_norm,
        linalg_vector_norm_opts as vector_norm_opts, try_linalg_cholesky as try_cholesky,
        try_linalg_cholesky_ex as try_cholesky_ex,
        try_linalg_cholesky_ex_opts as try_cholesky_ex_opts,
        try_linalg_cholesky_opts as try_cholesky_opts, try_linalg_cond as try_cond,
        try_linalg_cond_opts as try_cond_opts, try_linalg_cond_p_str as try_cond_str,
        try_linalg_cross as try_cross, try_linalg_cross_opts as try_cross_opts,
        try_linalg_det as try_det, try_linalg_diagonal as try_diagonal,
        try_linalg_diagonal_opts as try_diagonal_opts, try_linalg_eig as try_eig,
        try_linalg_eigh as try_eigh, try_linalg_eigh_opts as try_eigh_opts,
        try_linalg_eigvals as try_eigvals, try_linalg_eigvalsh as try_eigvalsh,
        try_linalg_eigvalsh_opts as try_eigvalsh_opts,
        try_linalg_householder_product as try_householder_product, try_linalg_inv as try_inv,
        try_linalg_inv_ex as try_inv_ex, try_linalg_inv_ex_opts as try_inv_ex_opts,
        try_linalg_ldl_factor as try_ldl_factor, try_linalg_ldl_factor_ex as try_ldl_factor_ex,
        try_linalg_ldl_factor_ex_opts as try_ldl_factor_ex_opts,
        try_linalg_ldl_factor_opts as try_ldl_factor_opts, try_linalg_ldl_solve as try_ldl_solve,
        try_linalg_ldl_solve_opts as try_ldl_solve_opts, try_linalg_lstsq as try_lstsq,
        try_linalg_lstsq_opts as try_lstsq_opts, try_linalg_lu as try_lu,
        try_linalg_lu_factor as try_lu_factor, try_linalg_lu_factor_ex as try_lu_factor_ex,
        try_linalg_lu_factor_ex_opts as try_lu_factor_ex_opts,
        try_linalg_lu_factor_opts as try_lu_factor_opts, try_linalg_lu_opts as try_lu_opts,
        try_linalg_lu_solve as try_lu_solve, try_linalg_lu_solve_opts as try_lu_solve_opts,
        try_linalg_matmul as try_matmul, try_linalg_matrix_exp as try_matrix_exp,
        try_linalg_matrix_norm as try_matrix_norm_scalar,
        try_linalg_matrix_norm_opts as try_matrix_norm_scalar_opts,
        try_linalg_matrix_norm_str_ord as try_matrix_norm,
        try_linalg_matrix_norm_str_ord_opts as try_matrix_norm_opts,
        try_linalg_matrix_power as try_matrix_power, try_linalg_matrix_rank as try_matrix_rank_tol,
        try_linalg_matrix_rank_atol_rtol_float as try_matrix_rank,
        try_linalg_matrix_rank_atol_rtol_float_opts as try_matrix_rank_opts,
        try_linalg_matrix_rank_opts as try_matrix_rank_tol_opts,
        try_linalg_multi_dot as try_multi_dot, try_linalg_norm as try_norm,
        try_linalg_norm_opts as try_norm_opts, try_linalg_norm_ord_str as try_norm_str,
        try_linalg_norm_ord_str_opts as try_norm_str_opts, try_linalg_pinv as try_pinv_rcond,
        try_linalg_pinv_atol_rtol_float as try_pinv,
        try_linalg_pinv_atol_rtol_float_opts as try_pinv_opts,
        try_linalg_pinv_opts as try_pinv_rcond_opts, try_linalg_qr as try_qr,
        try_linalg_qr_opts as try_qr_opts, try_linalg_slogdet as try_slogdet,
        try_linalg_solve as try_solve, try_linalg_solve_ex as try_solve_ex,
        try_linalg_solve_ex_opts as try_solve_ex_opts, try_linalg_solve_opts as try_solve_opts,
        try_linalg_solve_triangular as try_solve_triangular,
        try_linalg_solve_triangular_opts as try_solve_triangular_opts, try_linalg_svd as try_svd,
        try_linalg_svd_opts as try_svd_opts, try_linalg_svdvals as try_svdvals,
        try_linalg_svdvals_opts as try_svdvals_opts, try_linalg_tensorinv as try_tensorinv,
        try_linalg_tensorinv_opts as try_tensorinv_opts, try_linalg_tensorsolve as try_tensorsolve,
        try_linalg_tensorsolve_opts as try_tensorsolve_opts, try_linalg_vander as try_vander,
        try_linalg_vander_opts as try_vander_opts, try_linalg_vecdot as try_vecdot,
        try_linalg_vecdot_opts as try_vecdot_opts, try_linalg_vector_norm as try_vector_norm,
        try_linalg_vector_norm_opts as try_vector_norm_opts,
    };
    #[doc(inline)]
    pub use torch2rust_aten::options::{
        LinalgCholeskyExOpts as CholeskyExOpts, LinalgCholeskyOpts as CholeskyOpts,
        LinalgCondOpts as CondOpts, LinalgCrossOpts as CrossOpts,
        LinalgDiagonalOpts as DiagonalOpts, LinalgEighOpts as EighOpts,
        LinalgEigvalshOpts as EigvalshOpts, LinalgInvExOpts as InvExOpts,
        LinalgLdlFactorExOpts as LdlFactorExOpts, LinalgLdlFactorOpts as LdlFactorOpts,
        LinalgLdlSolveOpts as LdlSolveOpts, LinalgLstsqOpts as LstsqOpts,
        LinalgLuFactorExOpts as LuFactorExOpts, LinalgLuFactorOpts as LuFactorOpts,
        LinalgLuOpts as LuOpts, LinalgLuSolveOpts as LuSolveOpts,
        LinalgMatrixNormOpts as MatrixNormScalarOpts, LinalgMatrixNormStrOrdOpts as MatrixNormOpts,
        LinalgMatrixRankAtolRtolFloatOpts as MatrixRankOpts,
        LinalgMatrixRankOpts as MatrixRankTolOpts, LinalgNormOpts as NormOpts,
        LinalgNormOrdStrOpts as NormStrOpts, LinalgPinvAtolRtolFloatOpts as PinvOpts,
        LinalgPinvOpts as PinvRcondOpts, LinalgQrOpts as QrOpts, LinalgSolveExOpts as SolveExOpts,
        LinalgSolveOpts as SolveOpts, LinalgSolveTriangularOpts as SolveTriangularOpts,
        LinalgSvdOpts as SvdOpts, LinalgSvdvalsOpts as SvdvalsOpts,
        LinalgTensorinvOpts as TensorinvOpts, LinalgTensorsolveOpts as TensorsolveOpts,
        LinalgVanderOpts as VanderOpts, LinalgVecdotOpts as VecdotOpts,
        LinalgVectorNormOpts as VectorNormOpts,
    };
}

/// Neural networks: modules, losses, functions and first values of parameters (`torch.nn`).
pub mod nn {
    /// Makes a structure a [`trait@Module`].
    // This one writes `::torch2rust::nn`, so that programs need no other crate.
    pub use torch2rust_macros::Module;
    #[doc(inline)]
    pub use torch2rust_nn::*;
}

/// Optimizers (`torch.optim`).
pub mod optim {
    pub use torch2rust_optim::adam::{AdamBuffers, adam, try_adam};
    pub use torch2rust_optim::adamw::{adamw, try_adamw};
    pub use torch2rust_optim::sgd::{GradScale, sgd, try_sgd};
    #[doc(inline)]
    pub use torch2rust_optim::{
        ASGD, ASGDOpts, Adadelta, AdadeltaOpts, Adafactor, AdafactorOpts, Adagrad, AdagradOpts,
        Adam, AdamOpts, AdamW, AdamWOpts, Adamax, AdamaxOpts, Algorithm, IntoParamGroups, LBFGS,
        LBFGSOpts, Muon, MuonOpts, NAdam, NAdamOpts, Optimizer, ParamGroup, RAdam, RAdamOpts,
        RMSprop, RMSpropOpts, Rprop, RpropOpts, SGD, SGDOpts, ZeroGradOpts,
    };
}

/// `torch.utils`.
pub mod utils {
    /// Datasets, samplers and the loader that makes batches (`torch.utils.data`).
    pub mod data {
        #[doc(inline)]
        pub use torch2rust_data::{
            BatchSampler, Collate, CollateFn, DataLoader, DataLoaderOpts, Dataset, DefaultCollate,
            List, RandomSampler, RandomSamplerOpts, RandomSplitOpts, Sampler, SamplerIter,
            SequentialSampler, SplitLengths, Subset, SubsetRandomSampler, TensorDataset,
            WeightedRandomSampler, WeightedRandomSamplerOpts, WorkerInfo, dataloader, dataset,
            default_collate, draw_seed, get_worker_info, random_split, random_split_opts, sampler,
            try_default_collate, try_random_split, try_random_split_opts,
        };
    }
}

/// Files in the format safetensors, as the Python package `safetensors.torch` reads and writes them.
#[doc(inline)]
pub use torch2rust_serialize::safetensors;

/// The GPU of a Mac (`torch.mps`).
#[doc(inline)]
pub use torch2rust_gpu::mps;

#[doc(inline)]
pub use torch2rust_gpu::cuda;

/// `torch.backends`.
pub mod backends {
    /// Whether the GPU of a Mac can be used (`torch.backends.mps`).
    pub mod mps {
        #[doc(inline)]
        pub use torch2rust_gpu::mps::is_available;

        /// Whether this program was compiled for a Mac.
        pub fn is_built() -> bool {
            cfg!(target_os = "macos")
        }
    }

    /// Whether the experiment with GPUs of NVIDIA is compiled in (`torch.backends.cuda`).
    pub mod cuda {
        /// Whether this program was compiled with the feature `cuda`. [`crate::cuda::is_available`] tells
        /// whether it can use a GPU.
        pub fn is_built() -> bool {
            cfg!(feature = "cuda")
        }
    }
}

pub use torch2rust_c10::warnings::{
    Warning, WarningCategory, WarningHandler, is_warn_always_enabled, set_thread_warning_handler,
    set_warn_always, set_warning_handler,
};
pub use torch2rust_c10::{torch_warn, torch_warn_once};

/// Counts all elements of the tensor, including repeated elements of a view.
pub fn numel(input: &Tensor) -> i64 {
    input.numel()
}

/// Fallible form of [`numel`].
pub fn try_numel(input: &Tensor) -> Result<i64> {
    torch2rust_aten::ops::numel::call(input)
}

/// Whether both tensors have the same shape.
pub fn is_same_size(input: &Tensor, other: &Tensor) -> bool {
    input.is_same_size(other)
}

/// Fallible form of [`is_same_size`].
pub fn try_is_same_size(input: &Tensor, other: &Tensor) -> Result<bool> {
    torch2rust_aten::ops::is_same_size::call(input, other)
}
