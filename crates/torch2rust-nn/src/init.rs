// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/nn/init.py
//   merged  torch/csrc/api/include/torch/nn/init.h
//   merged  torch/csrc/api/src/nn/init.cpp

//! Filling parameters with their first values.
//!
//! Each function changes its tensor without recording it for autograd, and returns it. With the same
//! seed, the numbers on the CPU are those of PyTorch on a Mac. The forms of a function are those of
//! [`crate::functional`]: `normal_`, `try_normal_`, `normal__opts` and `try_normal__opts`.
//!
//! ```
//! # torch2rust_autograd::register();
//! # torch2rust_cpu::register();
//! use torch2rust_nn::init::{self, KaimingOpts, Nonlinearity};
//! use torch2rust_nn::Linear;
//!
//! let layer = Linear::new(784, 128);
//! let opts = KaimingOpts { nonlinearity: Nonlinearity::ReLU, ..Default::default() };
//! init::kaiming_normal__opts(&layer.weight, opts);
//! init::zeros_(layer.bias.as_ref().unwrap());
//! ```

use std::fmt;
use std::str::FromStr;
use torch2rust_aten::{Generator, Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Error, Result, torch_check_value, torch_error};

/// Defines an enumeration whose values are strings in Python.
macro_rules! named {
    ($(#[$doc:meta])* $name:ident { $($(#[$variant_doc:meta])* $variant:ident = $text:literal,)* } $error:expr) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name { $($(#[$variant_doc])* $variant,)* }

        /// The name in PyTorch.
        impl FromStr for $name {
            type Err = Error;

            fn from_str(name: &str) -> Result<$name> {
                match name {
                    $($text => Ok($name::$variant),)*
                    other => {
                        let message: fn(&str) -> String = $error;
                        Err(torch_error!(Value, "{}", message(other)))
                    }
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self { $($name::$variant => $text,)* })
            }
        }
    };
}

named! {
    /// The function after the weights, which decides how large they should be ([`calculate_gain`]).
    Nonlinearity {
        Linear = "linear",
        Conv1d = "conv1d",
        Conv2d = "conv2d",
        Conv3d = "conv3d",
        ConvTranspose1d = "conv_transpose1d",
        ConvTranspose2d = "conv_transpose2d",
        ConvTranspose3d = "conv_transpose3d",
        Sigmoid = "sigmoid",
        Tanh = "tanh",
        ReLU = "relu",
        LeakyReLU = "leaky_relu",
        SELU = "selu",
    }
    |name| format!("Unsupported nonlinearity {name}")
}

named! {
    /// Which direction keeps its variance.
    FanMode {
        /// The forward pass.
        FanIn = "fan_in",
        /// The backward pass.
        FanOut = "fan_out",
    }
    |name| format!("Mode {name} not supported, please use one of ['fan_in', 'fan_out']")
}

/// The factor by which a function makes the standard deviation smaller. `param` is the slope of
/// `LeakyReLU`, which is 0.01 if it is not given.
pub fn calculate_gain(nonlinearity: Nonlinearity, param: Option<f64>) -> f64 {
    match nonlinearity {
        Nonlinearity::Linear
        | Nonlinearity::Conv1d
        | Nonlinearity::Conv2d
        | Nonlinearity::Conv3d
        | Nonlinearity::ConvTranspose1d
        | Nonlinearity::ConvTranspose2d
        | Nonlinearity::ConvTranspose3d
        | Nonlinearity::Sigmoid => 1.0,
        Nonlinearity::Tanh => 5.0 / 3.0,
        Nonlinearity::ReLU => 2f64.sqrt(),
        Nonlinearity::LeakyReLU => (2.0 / (1.0 + param.unwrap_or(0.01).powi(2))).sqrt(),
        // Found by trying.
        Nonlinearity::SELU => 3.0 / 4.0,
    }
}

/// How many inputs and outputs a weight connects. The dimensions after the second are those of a
/// convolution.
#[doc(hidden)]
pub fn calculate_fan_in_and_fan_out(tensor: &Tensor) -> Result<(i64, i64)> {
    let sizes = tensor.sizes();
    torch_check_value!(
        sizes.len() >= 2,
        "Fan in and fan out can not be computed for tensor with fewer than 2 dimensions"
    );
    let receptive_field_size: i64 = sizes[2..].iter().product();
    Ok((sizes[1] * receptive_field_size, sizes[0] * receptive_field_size))
}

/// The first weights and bias of a linear layer or a convolution. They lie between `-1 / sqrt(fan_in)` and
/// `1 / sqrt(fan_in)`.
pub(crate) fn reset_weight_and_bias(
    weight: &Tensor,
    bias: Option<&crate::Parameter>,
) -> Result<()> {
    let opts = KaimingOpts { a: 5f64.sqrt(), ..Default::default() };
    try_kaiming_uniform__opts(weight, opts)?;
    let Some(bias) = bias else { return Ok(()) };
    let (fan_in, _) = calculate_fan_in_and_fan_out(weight)?;
    let bound = if fan_in > 0 { 1.0 / (fan_in as f64).sqrt() } else { 0.0 };
    let opts = UniformOpts { a: -bound, b: bound, generator: None };
    try_uniform__opts(bias, opts).map(|_| ())
}

/// Optional arguments of [`uniform_`].
#[derive(Clone)]
pub struct UniformOpts<'a> {
    pub a: f64,
    pub b: f64,
    pub generator: Option<&'a Generator>,
}

impl Default for UniformOpts<'_> {
    fn default() -> Self {
        UniformOpts { a: 0.0, b: 1.0, generator: None }
    }
}

/// Optional arguments of [`normal_`].
#[derive(Clone)]
pub struct NormalOpts<'a> {
    pub mean: f64,
    pub std: f64,
    pub generator: Option<&'a Generator>,
}

impl Default for NormalOpts<'_> {
    fn default() -> Self {
        NormalOpts { mean: 0.0, std: 1.0, generator: None }
    }
}

/// Optional arguments of [`xavier_uniform_`] and [`xavier_normal_`].
#[derive(Clone)]
pub struct XavierOpts<'a> {
    /// From [`calculate_gain`].
    pub gain: f64,
    pub generator: Option<&'a Generator>,
}

impl Default for XavierOpts<'_> {
    fn default() -> Self {
        XavierOpts { gain: 1.0, generator: None }
    }
}

/// The gain and random generator used by [`orthogonal_`].
pub type OrthogonalOpts<'a> = XavierOpts<'a>;

/// Optional arguments of [`kaiming_uniform_`] and [`kaiming_normal_`].
#[derive(Clone)]
pub struct KaimingOpts<'a> {
    /// The slope of [`Nonlinearity::LeakyReLU`]. Other functions do not use it.
    pub a: f64,
    pub mode: FanMode,
    pub nonlinearity: Nonlinearity,
    pub generator: Option<&'a Generator>,
}

impl Default for KaimingOpts<'_> {
    fn default() -> Self {
        KaimingOpts {
            a: 0.0,
            mode: FanMode::FanIn,
            nonlinearity: Nonlinearity::LeakyReLU,
            generator: None,
        }
    }
}

/// The standard deviation of weights after He et al., or `None` for a tensor without elements, for
/// which there is nothing to do.
fn kaiming_std(tensor: &Tensor, opts: &KaimingOpts) -> Result<Option<f64>> {
    if tensor.sizes().contains(&0) {
        torch2rust_c10::torch_warn!("Initializing zero-element tensors is a no-op");
        return Ok(None);
    }
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(tensor)?;
    let fan = match opts.mode {
        FanMode::FanIn => fan_in,
        FanMode::FanOut => fan_out,
    };
    Ok(Some(calculate_gain(opts.nonlinearity, Some(opts.a)) / (fan as f64).sqrt()))
}

/// The standard deviation of weights after Glorot and Bengio.
fn xavier_std(tensor: &Tensor, gain: f64) -> Result<f64> {
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(tensor)?;
    torch_check_value!(fan_in + fan_out > 0, "a tensor without elements has no fan in and fan out");
    Ok(gain * (2.0 / (fan_in + fan_out) as f64).sqrt())
}

/// Defines the forms of a function with optional arguments.
macro_rules! initializers {
    ($(
        $(#[$doc:meta])*
        fn $name:ident, $try_name:ident, $name_opts:ident, $try_name_opts:ident(
            $tensor:ident, $opts:ident: $opts_ty:ident
        ) $body:block
    )*) => { $(
        $(#[$doc])*
        #[track_caller]
        pub fn $name($tensor: &Tensor) -> Tensor {
            $name_opts($tensor, $opts_ty::default())
        }

        #[doc = concat!("Like [`", stringify!($name), "`], but returns the error.")]
        pub fn $try_name($tensor: &Tensor) -> Result<Tensor> {
            $try_name_opts($tensor, $opts_ty::default())
        }

        #[doc = concat!("[`", stringify!($name), "`] with optional arguments.")]
        #[track_caller]
        pub fn $name_opts($tensor: &Tensor, $opts: $opts_ty) -> Tensor {
            $try_name_opts($tensor, $opts).unwrap_or_else(|error| panic!("{error}"))
        }

        #[doc = concat!("Like [`", stringify!($name_opts), "`], but returns the error.")]
        pub fn $try_name_opts($tensor: &Tensor, $opts: $opts_ty) -> Result<Tensor> {
            let _guard = no_grad();
            $body
        }
    )* };
}

initializers! {
    /// Draws the elements from a uniform distribution between `a` and `b`, by default 0 and 1.
    fn uniform_, try_uniform_, uniform__opts, try_uniform__opts(tensor, opts: UniformOpts) {
        ops::uniform_::call(tensor, opts.a, opts.b, opts.generator)
    }

    /// Draws the elements from a normal distribution, by default the standard one.
    fn normal_, try_normal_, normal__opts, try_normal__opts(tensor, opts: NormalOpts) {
        ops::normal_::call(tensor, opts.mean, opts.std, opts.generator)
    }

    /// Fills a matrix with orthonormal rows or columns scaled by the gain.
    /// Dimensions after the first are flattened before drawing the random matrix.
    fn orthogonal_, try_orthogonal_, orthogonal__opts, try_orthogonal__opts(
        tensor, opts: OrthogonalOpts
    ) {
        orthogonal_impl(tensor, opts)
    }

    /// Draws the elements from a uniform distribution whose variance suits both the forward and the
    /// backward pass (Glorot and Bengio, 2010).
    fn xavier_uniform_, try_xavier_uniform_, xavier_uniform__opts, try_xavier_uniform__opts(
        tensor, opts: XavierOpts
    ) {
        let bound = 3f64.sqrt() * xavier_std(tensor, opts.gain)?;
        ops::uniform_::call(tensor, -bound, bound, opts.generator)
    }

    /// Like [`xavier_uniform_`], but from a normal distribution.
    fn xavier_normal_, try_xavier_normal_, xavier_normal__opts, try_xavier_normal__opts(
        tensor, opts: XavierOpts
    ) {
        ops::normal_::call(tensor, 0.0, xavier_std(tensor, opts.gain)?, opts.generator)
    }

    /// Draws the elements from a uniform distribution whose variance suits a network with functions
    /// such as `ReLU` (He et al., 2015).
    fn kaiming_uniform_, try_kaiming_uniform_, kaiming_uniform__opts, try_kaiming_uniform__opts(
        tensor, opts: KaimingOpts
    ) {
        let Some(std) = kaiming_std(tensor, &opts)? else { return Ok(tensor.shallow_clone()) };
        let bound = 3f64.sqrt() * std;
        ops::uniform_::call(tensor, -bound, bound, opts.generator)
    }

    /// Like [`kaiming_uniform_`], but from a normal distribution.
    fn kaiming_normal_, try_kaiming_normal_, kaiming_normal__opts, try_kaiming_normal__opts(
        tensor, opts: KaimingOpts
    ) {
        let Some(std) = kaiming_std(tensor, &opts)? else { return Ok(tensor.shallow_clone()) };
        ops::normal_::call(tensor, 0.0, std, opts.generator)
    }
}

/// Fills the tensor with one number.
#[track_caller]
pub fn constant_(tensor: &Tensor, val: f64) -> Tensor {
    try_constant_(tensor, val).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`constant_`], but returns the error.
pub fn try_constant_(tensor: &Tensor, val: f64) -> Result<Tensor> {
    let _guard = no_grad();
    ops::fill__scalar::call(tensor, val.into())
}

/// Fills the tensor with ones.
#[track_caller]
pub fn ones_(tensor: &Tensor) -> Tensor {
    constant_(tensor, 1.0)
}

/// Like [`ones_`], but returns the error.
pub fn try_ones_(tensor: &Tensor) -> Result<Tensor> {
    try_constant_(tensor, 1.0)
}

/// Optional arguments of [`dirac_`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiracOpts {
    pub groups: i64,
}

impl Default for DiracOpts {
    fn default() -> Self {
        DiracOpts { groups: 1 }
    }
}

/// Optional arguments of [`sparse_`].
#[derive(Clone)]
pub struct SparseOpts<'a> {
    pub std: f64,
    pub generator: Option<&'a Generator>,
}

impl Default for SparseOpts<'_> {
    fn default() -> Self {
        SparseOpts { std: 0.01, generator: None }
    }
}

/// Optional arguments of [`trunc_normal_`].
#[derive(Clone)]
pub struct TruncNormalOpts<'a> {
    pub mean: f64,
    pub std: f64,
    pub a: f64,
    pub b: f64,
    pub generator: Option<&'a Generator>,
}

impl Default for TruncNormalOpts<'_> {
    fn default() -> Self {
        TruncNormalOpts { mean: 0.0, std: 1.0, a: -2.0, b: 2.0, generator: None }
    }
}

/// The error function of a number.
fn erf(x: f64) -> Result<f64> {
    ops::item::call(&ops::erf::call(&Tensor::try_from_slice(&[x], [])?)?)?.to()
}

/// Fills the 2-dimensional tensor with the identity matrix.
#[track_caller]
pub fn eye_(tensor: &Tensor) -> Tensor {
    try_eye_(tensor).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`eye_`], but returns the error.
pub fn try_eye_(tensor: &Tensor) -> Result<Tensor> {
    torch_check_value!(tensor.dim() == 2, "Only tensors with 2 dimensions are supported");
    let _guard = no_grad();
    ops::eye_m_out::call(tensor.size(0), tensor.size(1), tensor)
}

/// Fills the 3-, 4- or 5-dimensional tensor with the Dirac delta function.
#[track_caller]
pub fn dirac_(tensor: &Tensor) -> Tensor {
    dirac__opts(tensor, DiracOpts::default())
}

/// Like [`dirac_`], but returns the error.
pub fn try_dirac_(tensor: &Tensor) -> Result<Tensor> {
    try_dirac__opts(tensor, DiracOpts::default())
}

/// [`dirac_`] with optional arguments.
#[track_caller]
pub fn dirac__opts(tensor: &Tensor, opts: DiracOpts) -> Tensor {
    try_dirac__opts(tensor, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`dirac__opts`], but returns the error.
pub fn try_dirac__opts(tensor: &Tensor, opts: DiracOpts) -> Result<Tensor> {
    let dimensions = tensor.dim();
    torch_check_value!(
        matches!(dimensions, 3..=5),
        "Only tensors with 3, 4, or 5 dimensions are supported"
    );
    let sizes = tensor.sizes();
    torch_check_value!(
        opts.groups != 0 && sizes[0] % opts.groups == 0,
        "dim 0 must be divisible by groups"
    );
    if tensor.is_meta() {
        return Ok(tensor.shallow_clone());
    }
    let out_chans_per_grp = sizes[0] / opts.groups;
    let min_dim = out_chans_per_grp.min(sizes[1]);
    let _guard = no_grad();
    ops::zero_::call(tensor)?;
    for g in 0..opts.groups {
        for d in 0..min_dim {
            let mut cell = ops::select::call(tensor, 0, g * out_chans_per_grp + d)?;
            cell = ops::select::call(&cell, 0, d)?;
            for &s in &sizes[2..] {
                cell = ops::select::call(&cell, 0, s / 2)?;
            }
            ops::fill__scalar::call(&cell, 1.0.into())?;
        }
    }
    Ok(tensor.shallow_clone())
}

/// Fills the 2-dimensional tensor as a sparse matrix.
#[track_caller]
pub fn sparse_(tensor: &Tensor, sparsity: f64) -> Tensor {
    sparse__opts(tensor, sparsity, SparseOpts::default())
}

/// Like [`sparse_`], but returns the error.
pub fn try_sparse_(tensor: &Tensor, sparsity: f64) -> Result<Tensor> {
    try_sparse__opts(tensor, sparsity, SparseOpts::default())
}

/// [`sparse_`] with optional arguments.
#[track_caller]
pub fn sparse__opts(tensor: &Tensor, sparsity: f64, opts: SparseOpts) -> Tensor {
    try_sparse__opts(tensor, sparsity, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`sparse__opts`], but returns the error.
pub fn try_sparse__opts(tensor: &Tensor, sparsity: f64, opts: SparseOpts) -> Result<Tensor> {
    torch_check_value!(tensor.dim() == 2, "Only tensors with 2 dimensions are supported");
    if tensor.is_meta() {
        return Ok(tensor.shallow_clone());
    }
    let rows = tensor.size(0);
    let cols = tensor.size(1);
    let num_zeros = (sparsity * rows as f64).ceil() as i64;
    let _guard = no_grad();
    ops::normal_::call(tensor, 0.0, opts.std, opts.generator)?;
    for col_idx in 0..cols {
        // Also without zeros, each column takes a permutation from the default generator.
        let rows = ops::randperm::call(rows, None, None, None, None)?;
        let zeros = ops::slice::call(&rows, 0, None, Some(num_zeros), 1)?;
        let zeros = zeros.try_to(tensor.device())?;
        let column = ops::select::call(tensor, 1, col_idx)?;
        ops::scatter__value::call(&column, 0, &zeros, 0.0.into())?;
    }
    Ok(tensor.shallow_clone())
}

/// Fills the tensor from a truncated normal distribution.
#[track_caller]
pub fn trunc_normal_(tensor: &Tensor) -> Tensor {
    trunc_normal__opts(tensor, TruncNormalOpts::default())
}

/// Like [`trunc_normal_`], but returns the error.
pub fn try_trunc_normal_(tensor: &Tensor) -> Result<Tensor> {
    try_trunc_normal__opts(tensor, TruncNormalOpts::default())
}

/// [`trunc_normal_`] with optional arguments.
#[track_caller]
pub fn trunc_normal__opts(tensor: &Tensor, opts: TruncNormalOpts) -> Tensor {
    try_trunc_normal__opts(tensor, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`trunc_normal__opts`], but returns the error.
pub fn try_trunc_normal__opts(tensor: &Tensor, opts: TruncNormalOpts) -> Result<Tensor> {
    if tensor.is_meta() {
        return Ok(tensor.shallow_clone());
    }
    let TruncNormalOpts { mean, std, a, b, generator } = opts;
    let norm_cdf = |x: f64| -> Result<f64> { Ok((1.0 + erf(x / std::f64::consts::SQRT_2)?) / 2.0) };
    if (mean < a - 2.0 * std) || (mean > b + 2.0 * std) {
        torch2rust_c10::torch_warn!(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. \
             The distribution of values may be incorrect."
        );
    }
    let _guard = no_grad();
    let p = norm_cdf((b - mean) / std)? - norm_cdf((a - mean) / std)?;
    if p > 0.3 {
        let cast_bound = |v: f64| -> Result<f64> {
            let t = ops::full::call(
                &[],
                v.into(),
                Some(tensor.dtype()),
                None,
                Some(torch2rust_c10::DeviceType::CPU.into()),
                None,
            )?;
            ops::item::call(&t)?.to::<f64>()
        };
        let lo = cast_bound(a)?;
        let hi = cast_bound(b)?;
        let mut result = ops::normal_::call(tensor, mean, std, generator)?;
        loop {
            let mask = ops::bitwise_or::call(
                &ops::lt_scalar::call(&result, lo.into())?,
                &ops::gt_scalar::call(&result, hi.into())?,
            )?;
            let any = ops::item::call(&ops::any::call(&mask)?)?.to::<bool>()?;
            if !any {
                break;
            }
            let redraw = ops::empty_like::call(&result, None, None, None, None, None)?;
            ops::normal_::call(&redraw, mean, std, generator)?;
            result = ops::where_self::call(&mask, &redraw, &result)?;
        }
        if !tensor.is_same(&result) {
            ops::copy_::call(tensor, &result, false)?;
        }
    } else {
        let mode = a.max(mean.min(b));
        let log_peak = -0.5 * ((mode - mean) / std).powi(2);
        let candidates = ops::empty_like::call(tensor, None, None, None, None, None)?;
        let accept_buf = ops::empty_like::call(tensor, None, None, None, None, None)?;
        ops::uniform_::call(tensor, a, b, generator)?;
        ops::copy_::call(&candidates, tensor, false)?;
        ops::sub__scalar::call(&candidates, mean.into(), 1.into())?;
        ops::div__scalar::call(&candidates, std.into())?;
        ops::pow__scalar::call(&candidates, 2.into())?;
        ops::mul__scalar::call(&candidates, (-0.5).into())?;
        ops::sub__scalar::call(&candidates, log_peak.into(), 1.into())?;
        ops::uniform_::call(&accept_buf, 0.0, 1.0, generator)?;
        ops::log_::call(&accept_buf)?;
        let mut pending = ops::gt::call(&accept_buf, &candidates)?;
        if ops::item::call(&ops::any::call(&pending)?)?.to::<bool>()? {
            let mut result = tensor.shallow_clone();
            loop {
                ops::uniform_::call(&candidates, a, b, generator)?;
                result = ops::where_self::call(&pending, &candidates, &result)?;
                ops::sub__scalar::call(&candidates, mean.into(), 1.into())?;
                ops::div__scalar::call(&candidates, std.into())?;
                ops::pow__scalar::call(&candidates, 2.into())?;
                ops::mul__scalar::call(&candidates, (-0.5).into())?;
                ops::sub__scalar::call(&candidates, log_peak.into(), 1.into())?;
                ops::uniform_::call(&accept_buf, 0.0, 1.0, generator)?;
                ops::log_::call(&accept_buf)?;
                let rejected = ops::gt::call(&accept_buf, &candidates)?;
                pending = ops::where_self::call(&pending, &rejected, &pending)?;
                if !ops::item::call(&ops::any::call(&pending)?)?.to::<bool>()? {
                    break;
                }
            }
            ops::copy_::call(tensor, &result, false)?;
        }
    }
    Ok(tensor.shallow_clone())
}

/// Fills the tensor with zeros.
#[track_caller]
pub fn zeros_(tensor: &Tensor) -> Tensor {
    try_zeros_(tensor).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`zeros_`], but returns the error.
pub fn try_zeros_(tensor: &Tensor) -> Result<Tensor> {
    let _guard = no_grad();
    ops::zero_::call(tensor)
}

/// Legacy spelling of [`orthogonal_`].
#[deprecated(note = "use orthogonal_")]
#[track_caller]
pub fn orthogonal(tensor: &Tensor) -> Tensor {
    orthogonal_(tensor)
}

pub use {
    orthogonal__opts as orthogonal_opts, try_orthogonal_ as try_orthogonal,
    try_orthogonal__opts as try_orthogonal_opts,
};

fn orthogonal_impl(tensor: &Tensor, opts: OrthogonalOpts<'_>) -> Result<Tensor> {
    let size = tensor.sizes();
    torch_check_value!(size.len() >= 2, "Only tensors with 2 or more dimensions are supported");
    if size.contains(&0) || tensor.is_meta() {
        return Ok(tensor.shallow_clone());
    }
    let rows = size[0];
    let cols = size[1..]
        .iter()
        .try_fold(1_i64, |n, &s| n.checked_mul(s))
        .ok_or_else(|| torch_error!(Runtime, "flattened tensor size overflow"))?;
    if tensor.is_mps() && !tensor.is_floating_point() && !tensor.is_complex() {
        return Err(torch_error!(
            Type,
            "Unsupported type {} for operation normal:Undefined:Undefined",
            tensor.dtype()
        ));
    }
    let flat = ops::new_empty::call(tensor, &[rows, cols], None, None, None, None)?;
    ops::normal_::call(&flat, 0.0, 1.0, opts.generator)?;
    let tall = if rows < cols { ops::t::call(&flat)? } else { flat };
    let q = if tensor.is_cpu() {
        let (q, r) = ops::linalg_qr::call(&tall, "reduced")?;
        let signs = ops::sign::call(&ops::diagonal::call(&r, 0, 0, 1)?)?;
        q.try_mul(&signs)?
    } else {
        orthogonal_gpu(&tall)?
    };
    let q = if rows < cols { ops::t::call(&q)? } else { q };
    ops::copy_::call(&ops::view::call(tensor, &[rows, cols])?, &q, false)?;
    ops::mul__scalar::call(tensor, opts.gain.into())
}

// The GPU backend has no general QR kernel yet. Form only the thin Q from
// Householder reflectors, using device operations for every reduction and update.
fn orthogonal_gpu(r: &Tensor) -> Result<Tensor> {
    use torch2rust_c10::ScalarType;
    if r.is_mps() && r.dtype() != ScalarType::Float {
        return Err(torch_error!(Runtime, "linalg_qr: MPS currently supports float32 only"));
    }
    if !matches!(r.dtype(), ScalarType::Float | ScalarType::Double) {
        return Err(torch_error!(
            NotImplemented,
            "orthogonal initialization does not support {}",
            r.dtype()
        ));
    }
    let (m, n) = (r.try_size(0)?, r.try_size(1)?);
    let reflect = |a: &Tensor, v: &Tensor| -> Result<()> {
        let projection = ops::t::call(v)?.try_matmul(a)?;
        let change = v.try_matmul(&projection)?;
        ops::sub_::call(a, &change, 2.into())?;
        Ok(())
    };
    let mut vectors = Vec::new();
    for i in 0..n.min(m - 1) {
        let block = r.try_narrow(0, i, m - i)?.try_narrow(1, i, n - i)?;
        let v = block.try_narrow(1, 0, 1)?.try_clone()?;
        let first = v.try_narrow(0, 0, 1)?;
        let norm = |x: &Tensor| ops::linalg_vector_norm::call(x, 2.into(), None, false, None);
        let length = norm(&v)?;
        let signed = ops::where_self::call(
            &ops::ge_scalar::call(&first, 0.into())?,
            &length,
            &length.try_neg()?,
        )?;
        ops::add_::call(&first, &signed, 1.into())?;
        let denom = norm(&v)?;
        let safe =
            ops::where_self::call(&denom.try_eq_scalar(0)?, &denom.try_add_scalar(1)?, &denom)?;
        let v = v.try_div(&safe)?;
        reflect(&block, &v)?;
        vectors.push(v);
    }
    let signs = ops::sign::call(&ops::diagonal::call(r, 0, 0, 1)?)?;
    let q =
        ops::eye_m::call(m, n, Some(r.dtype()), None, Some(r.device()), None)?.try_mul(&signs)?;
    for (i, v) in vectors.iter().enumerate().rev() {
        let i = i as i64;
        reflect(&q.try_narrow(0, i, m - i)?.try_narrow(1, i, n - i)?, v)?;
    }
    Ok(q)
}
