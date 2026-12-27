// SPDX-License-Identifier: BSD-3-Clause

pub use torch2rust_aten::functions::{
    conv_tbc, conv_tbc_opts, pixel_shuffle, pixel_unshuffle, try_conv_tbc, try_conv_tbc_opts,
    try_pixel_shuffle, try_pixel_unshuffle,
};
pub use torch2rust_aten::options::ConvTbcOpts;
pub use torch2rust_aten::options::{AvgPool2dOpts, MaxPool2dOpts, MaxPool2dWithIndicesOpts};

pub use torch2rust_aten::functions::{
    avg_pool2d, avg_pool2d_opts, max_pool2d, max_pool2d_opts, max_pool2d_with_indices,
    max_pool2d_with_indices_opts, try_avg_pool2d, try_avg_pool2d_opts, try_max_pool2d,
    try_max_pool2d_opts, try_max_pool2d_with_indices, try_max_pool2d_with_indices_opts,
};

pub use torch2rust_aten::options::{AvgPool3dOpts, MaxPool3dOpts, MaxPool3dWithIndicesOpts};

pub use torch2rust_aten::functions::{
    avg_pool3d, avg_pool3d_opts, max_pool3d, max_pool3d_opts, max_pool3d_with_indices,
    max_pool3d_with_indices_opts, try_avg_pool3d, try_avg_pool3d_opts, try_max_pool3d,
    try_max_pool3d_opts, try_max_pool3d_with_indices, try_max_pool3d_with_indices_opts,
};

pub use torch2rust_aten::options::{AvgPool1dOpts, MaxPool1dOpts, MaxPool1dWithIndicesOpts};

pub use torch2rust_aten::functions::{
    avg_pool1d, avg_pool1d_opts, max_pool1d, max_pool1d_opts, max_pool1d_with_indices,
    max_pool1d_with_indices_opts, try_avg_pool1d, try_avg_pool1d_opts, try_max_pool1d,
    try_max_pool1d_opts, try_max_pool1d_with_indices, try_max_pool1d_with_indices_opts,
};

// Convolutions.

macro_rules! convolutions {
    ($(
        $(#[$doc:meta])*
        $name:ident, $try_name:ident, $name_opts:ident, $try_name_opts:ident, $opts:ident, $dims:literal,
        $same_op:ident;
    )*) => { $(
        #[doc = concat!("Optional arguments of [`", stringify!($name), "`].")]
        #[derive(Debug, Clone, Copy)]
        pub struct $opts<'a> {
            /// Has an element for each channel of the output.
            pub bias: Option<&'a Tensor>,
            pub stride: Size<$dims>,
            pub padding: Padding<$dims>,
            pub dilation: Size<$dims>,
            pub groups: i64,
        }

        impl Default for $opts<'_> {
            fn default() -> Self {
                $opts {
                    bias: None,
                    stride: Size::All(1),
                    padding: Padding::Each([0; $dims]),
                    dilation: Size::All(1),
                    groups: 1,
                }
            }
        }

        functions! {
            $(#[$doc])*
            fn $name, $try_name, $name_opts, $try_name_opts(
                input: &Tensor, weight: &Tensor; opts: $opts
            ) {
                let $opts { bias, stride, padding, dilation, groups } = opts;
                let (stride, dilation) = (stride.each(), dilation.each());
                let padding = match padding {
                    Padding::Each(padding) => {
                        return ops::$name::call(
                            input, weight, bias, &stride, &padding, &dilation, groups,
                        );
                    }
                    Padding::Same => "same",
                    Padding::Valid => "valid",
                };
                ops::$same_op::call(input, weight, bias, &stride, padding, &dilation, groups)
            }
        }
    )* };
}

convolutions! {
    /// Moves the weight over a signal. See [`crate::Conv1d`].
    conv1d, try_conv1d, conv1d_opts, try_conv1d_opts, Conv1dOpts, 1, conv1d_padding;
    /// Moves the weight over an image. See [`crate::Conv2d`].
    conv2d, try_conv2d, conv2d_opts, try_conv2d_opts, Conv2dOpts, 2, conv2d_padding;
    /// Applies a filter to a volume.
    conv3d, try_conv3d, conv3d_opts, try_conv3d_opts, Conv3dOpts, 3, conv3d_padding;
}

macro_rules! transposed_convolutions {
    ($($name:ident, $try_name:ident, $name_opts:ident, $try_name_opts:ident, $opts:ident, $dims:literal;)*) => { $(
        #[doc = concat!("Optional arguments of [`", stringify!($name), "`].")]
        #[derive(Debug, Clone, Copy)]
        pub struct $opts<'a> {
            pub bias: Option<&'a Tensor>,
            pub stride: Size<$dims>,
            pub padding: Padding<$dims>,
            pub output_padding: Size<$dims>,
            pub groups: i64,
            pub dilation: Size<$dims>,
        }

        impl Default for $opts<'_> {
            fn default() -> Self {
                Self {
                    bias: None, stride: 1.into(), padding: 0.into(), output_padding: 0.into(),
                    groups: 1, dilation: 1.into(),
                }
            }
        }

        functions! {
            /// Applies the transpose of a convolution.
            fn $name, $try_name, $name_opts, $try_name_opts(
                input: &Tensor, weight: &Tensor; opts: $opts
            ) {
                let Padding::Each(padding) = opts.padding else {
                    return Err(torch_error!(Type, "transposed convolution requires numeric padding"));
                };
                ops::$name::call(input, weight, opts.bias, &opts.stride.each(), &padding,
                    &opts.output_padding.each(), opts.groups, &opts.dilation.each())
            }
        }
    )* };
}

transposed_convolutions! {
    conv_transpose1d, try_conv_transpose1d, conv_transpose1d_opts, try_conv_transpose1d_opts, ConvTranspose1dOpts, 1;
    conv_transpose2d, try_conv_transpose2d, conv_transpose2d_opts, try_conv_transpose2d_opts, ConvTranspose2dOpts, 2;
    conv_transpose3d, try_conv_transpose3d, conv_transpose3d_opts, try_conv_transpose3d_opts, ConvTranspose3dOpts, 3;
}

// Pooling.

/// The means of as many windows as the output shall have elements. See [`crate::AdaptiveAvgPool2d`].
#[track_caller]
pub fn adaptive_avg_pool2d(input: &Tensor, output_size: impl Into<OutputSize>) -> Tensor {
    try_adaptive_avg_pool2d(input, output_size).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`adaptive_avg_pool2d`], but returns the error.
pub fn try_adaptive_avg_pool2d(
    input: &Tensor,
    output_size: impl Into<OutputSize>,
) -> Result<Tensor> {
    let (output_size, sizes) = (output_size.into(), input.sizes());
    let is_known = matches!(output_size, OutputSize::All(_));
    torch_check_value!(is_known || sizes.len() > 2, "Input dimension should be at least 3");
    let [height, width] = output_size.each();
    let own = |dim: usize| sizes[sizes.len() - dim];
    let size = [height.unwrap_or_else(|| own(2)), width.unwrap_or_else(|| own(1))];
    ops::adaptive_avg_pool2d::call(input, &size)
}

/// 1D adaptive average pooling.
#[track_caller]
pub fn adaptive_avg_pool1d(input: &Tensor, output_size: i64) -> Tensor {
    try_adaptive_avg_pool1d(input, output_size).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`adaptive_avg_pool1d`], but returns the error.
pub fn try_adaptive_avg_pool1d(input: &Tensor, output_size: i64) -> Result<Tensor> {
    ops::adaptive_avg_pool1d::call(input, &[output_size])
}

/// 3D adaptive average pooling.
#[track_caller]
pub fn adaptive_avg_pool3d(input: &Tensor, output_size: [Option<i64>; 3]) -> Tensor {
    try_adaptive_avg_pool3d(input, output_size).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`adaptive_avg_pool3d`], but returns the error.
pub fn try_adaptive_avg_pool3d(input: &Tensor, output_size: [Option<i64>; 3]) -> Result<Tensor> {
    let sizes = input.sizes();
    let any_none = output_size.iter().any(Option::is_none);
    torch_check_value!(!any_none || sizes.len() > 3, "Input dimension should be at least 4");
    let own = |dim: usize| sizes[sizes.len() - dim];
    let size = [
        output_size[0].unwrap_or_else(|| own(3)),
        output_size[1].unwrap_or_else(|| own(2)),
        output_size[2].unwrap_or_else(|| own(1)),
    ];
    ops::adaptive_avg_pool3d::call(input, &size)
}

// Interpolation.

// Match the restrictions of AdaptivePooling.mm at the public interpolation
// boundary. The lower-level Rust kernels can also process uneven windows.
fn check_area_mps(input: &[i64], output: &[i64]) -> Result<()> {
    let (h, w, oh, ow) = match (input, output) {
        ([w], [ow]) => (1, *w, 1, *ow),
        ([h, w], [oh, ow]) => (*h, *w, *oh, *ow),
        ([_, _, _], [_, _, _]) if output != [1, 1, 1] => {
            return Err(torch2rust_c10::torch_error!(
                NotImplemented,
                "The operator 'aten::_adaptive_avg_pool3d' is not currently implemented for the MPS device"
            ));
        }
        _ => return Ok(()),
    };
    if h.min(w).min(oh).min(ow) <= 0 {
        return Ok(());
    }
    torch2rust_c10::torch_check!(
        (h >= oh && w >= ow) || (h <= oh && w <= ow),
        "Adaptive pool MPS: Input height and width must both be greater than, or equal to, or lesser than output height and width"
    );
    let (divisible, from, to) = if h >= oh {
        (h % oh == 0 && w % ow == 0, "input", "output")
    } else {
        (oh % h == 0 && ow % w == 0, "output", "input")
    };
    torch2rust_c10::torch_check!(
        divisible,
        "Adaptive pool MPS: {from} sizes must be divisible by {to} sizes. Non-divisible input sizes are not implemented on MPS device yet."
    );
    Ok(())
}

/// Algorithm used by [`interpolate`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum InterpolateMode {
    #[default]
    Nearest,
    Linear,
    Bilinear,
    Bicubic,
    Trilinear,
    Area,
    NearestExact,
    Lanczos,
    /// Python stores the mode on the layer and validates it during forward.
    Unknown(String),
}

impl InterpolateMode {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Nearest => "nearest",
            Self::Linear => "linear",
            Self::Bilinear => "bilinear",
            Self::Bicubic => "bicubic",
            Self::Trilinear => "trilinear",
            Self::Area => "area",
            Self::NearestExact => "nearest-exact",
            Self::Lanczos => "lanczos",
            Self::Unknown(name) => name,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "nearest" => Some(Self::Nearest),
            "linear" => Some(Self::Linear),
            "bilinear" => Some(Self::Bilinear),
            "bicubic" => Some(Self::Bicubic),
            "trilinear" => Some(Self::Trilinear),
            "area" => Some(Self::Area),
            "nearest-exact" => Some(Self::NearestExact),
            "lanczos" => Some(Self::Lanczos),
            _ => None,
        }
    }
}

/// Output spatial size for [`interpolate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterpolateSize {
    Single(i64),
    Multiple(Vec<i64>),
}

impl From<i64> for InterpolateSize {
    fn from(v: i64) -> Self {
        Self::Single(v)
    }
}

impl From<Vec<i64>> for InterpolateSize {
    fn from(v: Vec<i64>) -> Self {
        Self::Multiple(v)
    }
}

impl<const N: usize> From<[i64; N]> for InterpolateSize {
    fn from(v: [i64; N]) -> Self {
        Self::Multiple(v.to_vec())
    }
}

/// Scale factor for [`interpolate`].
#[derive(Debug, Clone, PartialEq)]
pub enum ScaleFactor {
    Single(f64),
    Multiple(Vec<f64>),
}

impl From<f64> for ScaleFactor {
    fn from(v: f64) -> Self {
        Self::Single(v)
    }
}

impl From<Vec<f64>> for ScaleFactor {
    fn from(v: Vec<f64>) -> Self {
        Self::Multiple(v)
    }
}

impl<const N: usize> From<[f64; N]> for ScaleFactor {
    fn from(v: [f64; N]) -> Self {
        Self::Multiple(v.to_vec())
    }
}

/// Optional arguments of [`interpolate`].
#[derive(Debug, Clone, Default)]
pub struct InterpolateOpts {
    pub size: Option<InterpolateSize>,
    pub scale_factor: Option<ScaleFactor>,
    pub mode: InterpolateMode,
    pub align_corners: Option<bool>,
    pub recompute_scale_factor: Option<bool>,
    pub antialias: bool,
}

/// Down/up samples the input to either the given `size` or the given `scale_factor`.
#[track_caller]
pub fn interpolate(input: &Tensor, opts: InterpolateOpts) -> Tensor {
    try_interpolate(input, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`interpolate`], but returns the error.
pub fn try_interpolate(input: &Tensor, opts: InterpolateOpts) -> Result<Tensor> {
    let InterpolateOpts {
        size,
        scale_factor,
        mode,
        mut align_corners,
        mut recompute_scale_factor,
        antialias,
    } = opts;

    if matches!(
        mode,
        InterpolateMode::Nearest | InterpolateMode::Area | InterpolateMode::NearestExact
    ) {
        torch_check_value!(
            align_corners.is_none(),
            "align_corners option can only be set with the interpolating modes: \
             linear | bilinear | bicubic | trilinear"
        );
    } else if align_corners.is_none() {
        align_corners = Some(false);
    }

    let ndim = input.dim();
    let dim = ndim - 2;
    let sizes = input.sizes();

    let (mut output_size, mut scale_factors): (Option<Vec<i64>>, Option<Vec<f64>>) = match (
        size,
        scale_factor,
    ) {
        (Some(_), Some(_)) => {
            return Err(torch2rust_c10::torch_error!(
                Value,
                "only one of size or scale_factor should be defined"
            ));
        }
        (Some(sz), None) => {
            let v = match sz {
                InterpolateSize::Single(s) => vec![s; dim.max(0) as usize],
                InterpolateSize::Multiple(v) => {
                    torch_check_value!(
                        v.len() as i64 == dim,
                        "Input and output must have the same number of spatial dimensions, \
                             but got input with spatial dimensions of {:?} and output size of {v:?}",
                        &sizes[2.min(sizes.len())..]
                    );
                    v
                }
            };
            (Some(v), None)
        }
        (None, Some(sf)) => {
            let v = match sf {
                ScaleFactor::Single(s) => vec![s; dim.max(0) as usize],
                ScaleFactor::Multiple(v) => {
                    torch_check_value!(
                        v.len() as i64 == dim,
                        "Input and scale_factor must have the same number of spatial \
                             dimensions, but got input with spatial dimensions of {:?} and \
                             scale_factor of shape {v:?}",
                        &sizes[2.min(sizes.len())..]
                    );
                    v
                }
            };
            (None, Some(v))
        }
        (None, None) => {
            return Err(torch2rust_c10::torch_error!(
                Value,
                "either size or scale_factor should be defined"
            ));
        }
    };

    if recompute_scale_factor == Some(true) && output_size.is_some() {
        return Err(torch2rust_c10::torch_error!(
            Value,
            "recompute_scale_factor is not meaningful with an explicit size."
        ));
    }

    if mode == InterpolateMode::Area && output_size.is_none() {
        recompute_scale_factor = Some(true);
    }

    if recompute_scale_factor == Some(true) {
        let sf = scale_factors.take().ok_or_else(|| {
            torch2rust_c10::torch_error!(Assertion, "scale_factors is unexpectedly None")
        })?;
        let mut os = Vec::with_capacity(dim.max(0) as usize);
        for (i, &s) in sf.iter().enumerate() {
            os.push(((sizes[i + 2] as f64) * s) as i64);
        }
        output_size = Some(os);
    }

    if antialias
        && !(matches!(
            mode,
            InterpolateMode::Bilinear | InterpolateMode::Bicubic | InterpolateMode::Lanczos
        ) && ndim == 4)
    {
        return Err(torch2rust_c10::torch_error!(
            Value,
            "Anti-alias option is restricted to bilinear, bicubic, and lanczos modes and requires \
             a 4-D tensor as input"
        ));
    }

    let os_ref = output_size.as_deref();
    let sf_ref = scale_factors.as_deref();

    if mode == InterpolateMode::Area && input.device().is_mps() && (3..=5).contains(&ndim) {
        check_area_mps(&sizes[2..], os_ref.unwrap_or_default())?;
    }
    if input.device().is_mps() && input.dtype() == torch2rust_c10::ScalarType::Byte {
        match (ndim, &mode, antialias) {
            (4, InterpolateMode::Bilinear | InterpolateMode::Bicubic, true) => {
                let op = if mode == InterpolateMode::Bilinear { "bilineard" } else { "bicubic" };
                return Err(torch2rust_c10::torch_error!(
                    Runtime,
                    "_upsample_{op}2d_aa_out_mps only supports floating-point dtypes"
                ));
            }
            (3, InterpolateMode::Linear, false) | (4, InterpolateMode::Bicubic, false) => {
                return Err(torch2rust_c10::torch_error!(
                    Runtime,
                    "Failed to create function state object for: upsample_{}{}d_uchar",
                    mode.as_str(),
                    dim
                ));
            }
            _ => {}
        }
    }
    match (ndim, &mode) {
        (3, InterpolateMode::Nearest) => ops::upsample_nearest1d_vec::call(input, os_ref, sf_ref),
        (4, InterpolateMode::Nearest) => ops::upsample_nearest2d_vec::call(input, os_ref, sf_ref),
        (5, InterpolateMode::Nearest) => ops::upsample_nearest3d_vec::call(input, os_ref, sf_ref),
        (3, InterpolateMode::NearestExact) => {
            ops::_upsample_nearest_exact1d_vec::call(input, os_ref, sf_ref)
        }
        (4, InterpolateMode::NearestExact) => {
            ops::_upsample_nearest_exact2d_vec::call(input, os_ref, sf_ref)
        }
        (5, InterpolateMode::NearestExact) => {
            ops::_upsample_nearest_exact3d_vec::call(input, os_ref, sf_ref)
        }
        (3, InterpolateMode::Area) => {
            let os = os_ref.ok_or_else(|| {
                torch2rust_c10::torch_error!(Assertion, "output_size is unexpectedly None")
            })?;
            ops::adaptive_avg_pool1d::call(input, os)
        }
        (4, InterpolateMode::Area) => {
            let os = os_ref.ok_or_else(|| {
                torch2rust_c10::torch_error!(Assertion, "output_size is unexpectedly None")
            })?;
            ops::adaptive_avg_pool2d::call(input, os)
        }
        (5, InterpolateMode::Area) => {
            let os = os_ref.ok_or_else(|| {
                torch2rust_c10::torch_error!(Assertion, "output_size is unexpectedly None")
            })?;
            ops::adaptive_avg_pool3d::call(input, os)
        }
        (3, InterpolateMode::Linear) => {
            ops::upsample_linear1d_vec::call(input, os_ref, align_corners.unwrap_or(false), sf_ref)
        }
        (4, InterpolateMode::Bilinear) => {
            let ac = align_corners.unwrap_or(false);
            if antialias {
                ops::_upsample_bilinear2d_aa_vec::call(input, os_ref, ac, sf_ref)
            } else {
                ops::upsample_bilinear2d_vec::call(input, os_ref, ac, sf_ref)
            }
        }
        (5, InterpolateMode::Trilinear) => ops::upsample_trilinear3d_vec::call(
            input,
            os_ref,
            align_corners.unwrap_or(false),
            sf_ref,
        ),
        (4, InterpolateMode::Bicubic) => {
            let ac = align_corners.unwrap_or(false);
            if antialias {
                ops::_upsample_bicubic2d_aa_vec::call(input, os_ref, ac, sf_ref)
            } else {
                ops::upsample_bicubic2d_vec::call(input, os_ref, ac, sf_ref)
            }
        }
        (4, InterpolateMode::Lanczos) => {
            let ac = align_corners.unwrap_or(false);
            torch_check_value!(!ac, "Lanczos mode does not support align_corners=True");
            torch_check_value!(antialias, "Lanczos mode requires antialias=True");
            if input.device().is_mps() {
                return Err(torch2rust_c10::torch_error!(
                    NotImplemented,
                    "The operator 'aten::_upsample_lanczos2d_aa.out' is not currently implemented for the MPS device"
                ));
            }
            ops::_upsample_lanczos2d_aa_vec::call(input, os_ref, ac, sf_ref)
        }
        (3, InterpolateMode::Bilinear) => Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "Got 3D input, but bilinear mode needs 4D input"
        )),
        (3, InterpolateMode::Trilinear) => Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "Got 3D input, but trilinear mode needs 5D input"
        )),
        (4, InterpolateMode::Linear) => Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "Got 4D input, but linear mode needs 3D input"
        )),
        (4, InterpolateMode::Trilinear) => Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "Got 4D input, but trilinear mode needs 5D input"
        )),
        (5, InterpolateMode::Linear) => Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "Got 5D input, but linear mode needs 3D input"
        )),
        (5, InterpolateMode::Bilinear) => Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "Got 5D input, but bilinear mode needs 4D input"
        )),
        _ => Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "Input Error: Only 3D, 4D and 5D input Tensors supported (got {ndim}D) for the modes: \
             nearest | linear | bilinear | bicubic | trilinear | lanczos | area | nearest-exact \
             (got {})",
            mode.as_str()
        )),
    }
}

/// Deprecated alias for [`interpolate`].
pub fn try_upsample(
    input: &Tensor,
    size: Option<InterpolateSize>,
    scale_factor: Option<ScaleFactor>,
    mode: InterpolateMode,
    align_corners: Option<bool>,
) -> Result<Tensor> {
    torch2rust_c10::torch_warn!(
        "`nn.functional.upsample` is deprecated. Use `nn.functional.interpolate` instead."
    );
    try_interpolate(
        input,
        InterpolateOpts {
            size,
            scale_factor,
            mode,
            align_corners,
            recompute_scale_factor: None,
            antialias: false,
        },
    )
}

/// Deprecated alias for [`interpolate`] with `mode=nearest`.
pub fn try_upsample_nearest(
    input: &Tensor,
    size: Option<InterpolateSize>,
    scale_factor: Option<ScaleFactor>,
) -> Result<Tensor> {
    torch2rust_c10::torch_warn!(
        "`nn.functional.upsample_nearest` is deprecated. Use `nn.functional.interpolate` instead."
    );
    try_interpolate(
        input,
        InterpolateOpts {
            size,
            scale_factor,
            mode: InterpolateMode::Nearest,
            align_corners: None,
            recompute_scale_factor: None,
            antialias: false,
        },
    )
}

/// Deprecated alias for [`interpolate`] with `mode=bilinear, align_corners=true`.
pub fn try_upsample_bilinear(
    input: &Tensor,
    size: Option<InterpolateSize>,
    scale_factor: Option<ScaleFactor>,
) -> Result<Tensor> {
    torch2rust_c10::torch_warn!(
        "`nn.functional.upsample_bilinear` is deprecated. Use `nn.functional.interpolate` instead."
    );
    try_interpolate(
        input,
        InterpolateOpts {
            size,
            scale_factor,
            mode: InterpolateMode::Bilinear,
            align_corners: Some(true),
            recompute_scale_factor: None,
            antialias: false,
        },
    )
}

macro_rules! adaptive_max_functions {
    ($n:literal, $name:ident, $try_name:ident, $pair:ident, $try_pair:ident) => {
        pub fn $try_pair(
            input: &Tensor,
            output_size: impl Into<OutputSize<$n>>,
        ) -> Result<(Tensor, Tensor)> {
            let sizes = input.sizes();
            torch_check!(sizes.len() > $n, "expected input to have more than {} dimensions", $n);
            let mut size = [0; $n];
            for (i, s) in output_size.into().each().into_iter().enumerate() {
                size[i] = s.unwrap_or(sizes[sizes.len() - $n + i]);
            }
            ops::$name::call(input, &size)
        }
        pub fn $pair(input: &Tensor, output_size: impl Into<OutputSize<$n>>) -> (Tensor, Tensor) {
            $try_pair(input, output_size).unwrap_or_else(|e| panic!("{e}"))
        }
        pub fn $try_name(input: &Tensor, output_size: impl Into<OutputSize<$n>>) -> Result<Tensor> {
            $try_pair(input, output_size).map(|p| p.0)
        }
        pub fn $name(input: &Tensor, output_size: impl Into<OutputSize<$n>>) -> Tensor {
            $try_name(input, output_size).unwrap_or_else(|e| panic!("{e}"))
        }
    };
}

pub(crate) fn adaptive_average_signal(input: &Tensor, size: OutputSize<1>) -> Result<Tensor> {
    let width =
        size.each()[0].ok_or_else(|| torch_error!(Type, "output_size must be an integer"))?;
    try_adaptive_avg_pool1d(input, width)
}
pub(crate) fn adaptive_average_volume(input: &Tensor, size: OutputSize<3>) -> Result<Tensor> {
    try_adaptive_avg_pool3d(input, size.each())
}
adaptive_max_functions!(
    1,
    adaptive_max_pool1d,
    try_adaptive_max_pool1d,
    adaptive_max_pool1d_with_indices,
    try_adaptive_max_pool1d_with_indices
);
adaptive_max_functions!(
    2,
    adaptive_max_pool2d,
    try_adaptive_max_pool2d,
    adaptive_max_pool2d_with_indices,
    try_adaptive_max_pool2d_with_indices
);
adaptive_max_functions!(
    3,
    adaptive_max_pool3d,
    try_adaptive_max_pool3d,
    adaptive_max_pool3d_with_indices,
    try_adaptive_max_pool3d_with_indices
);

/// Restore spatial positions from pooling indices. A full requested shape
/// supplies only its spatial suffix, just as in torch.nn.functional.
pub fn try_max_unpool<const N: usize>(
    input: &Tensor,
    indices: &Tensor,
    kernel: [i64; N],
    stride: [i64; N],
    padding: [i64; N],
    output_size: Option<&[i64]>,
) -> Result<Tensor> {
    let sizes = input.sizes();
    torch_check!(matches!(N, 1..=3) && sizes.len() > N, "max_unpool: invalid input rank");
    let mut size = [0; N];
    for d in 0..N {
        let default = (i128::from(sizes[sizes.len() - N + d]) - 1) * i128::from(stride[d])
            + i128::from(kernel[d])
            - 2 * i128::from(padding[d]);
        size[d] =
            i64::try_from(default).map_err(|_| torch_error!(Runtime, "output size overflow"))?;
    }
    if let Some(given) = output_size {
        let given = if given.len() == N + 2 { &given[2..] } else { given };
        torch_check_value!(
            given.len() == N,
            "output_size should be a sequence containing {N} or {} elements, but it has a length of '{}'",
            N + 2,
            given.len()
        );
        for d in 0..N {
            let min = i128::from(size[d]) - i128::from(stride[d]);
            let max = i128::from(size[d]) + i128::from(stride[d]);
            torch_check_value!(
                min < i128::from(given[d]) && i128::from(given[d]) < max,
                "invalid output_size \"{given:?}\" (dim {d} must be between {min} and {max})"
            );
        }
        size.copy_from_slice(given);
    }
    match N {
        1 => {
            let x = ops::unsqueeze::call(input, -1)?;
            let i = ops::unsqueeze::call(indices, -1)?;
            ops::squeeze_dim::call(&ops::max_unpool2d::call(&x, &i, &[size[0], 1])?, -1)
        }
        2 => ops::max_unpool2d::call(input, indices, &size),
        _ => ops::max_unpool3d::call(input, indices, &size, &stride, &padding),
    }
}

pub(crate) fn pool_ratios<const N: usize>(ratio: &ScaleFactor) -> Result<[f64; N]> {
    match ratio {
        ScaleFactor::Single(value) => Ok([*value; N]),
        ScaleFactor::Multiple(values) => values
            .as_slice()
            .try_into()
            .map_err(|_| torch_error!(Value, "expected {N} output ratios")),
    }
}

pub fn try_fractional_max_pool<const N: usize>(
    x: &Tensor,
    k: Size<N>,
    size: Option<Size<N>>,
    ratio: Option<&ScaleFactor>,
    samples: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let shape = x.sizes();
    let rank = shape.len();
    torch_check!(
        (N == 2 || N == 3) && (rank == N + 1 || rank == N + 2),
        "fractional_max_pool{N}d: invalid input shape {shape:?}"
    );
    let output = if let Some(size) = size {
        size.each()
    } else {
        let ratio=ratio.ok_or_else(||torch_error!(Value,"fractional_max_pool{N}d requires specifying either an output_size or an output_ratio"))?;
        let ratios = pool_ratios::<N>(ratio)?;
        std::array::from_fn(|d| (shape[rank - N + d] as f64 * ratios[d]) as i64)
    };
    let generated;
    let samples = if let Some(t) = samples {
        t
    } else {
        let batch = if rank == N + 2 { shape[0] } else { 1 };
        generated = ops::rand::call(
            &[batch, shape[rank - N - 1], N as i64],
            Some(x.dtype()),
            None,
            Some(x.device()),
            None,
        )?;
        &generated
    };
    if N == 2 {
        ops::fractional_max_pool2d::call(x, &k.each(), &output, samples)
    } else {
        ops::fractional_max_pool3d::call(x, &k.each(), &output, samples)
    }
}

/// Transform a normalized 2D or 3D coordinate grid by a batch of affine matrices.
pub fn try_affine_grid(theta: &Tensor, size: &[i64], align_corners: bool) -> Result<Tensor> {
    torch_check_value!(
        theta.is_floating_point(),
        "Expected theta to have floating point type, but got {}",
        theta.dtype()
    );
    torch_check_not_implemented!(
        matches!(size.len(), 4 | 5),
        "affine_grid only supports 4D and 5D sizes, for 2D and 3D affine transforms, respectively. Got size {size:?}."
    );
    let n = size.len() as i64 - 2;
    let shape = theta.sizes();
    torch_check_value!(
        shape.len() == 3 && shape[1] == n && shape[2] == n + 1,
        "Expected a batch of {n}D affine matrices of shape Nx{n}x{} for size {size:?}. Got {shape:?}.",
        n + 1
    );
    torch_check_value!(
        size.iter().all(|&s| s > 0),
        "Expected non-zero, positive output size. Got {size:?}"
    );
    ops::affine_grid_generator::call(theta, size, align_corners)
}

pub fn affine_grid(theta: &Tensor, size: &[i64], align_corners: bool) -> Tensor {
    try_affine_grid(theta, size, align_corners).unwrap_or_else(|e| panic!("{e}"))
}

/// Codes accepted by the grid sampler operators.
pub const GRID_SAMPLE_INTERPOLATION_MODES: [(&str, i64); 3] =
    [("bilinear", 0), ("nearest", 1), ("bicubic", 2)];
pub const GRID_SAMPLE_PADDING_MODES: [(&str, i64); 3] =
    [("zeros", 0), ("border", 1), ("reflection", 2)];

/// Sample an image or volume at normalized coordinates, in x, y, z order.
pub fn try_grid_sample(
    input: &Tensor,
    grid: &Tensor,
    mode: &str,
    padding_mode: &str,
    align_corners: bool,
) -> Result<Tensor> {
    let code = |entries: [(&str, i64); 3], name: &str| {
        entries.into_iter().find(|(key, _)| *key == name).map(|(_, value)| value)
    };
    let interpolation=code(GRID_SAMPLE_INTERPOLATION_MODES,mode).ok_or_else(||torch_error!(Value,"nn.functional.grid_sample(): expected mode to be 'bilinear', 'nearest' or 'bicubic', but got: '{mode}'"))?;
    let padding=code(GRID_SAMPLE_PADDING_MODES,padding_mode).ok_or_else(||torch_error!(Value,"nn.functional.grid_sample(): expected padding_mode to be 'zeros', 'border', or 'reflection', but got: '{padding_mode}'"))?;
    ops::grid_sampler::call(input, grid, interpolation, padding, align_corners)
}

pub fn grid_sample(
    input: &Tensor,
    grid: &Tensor,
    mode: &str,
    padding_mode: &str,
    align_corners: bool,
) -> Tensor {
    try_grid_sample(input, grid, mode, padding_mode, align_corners)
        .unwrap_or_else(|e| panic!("{e}"))
}
/// Options shared by [`fold`] and [`unfold`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldOpts {
    pub dilation: Size<2>,
    pub padding: Size<2>,
    pub stride: Size<2>,
}

impl Default for FoldOpts {
    fn default() -> Self {
        Self { dilation: Size::All(1), padding: Size::All(0), stride: Size::All(1) }
    }
}

/// Options for [`unfold`].
pub type UnfoldOpts = FoldOpts;

functions! {
    /// Extracts sliding image blocks as columns.
    fn unfold, try_unfold, unfold_opts, try_unfold_opts(
        input: &Tensor, kernel_size: impl Into<Size<2>>; opts: UnfoldOpts
    ) {
        ops::im2col::call(input, &kernel_size.into().each(), &opts.dilation.each(),
            &opts.padding.each(), &opts.stride.each())
    }

    /// Sums overlapping image blocks into the requested output size.
    fn fold, try_fold, fold_opts, try_fold_opts(
        input: &Tensor, output_size: impl Into<Size<2>>, kernel_size: impl Into<Size<2>>; opts: FoldOpts
    ) {
        ops::col2im::call(input, &output_size.into().each(), &kernel_size.into().each(),
            &opts.dilation.each(), &opts.padding.each(), &opts.stride.each())
    }
}

/// PyTorch applies the power before averaging. In particular, the sign and
/// ReLU after averaging give a zero derivative at an all-zero window.
pub fn try_lp_pool<const N: usize>(
    input: &Tensor,
    norm_type: impl Into<Scalar>,
    kernel_size: Size<N>,
    stride: Option<Size<N>>,
    ceil_mode: bool,
) -> Result<Tensor> {
    let k = kernel_size.each();
    let s = stride.unwrap_or(kernel_size).each();
    let exponent = norm_type.into();
    let power = input.try_pow(exponent)?;
    let norm_type = exponent.try_to_double()?;
    let average = match N {
        1 => ops::avg_pool1d::call(&power, &k, &s, &[0], ceil_mode, true)?,
        2 => ops::avg_pool2d::call(&power, &k, &s, &[0], ceil_mode, true, None)?,
        3 => ops::avg_pool3d::call(&power, &k, &s, &[0], ceil_mode, true, None)?,
        _ => {
            return Err(torch_error!(
                Value,
                "lp_pool requires one, two or three spatial dimensions"
            ));
        }
    };
    // lp_pool1d multiplies by kernel_size itself, unlike the unpacked
    // products in lp_pool2d and lp_pool3d.
    if N == 1 && matches!(kernel_size, Size::Each(_)) {
        return Err(torch_error!(
            Type,
            "mul(): argument 'other' (position 1) must be Tensor, not tuple"
        ));
    }
    torch_check_value!(norm_type != 0., "division by zero");
    let count = k
        .into_iter()
        .try_fold(1_i64, i64::checked_mul)
        .ok_or_else(|| torch_error!(Runtime, "pooling window size overflow"))?;
    let signed = average.try_sign()?.try_mul(&average.try_abs()?.try_relu()?)?;
    signed.try_mul_scalar(count)?.try_pow(1. / norm_type)
}

macro_rules! lp_functions {
    ($name:ident,$try_name:ident,$n:literal) => {
        pub fn $try_name(
            input: &Tensor,
            norm_type: impl Into<Scalar>,
            kernel_size: impl Into<Size<$n>>,
            stride: Option<Size<$n>>,
            ceil_mode: bool,
        ) -> Result<Tensor> {
            try_lp_pool(input, norm_type, kernel_size.into(), stride, ceil_mode)
        }
        pub fn $name(
            input: &Tensor,
            norm_type: impl Into<Scalar>,
            kernel_size: impl Into<Size<$n>>,
            stride: Option<Size<$n>>,
            ceil_mode: bool,
        ) -> Tensor {
            $try_name(input, norm_type, kernel_size, stride, ceil_mode)
                .unwrap_or_else(|e| panic!("{e}"))
        }
    };
}
lp_functions!(lp_pool1d, try_lp_pool1d, 1);
lp_functions!(lp_pool2d, try_lp_pool2d, 2);
lp_functions!(lp_pool3d, try_lp_pool3d, 3);
