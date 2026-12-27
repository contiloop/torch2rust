// SPDX-License-Identifier: BSD-3-Clause

//! The layers and losses of `torch.nn` as classes.
//!
//! `__init__` makes the layer of `torch2rust_nn`, moves its fields into the attributes of the object and
//! lets it go. `forward`, `extra_repr` and `reset_parameters` make it again from the attributes and call
//! what it has. So a program can change, share and replace everything, and nothing is computed here.
//!
//! # Adding a layer
//!
//! Name its options in `options!` and its fields in `fields!`, write how `__init__` makes it, and add the
//! class to [`init`], and its name to the Python file.

use crate::binding::{Binding, Object, binding};
use crate::class::NewClass;
use crate::exceptions::{OrRaise, without_gil};
use crate::nn::functional::Legacy;
use crate::nn::module::{MODULE, init_state, load_from_state_dict};
use crate::nn::settings::{
    Attribute, Fields, Optional, Options, Setting, default_of, fields, options, read_factory,
    signature_with,
};
use crate::python_variable::as_tensor;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyType};
use torch2rust::nn::modules::activation::NonDynamicallyQuantizableLinear;
use torch2rust::nn::{self, Buffer, Forward, Module, Reduction, Size};
use torch2rust::{Dict, IValue, Tensor};

options! {
    nn::LinearOpts { bias } + device, dtype
    nn::Conv1dOpts { stride, padding, dilation, groups, bias, padding_mode } + device, dtype
    nn::Conv2dOpts { stride, padding, dilation, groups, bias, padding_mode } + device, dtype
    nn::Conv3dOpts { stride, padding, dilation, groups, bias, padding_mode } + device, dtype
    nn::BatchNormOpts { eps, momentum, affine, track_running_stats } + device, dtype
    nn::InstanceNormOpts { eps, momentum, affine, track_running_stats } + device, dtype
    nn::RMSNormOpts { eps, elementwise_affine } + device, dtype
    nn::LayerNormOpts { eps, elementwise_affine, bias } + device, dtype
    nn::GroupNormOpts { eps, affine } + device, dtype
    nn::DropoutOpts { p, inplace }
    nn::FoldOpts { dilation, padding, stride }
    nn::FlattenOpts { start_dim, end_dim }
    nn::ReLUOpts { inplace }
    nn::SiLUOpts { inplace }
    nn::LeakyReLUOpts { negative_slope, inplace }
    nn::RReLUOpts { lower, upper, inplace }
    nn::MultiheadAttentionOpts {
        dropout, bias, add_bias_kv, add_zero_attn, kdim, vdim, batch_first
    } + device, dtype
}

fields! {
    Linear { in_features, out_features, weight, bias }
    Conv1d {
        in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight,
        bias
    }
    Conv2d {
        in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight,
        bias
    }
    Conv3d {
        in_channels, out_channels, kernel_size, stride, padding, dilation, groups, padding_mode, weight,
        bias
    }
    LPPool1d { norm_type, kernel_size, stride, ceil_mode }
    LPPool2d { norm_type, kernel_size, stride, ceil_mode }
    LPPool3d { norm_type, kernel_size, stride, ceil_mode }
    MaxUnpool1d { kernel_size, stride, padding }
    MaxUnpool2d { kernel_size, stride, padding }
    MaxUnpool3d { kernel_size, stride, padding }
    FractionalMaxPool2d { kernel_size, output_size, output_ratio, return_indices, _random_samples }
    FractionalMaxPool3d { kernel_size, output_size, output_ratio, return_indices, _random_samples }
    MaxPool1d { kernel_size, stride, padding, dilation, ceil_mode }
    AvgPool1d { kernel_size, stride, padding, ceil_mode, count_include_pad }
    MaxPool3d { kernel_size, stride, padding, dilation, ceil_mode }
    AvgPool3d { kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override }
    MaxPool2d { kernel_size, stride, padding, dilation, ceil_mode }
    AvgPool2d { kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override }
    AdaptiveAvgPool1d { output_size }
    AdaptiveAvgPool3d { output_size }
    AdaptiveMaxPool1d { output_size }
    AdaptiveMaxPool2d { output_size }
    AdaptiveMaxPool3d { output_size }
    AdaptiveAvgPool2d { output_size }
    Upsample { size, scale_factor, mode, align_corners, recompute_scale_factor }
    UpsamplingNearest2d { size, scale_factor, mode, align_corners, recompute_scale_factor }
    UpsamplingBilinear2d { size, scale_factor, mode, align_corners, recompute_scale_factor }
    BatchNorm1d {
        num_features, eps, momentum, affine, track_running_stats, weight, bias, running_mean,
        running_var, num_batches_tracked, training
    }
    BatchNorm2d {
        num_features, eps, momentum, affine, track_running_stats, weight, bias, running_mean,
        running_var, num_batches_tracked, training
    }
    BatchNorm3d {
        num_features, eps, momentum, affine, track_running_stats, weight, bias, running_mean,
        running_var, num_batches_tracked, training
    }
    InstanceNorm1d {
        num_features, eps, momentum, affine, track_running_stats, weight, bias, running_mean,
        running_var, num_batches_tracked, training
    }
    InstanceNorm2d {
        num_features, eps, momentum, affine, track_running_stats, weight, bias, running_mean,
        running_var, num_batches_tracked, training
    }
    InstanceNorm3d {
        num_features, eps, momentum, affine, track_running_stats, weight, bias, running_mean,
        running_var, num_batches_tracked, training
    }
    RMSNorm { normalized_shape, eps, elementwise_affine, weight }
    LocalResponseNorm { size, alpha, beta, k }
    LayerNorm { normalized_shape, eps, elementwise_affine, weight, bias }
    GroupNorm { num_groups, num_channels, eps, affine, weight, bias }
    Embedding {
        num_embeddings, embedding_dim, padding_idx, max_norm, norm_type, scale_grad_by_freq, weight
    }
    Dropout { p, inplace, training }
    Dropout1d { p, inplace, training }
    Dropout2d { p, inplace, training }
    Dropout3d { p, inplace, training }
    AlphaDropout { p, inplace, training }
    FeatureAlphaDropout { p, inplace, training }

    Fold { output_size, kernel_size, dilation, padding, stride }
    Unfold { kernel_size, dilation, padding, stride }
    Flatten { start_dim, end_dim }
    PixelShuffle { upscale_factor }
    PixelUnshuffle { downscale_factor }
    ChannelShuffle { groups }
    ConstantPad1d { padding, value }
    ReflectionPad1d { padding }
    ReplicationPad1d { padding }
    CircularPad1d { padding }
    ZeroPad1d { padding, value }
    ConstantPad2d { padding, value }
    ReflectionPad2d { padding }
    ReplicationPad2d { padding }
    CircularPad2d { padding }
    ZeroPad2d { padding, value }
    ConstantPad3d { padding, value }
    ReflectionPad3d { padding }
    ReplicationPad3d { padding }
    CircularPad3d { padding }
    ZeroPad3d { padding, value }

    ReLU { inplace }
    SiLU { inplace }
    GELU { approximate }
    LeakyReLU { negative_slope, inplace }
    RReLU { lower, upper, inplace, training }
    Softmax { dim }
    LogSoftmax { dim }
    L1Loss { reduction }
    MSELoss { reduction }
    NLLLoss { weight, ignore_index, reduction }
    CrossEntropyLoss { weight, ignore_index, reduction, label_smoothing }
    BCEWithLogitsLoss { weight, pos_weight, reduction }
    MultiheadAttention {
        embed_dim, kdim, vdim, num_heads, dropout, batch_first, head_dim, in_proj_weight, q_proj_weight,
        k_proj_weight, v_proj_weight, in_proj_bias, out_proj, bias_k, bias_v, add_zero_attn, training
    }
}

/// Layers without settings.
macro_rules! no_fields {
    ($($ty:ident)*) => { $(
        impl Fields for nn::$ty {
            fn store(self, _: &Bound<'_, PyAny>) -> PyResult<()> {
                Ok(())
            }

            fn load(_: &Bound<'_, PyAny>) -> PyResult<Self> {
                Ok(nn::$ty::new())
            }
        }
    )* };
}

no_fields! { Identity Sigmoid Tanh }

/// The last projection of attention is a module of its own.
impl Attribute for NonDynamicallyQuantizableLinear {
    fn store(self, module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<()> {
        let py = module.py();
        let class =
            py.import("torch2rust._C._modules")?.getattr("NonDynamicallyQuantizableLinear")?;
        let object = class.call_method1("__new__", (&class,))?;
        init_state(&object)?;
        nn::Linear::from(self).store(&object)?;
        module.setattr(name, object)
    }

    fn load(module: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<Self> {
        nn::Linear::load(&module.getattr(name)?).map(Self::from)
    }
}

/// A layer that can draw its first parameters again.
pub trait Reset {
    fn reset(&self) -> torch2rust::Result<()>;
}

macro_rules! reset {
    ($($ty:ident)*) => { $(
        impl Reset for nn::$ty {
            fn reset(&self) -> torch2rust::Result<()> {
                self.try_reset_parameters()
            }
        }
    )* };
}

reset! { Linear Conv1d Conv2d Conv3d BatchNorm1d BatchNorm2d BatchNorm3d InstanceNorm1d InstanceNorm2d InstanceNorm3d RMSNorm LayerNorm GroupNorm Embedding MultiheadAttention }

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

/// The end of `__init__`: gives the new object the fields of the layer.
fn finish<'py, L: Fields>(
    r: &PythonArgs<'_, 'py>,
    make: impl FnOnce() -> torch2rust::Result<L> + Send,
) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    init_state(slf)?;
    without_gil(r.py(), make)?.store(slf)?;
    none(r.py())
}

/// The same for a layer whose parameters have no values yet. A subclass can have its own way to set them.
fn finish_and_reset<'py, L: Fields>(
    r: &PythonArgs<'_, 'py>,
    make: impl FnOnce() -> torch2rust::Result<L> + Send,
) -> PyResult<Object<'py>> {
    finish(r, make)?;
    r.self_object().call_method0("reset_parameters")
}

fn forward<'py, L>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>>
where
    L: Fields + for<'a> Forward<&'a Tensor, Output = Tensor>,
{
    let (layer, input) = (L::load(r.self_object())?, r.tensor(0)?);
    r.call(|| layer.try_forward(&input))
}

fn extra_repr<'py, L: Fields + Module>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Module::extra_repr(&L::load(r.self_object())?).into_bound_py_any(r.py())
}

fn reset_parameters<'py, L: Fields + Reset>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = L::load(r.self_object())?;
    r.call(|| layer.reset())
}

/// The methods that every layer has.
macro_rules! layer {
    ($layer:ty) => {
        layer!($layer, forward::<$layer>)
    };
    ($layer:ty, $forward:path) => {
        vec![
            binding!(Class, c"forward", ["forward(Tensor input)"], $forward),
            binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<$layer>),
        ]
    };
}

macro_rules! with_reset {
    ($layer:ty, $methods:expr) => {{
        let mut methods: Vec<&'static Binding> = $methods;
        methods.push(binding!(
            Class,
            c"reset_parameters",
            ["reset_parameters()"],
            reset_parameters::<$layer>,
            "Sets the first values of the parameters again."
        ));
        methods
    }};
}

/// `__init__` with a signature whose options come from a structure.
macro_rules! init {
    ($start:literal, $opts:ty, $code:path) => {
        binding!(
            Class,
            c"__init__",
            || signature_with::<$opts>(concat!("__init__(", $start)),
            $code,
            ""
        )
    };
}

// Linear layers.

/// `Identity` takes any arguments and ignores them.
fn init_identity<'py>(
    slf: &Bound<'py, PyAny>,
    _: crate::utils::python_arg_parser::CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    init_state(slf)?;
    none(slf.py())
}

fn forward_identity<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.object(0).map_or_else(|| none(r.py()), |input| Ok(input.to_owned()))
}

fn init_linear<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (inputs, outputs, opts) = (r.get(0)?, r.get(1)?, Options::read(r, 2)?);
    finish_and_reset(r, move || nn::Linear::try_uninit_opts(inputs, outputs, opts))
}

// Convolutions.

macro_rules! convolutions {
    ($($function:ident: $layer:ident, $opts:ident, $dims:literal;)*) => { $(
        fn $function<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let (inputs, outputs) = (r.get(0)?, r.get(1)?);
            let size: Size<$dims> = required(r, 2)?;
            let opts: nn::$opts = Options::read(r, 3)?;
            finish_and_reset(r, move || nn::$layer::try_uninit_opts(inputs, outputs, size, opts))?;
            // Those of the transposed convolutions, which programs that look at any convolution ask for.
            r.self_object().setattr("transposed", false)?;
            r.self_object().setattr("output_padding", [0i64; $dims].to_object(r.py())?)?;
            none(r.py())
        }
    )* };
}

convolutions! {
    init_conv1d: Conv1d, Conv1dOpts, 1;
    init_conv2d: Conv2d, Conv2dOpts, 2;
    init_conv3d: Conv3d, Conv3dOpts, 3;
}

macro_rules! transposed_layers {
    ($($layer:ident, $opts:ident, $dims:literal, $init:ident, $forward:ident;)*) => { $(
        options! {
            nn::$opts { stride, padding, output_padding, groups, bias, dilation, padding_mode } + device, dtype
        }
        fields! {
            $layer {
                in_channels, out_channels, kernel_size, stride, padding, dilation, output_padding,
                groups, padding_mode, weight, bias
            }
        }
        reset! { $layer }

        fn $init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let (inputs, outputs) = (r.get(0)?, r.get(1)?);
            let size: Size<$dims> = required(r, 2)?;
            let opts: nn::$opts = Options::read(r, 3)?;
            finish(r, move || nn::$layer::try_uninit_opts(inputs, outputs, size, opts))?;
            r.self_object().setattr("transposed", true)?;
            r.self_object().call_method0("reset_parameters")
        }

        fn $forward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            if r.is_none(1) {
                return forward::<nn::$layer>(r);
            }
            let size: torch2rust_c10::DimVector = r.get(1)?;
            let layer = nn::$layer::load(r.self_object())?;
            let input = r.tensor(0)?;
            r.call(|| layer.try_forward_size(&input, &size))
        }
    )* };
}

transposed_layers! {
    ConvTranspose1d, ConvTranspose1dOpts, 1, init_transpose1d, forward_transpose1d;
    ConvTranspose2d, ConvTranspose2dOpts, 2, init_transpose2d, forward_transpose2d;
    ConvTranspose3d, ConvTranspose3dOpts, 3, init_transpose3d, forward_transpose3d;
}

/// A setting without a default.
fn required<T: Setting>(r: &PythonArgs, i: usize) -> PyResult<T> {
    T::from_object(&r.required(i)?).map_err(|error| r.explain(i, error))
}

// Poolings.

// Python keeps the original numeric object so repr distinguishes 2 from 2.0.
fn lp_repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = r.self_object();
    let mut fields = Vec::new();
    for key in ["norm_type", "kernel_size", "stride", "ceil_mode"] {
        fields.push(format!("{key}={}", layer.getattr(key)?.str()?));
    }
    fields.join(", ").into_bound_py_any(r.py())
}

macro_rules! lp_bindings {
    ($layer:ident,$init:ident,$forward:ident) => {
        fn $init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let norm_type = required(r, 0)?;
            let kernel_size = required(r, 1)?;
            let stride = Optional::read(r, 2, None)?;
            let ceil_mode = Optional::read(r, 3, false)?;
            finish(r, move || Ok(nn::$layer { norm_type, kernel_size, stride, ceil_mode }))?;
            r.self_object().setattr("norm_type", r.required(0)?)?;
            none(r.py())
        }
        fn $forward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let layer = nn::$layer::load(r.self_object())?;
            let x = r.tensor(0)?;
            crate::nn::functional::lp_result(r, layer.norm_type == 0., || layer.try_forward(&x))
        }
    };
}
lp_bindings!(LPPool1d, init_lp_pool1d, forward_lp_pool1d);
lp_bindings!(LPPool2d, init_lp_pool2d, forward_lp_pool2d);
lp_bindings!(LPPool3d, init_lp_pool3d, forward_lp_pool3d);

fn init_max_unpool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let k = required(r, 0)?;
    let s = Optional::read(r, 1, None)?;
    let p = Optional::read(r, 2, Size::All(0))?;
    finish(r, move || Ok(nn::MaxUnpool1d::new_opts(k, s, p)))
}
fn forward_max_unpool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::MaxUnpool1d::load(r.self_object())?;
    let (x, i) = (r.tensor(0)?, r.tensor(1)?);
    let size: Option<Vec<i64>> = Optional::read(r, 2, None)?;
    r.call(|| layer.try_forward_size(&x, &i, size.as_deref()))
}

fn init_max_unpool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let k = required(r, 0)?;
    let s = Optional::read(r, 1, None)?;
    let p = Optional::read(r, 2, Size::All(0))?;
    finish(r, move || Ok(nn::MaxUnpool2d::new_opts(k, s, p)))
}
fn forward_max_unpool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::MaxUnpool2d::load(r.self_object())?;
    let (x, i) = (r.tensor(0)?, r.tensor(1)?);
    let size: Option<Vec<i64>> = Optional::read(r, 2, None)?;
    r.call(|| layer.try_forward_size(&x, &i, size.as_deref()))
}

fn init_max_unpool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let k = required(r, 0)?;
    let s = Optional::read(r, 1, None)?;
    let p = Optional::read(r, 2, Size::All(0))?;
    finish(r, move || Ok(nn::MaxUnpool3d::new_opts(k, s, p)))
}
fn forward_max_unpool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::MaxUnpool3d::load(r.self_object())?;
    let (x, i) = (r.tensor(0)?, r.tensor(1)?);
    let size: Option<Vec<i64>> = Optional::read(r, 2, None)?;
    r.call(|| layer.try_forward_size(&x, &i, size.as_deref()))
}

fn init_fractional_max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let k = required(r, 0)?;
    let size = Optional::read(r, 1, None)?;
    let ratio = Optional::read(r, 2, None)?;
    let pair = Optional::read(r, 3, false)?;
    let samples = read_weight(r, 4)?;
    finish(r, move || nn::FractionalMaxPool2d::try_new_opts(k, size, ratio, pair, samples))
}
fn forward_fractional_max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::FractionalMaxPool2d::load(r.self_object())?;
    let x = r.tensor(0)?;
    if layer.return_indices {
        r.call(|| layer.try_forward_with_indices(&x))
    } else {
        r.call(|| layer.try_forward(&x))
    }
}

fn init_fractional_max_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let k = required(r, 0)?;
    let size = Optional::read(r, 1, None)?;
    let ratio = Optional::read(r, 2, None)?;
    let pair = Optional::read(r, 3, false)?;
    let samples = read_weight(r, 4)?;
    finish(r, move || nn::FractionalMaxPool3d::try_new_opts(k, size, ratio, pair, samples))
}
fn forward_fractional_max_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::FractionalMaxPool3d::load(r.self_object())?;
    let x = r.tensor(0)?;
    if layer.return_indices {
        r.call(|| layer.try_forward_with_indices(&x))
    } else {
        r.call(|| layer.try_forward(&x))
    }
}

fn max_pool_signature() -> String {
    let opts = nn::MaxPool2dOpts::default();
    format!(
        "__init__(PyObject* kernel_size, PyObject* stride=None, PyObject* padding={}, PyObject* \
         dilation={}, PyObject* return_indices=False, PyObject* ceil_mode={})",
        default_of(opts.padding),
        default_of(opts.dilation),
        default_of(opts.ceil_mode)
    )
}

fn init_max_pool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = nn::MaxPool1dOpts::default();
    let return_indices = Optional::read(r, 4, false)?;
    let opts = nn::MaxPool1dOpts {
        stride: Optional::read(r, 1, opts.stride)?,
        padding: Optional::read(r, 2, opts.padding)?,
        dilation: Optional::read(r, 3, opts.dilation)?,
        ceil_mode: Optional::read(r, 5, opts.ceil_mode)?,
    };
    let size: Size<1> = required(r, 0)?;
    finish(r, move || Ok(nn::MaxPool1d::new_opts(size, opts)))?;
    r.self_object().setattr("return_indices", return_indices)?;
    none(r.py())
}

/// The layer in Rust has only the first of the two results.
fn forward_max_pool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = r.self_object();
    if !layer.getattr("return_indices")?.is_truthy()? {
        return forward::<nn::MaxPool1d>(r);
    }
    let settings = PyDict::new(r.py());
    for name in ["stride", "padding", "dilation", "ceil_mode", "return_indices"] {
        settings.set_item(name, layer.getattr(name)?)?;
    }
    let function = r.py().import("torch2rust.nn.functional")?.getattr("max_pool1d")?;
    function.call((r.required(0)?, layer.getattr("kernel_size")?), Some(&settings))
}

options! {
    nn::AvgPool1dOpts { stride, padding, ceil_mode, count_include_pad }
}

fn init_avg_pool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (size, opts): (Size<1>, _) = (required(r, 0)?, Options::read(r, 1)?);
    finish(r, move || Ok(nn::AvgPool1d::new_opts(size, opts)))
}

fn init_max_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = nn::MaxPool3dOpts::default();
    let return_indices = Optional::read(r, 4, false)?;
    let opts = nn::MaxPool3dOpts {
        stride: Optional::read(r, 1, opts.stride)?,
        padding: Optional::read(r, 2, opts.padding)?,
        dilation: Optional::read(r, 3, opts.dilation)?,
        ceil_mode: Optional::read(r, 5, opts.ceil_mode)?,
    };
    let size: Size<3> = required(r, 0)?;
    finish(r, move || Ok(nn::MaxPool3d::new_opts(size, opts)))?;
    r.self_object().setattr("return_indices", return_indices)?;
    none(r.py())
}

/// The layer in Rust has only the first of the two results.
fn forward_max_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = r.self_object();
    if !layer.getattr("return_indices")?.is_truthy()? {
        return forward::<nn::MaxPool3d>(r);
    }
    let settings = PyDict::new(r.py());
    for name in ["stride", "padding", "dilation", "ceil_mode", "return_indices"] {
        settings.set_item(name, layer.getattr(name)?)?;
    }
    let function = r.py().import("torch2rust.nn.functional")?.getattr("max_pool3d")?;
    function.call((r.required(0)?, layer.getattr("kernel_size")?), Some(&settings))
}

options! {
    nn::AvgPool3dOpts { stride, padding, ceil_mode, count_include_pad, divisor_override }
}

fn init_avg_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (size, opts): (Size<3>, _) = (required(r, 0)?, Options::read(r, 1)?);
    finish(r, move || Ok(nn::AvgPool3d::new_opts(size, opts)))
}

fn init_max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = nn::MaxPool2dOpts::default();
    let return_indices = Optional::read(r, 4, false)?;
    let opts = nn::MaxPool2dOpts {
        stride: Optional::read(r, 1, opts.stride)?,
        padding: Optional::read(r, 2, opts.padding)?,
        dilation: Optional::read(r, 3, opts.dilation)?,
        ceil_mode: Optional::read(r, 5, opts.ceil_mode)?,
    };
    let size: Size<2> = required(r, 0)?;
    finish(r, move || Ok(nn::MaxPool2d::new_opts(size, opts)))?;
    r.self_object().setattr("return_indices", return_indices)?;
    none(r.py())
}

/// The layer in Rust has only the first of the two results.
fn forward_max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = r.self_object();
    if !layer.getattr("return_indices")?.is_truthy()? {
        return forward::<nn::MaxPool2d>(r);
    }
    let settings = PyDict::new(r.py());
    for name in ["stride", "padding", "dilation", "ceil_mode", "return_indices"] {
        settings.set_item(name, layer.getattr(name)?)?;
    }
    let function = r.py().import("torch2rust.nn.functional")?.getattr("max_pool2d")?;
    function.call((r.required(0)?, layer.getattr("kernel_size")?), Some(&settings))
}

options! {
    nn::AvgPool2dOpts { stride, padding, ceil_mode, count_include_pad, divisor_override }
}

fn init_avg_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (size, opts): (Size<2>, _) = (required(r, 0)?, Options::read(r, 1)?);
    finish(r, move || Ok(nn::AvgPool2d::new_opts(size, opts)))
}

fn init_adaptive_avg_pool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: nn::OutputSize<1> = required(r, 0)?;
    finish(r, move || Ok(nn::AdaptiveAvgPool1d::new(size)))?;

    none(r.py())
}

fn init_adaptive_avg_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: nn::OutputSize<3> = required(r, 0)?;
    finish(r, move || Ok(nn::AdaptiveAvgPool3d::new(size)))?;

    none(r.py())
}

fn init_adaptive_max_pool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: nn::OutputSize<1> = required(r, 0)?;
    finish(r, move || Ok(nn::AdaptiveMaxPool1d::new(size)))?;
    r.self_object().setattr("return_indices", Optional::read(r, 1, false)?)?;
    none(r.py())
}

fn forward_adaptive_max_pool1d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = r.self_object();
    if !layer.getattr("return_indices")?.is_truthy()? {
        return forward::<nn::AdaptiveMaxPool1d>(r);
    }
    let x = r.tensor(0)?;
    let size = nn::AdaptiveMaxPool1d::load(layer)?.output_size;
    r.call(|| nn::functional::try_adaptive_max_pool1d_with_indices(&x, size))
}

fn init_adaptive_max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: nn::OutputSize<2> = required(r, 0)?;
    finish(r, move || Ok(nn::AdaptiveMaxPool2d::new(size)))?;
    r.self_object().setattr("return_indices", Optional::read(r, 1, false)?)?;
    none(r.py())
}

fn forward_adaptive_max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = r.self_object();
    if !layer.getattr("return_indices")?.is_truthy()? {
        return forward::<nn::AdaptiveMaxPool2d>(r);
    }
    let x = r.tensor(0)?;
    let size = nn::AdaptiveMaxPool2d::load(layer)?.output_size;
    r.call(|| nn::functional::try_adaptive_max_pool2d_with_indices(&x, size))
}

fn init_adaptive_max_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: nn::OutputSize<3> = required(r, 0)?;
    finish(r, move || Ok(nn::AdaptiveMaxPool3d::new(size)))?;
    r.self_object().setattr("return_indices", Optional::read(r, 1, false)?)?;
    none(r.py())
}

fn forward_adaptive_max_pool3d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = r.self_object();
    if !layer.getattr("return_indices")?.is_truthy()? {
        return forward::<nn::AdaptiveMaxPool3d>(r);
    }
    let x = r.tensor(0)?;
    let size = nn::AdaptiveMaxPool3d::load(layer)?.output_size;
    r.call(|| nn::functional::try_adaptive_max_pool3d_with_indices(&x, size))
}

fn init_adaptive_avg_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: nn::OutputSize = required(r, 0)?;
    finish(r, move || Ok(nn::AdaptiveAvgPool2d::new(size)))
}

fn init_upsample<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: Option<nn::functional::InterpolateSize> = Optional::read(r, 0, None)?;
    let scale_factor: Option<nn::functional::ScaleFactor> = Optional::read(r, 1, None)?;
    let mode: nn::functional::InterpolateMode =
        Optional::read(r, 2, nn::functional::InterpolateMode::Nearest)?;
    let align_corners: Option<bool> = Optional::read(r, 3, None)?;
    let recompute_scale_factor: Option<bool> = Optional::read(r, 4, None)?;
    let opts = nn::UpsampleOpts { size, scale_factor, mode, align_corners, recompute_scale_factor };
    finish(r, move || Ok(nn::Upsample::new(opts)))
}

fn init_upsampling_nearest2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: Option<nn::functional::InterpolateSize> = Optional::read(r, 0, None)?;
    let scale_factor: Option<nn::functional::ScaleFactor> = Optional::read(r, 1, None)?;
    finish(r, move || Ok(nn::UpsamplingNearest2d::new(size, scale_factor)))
}

fn init_upsampling_bilinear2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let size: Option<nn::functional::InterpolateSize> = Optional::read(r, 0, None)?;
    let scale_factor: Option<nn::functional::ScaleFactor> = Optional::read(r, 1, None)?;
    finish(r, move || Ok(nn::UpsamplingBilinear2d::new(size, scale_factor)))
}

// Normalizations.

macro_rules! batch_norms {
    ($opts:ident; $($function:ident $load:ident $reset_stats:ident: $layer:ident;)*) => { $(
        fn $function<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let (num_features, mut opts): (_, nn::$opts) = (r.get(0)?, Options::read(r, 1)?);
            opts.bias = Optional::read(r, 7, opts.bias)?;
            finish_and_reset(r, move || nn::$layer::try_new_opts(num_features, opts))
        }

        /// Upgrades the entries from an old version before `Module` loads them.
        fn $load<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            upgrade::<nn::$layer>(r)?;
            load_from_state_dict(r)
        }

        fn $reset_stats<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let layer = nn::$layer::load(r.self_object())?;
            r.call(|| layer.try_reset_running_stats())
        }
    )* };
}

batch_norms! { BatchNormOpts;
    init_batch_norm1d load_batch_norm1d reset_stats1d: BatchNorm1d;
    init_batch_norm2d load_batch_norm2d reset_stats2d: BatchNorm2d;
    init_batch_norm3d load_batch_norm3d reset_stats3d: BatchNorm3d;
}

batch_norms! { InstanceNormOpts;
    init_instance_norm1d load_instance_norm1d reset_instance_stats1d: InstanceNorm1d;
    init_instance_norm2d load_instance_norm2d reset_instance_stats2d: InstanceNorm2d;
    init_instance_norm3d load_instance_norm3d reset_instance_stats3d: InstanceNorm3d;
}

/// The keyword `bias` comes after a star.
fn batch_norm_signature() -> String {
    let start = signature_with::<nn::BatchNormOpts>("__init__(int64_t num_features");
    let bias = default_of(nn::BatchNormOpts::default().bias);
    format!("{}, *, PyObject* bias={bias})", start.trim_end_matches(')'))
}

fn instance_norm_signature() -> String {
    let start = signature_with::<nn::InstanceNormOpts>("__init__(int64_t num_features");
    let bias = default_of(nn::InstanceNormOpts::default().bias);
    format!("{}, *, PyObject* bias={bias})", start.trim_end_matches(')'))
}

fn group_norm_signature() -> String {
    let start =
        signature_with::<nn::GroupNormOpts>("__init__(int64_t num_groups, int64_t num_channels");
    let bias = default_of(nn::GroupNormOpts::default().bias);
    format!("{}, *, PyObject* bias={bias})", start.trim_end_matches(')'))
}

/// Lets a layer change the entries of an older version ([`Module::upgrade_state`]).
fn upgrade<L: Fields + Module>(r: &PythonArgs) -> PyResult<()> {
    let (state_dict, prefix) = (r.required(0)?, r.text(1)?);
    let version = r.required(2)?.call_method1("get", ("version",))?.extract::<Option<i64>>()?;
    let layer = L::load(r.self_object())?;
    let mut own = Dict::new();
    for key in state_dict.try_iter()? {
        let key = key?;
        let name: String = key.extract()?;
        if let Some(name) = name.strip_prefix(&prefix)
            && let Some(tensor) = as_tensor(&state_dict.get_item(&key)?)
        {
            own.insert(name, tensor.shallow_clone());
        }
    }
    let known: Vec<String> = own.keys().map(|key| key.to_str().to_owned()).collect();
    layer.upgrade_state(&mut own, version).or_raise()?;
    for (name, value) in own.iter() {
        let name = name.to_str();
        if let IValue::Tensor(tensor) = value
            && !known.iter().any(|known| known == name)
        {
            let tensor = crate::python_variable::wrap(r.py(), tensor.shallow_clone())?;
            state_dict.set_item(format!("{prefix}{name}"), tensor)?;
        }
    }
    Ok(())
}

fn init_rms_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (shape, opts): (Vec<i64>, _) = (required(r, 0)?, Options::read(r, 1)?);
    finish_and_reset(r, move || nn::RMSNorm::try_uninit_opts(&shape[..], opts))
}

fn init_local_response_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (size, opts) = (r.get(0)?, Options::read(r, 1)?);
    finish(r, move || Ok(nn::LocalResponseNorm::new_opts(size, opts)))
}

fn init_layer_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (shape, opts): (Vec<i64>, _) = (required(r, 0)?, Options::read(r, 1)?);
    finish_and_reset(r, move || nn::LayerNorm::try_uninit_opts(&shape[..], opts))
}

fn init_group_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (groups, channels) = (r.get(0)?, r.get(1)?);
    let mut opts: nn::GroupNormOpts = Options::read(r, 2)?;
    opts.bias = Optional::read(r, 6, opts.bias)?;
    finish_and_reset(r, move || nn::GroupNorm::try_uninit_opts(groups, channels, opts))
}

// Embedding.

fn embedding_signature() -> String {
    let opts = nn::EmbeddingOpts::default();
    format!(
        "__init__(int64_t num_embeddings, int64_t embedding_dim, PyObject* padding_idx=None, PyObject* \
         max_norm=None, PyObject* norm_type={}, PyObject* scale_grad_by_freq={}, PyObject* sparse={}, \
         Tensor? _weight=None, PyObject* _freeze=False, Device? device=None, ScalarType? dtype=None)",
        default_of(opts.norm_type),
        default_of(opts.scale_grad_by_freq),
        default_of(opts.sparse)
    )
}

fn init_embedding<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (num_embeddings, embedding_dim) = (r.get(0)?, r.get(1)?);
    let defaults = nn::EmbeddingOpts::default();
    let (device, dtype) = read_factory(r, 9)?;
    let opts = nn::EmbeddingOpts {
        padding_idx: Optional::read(r, 2, defaults.padding_idx)?,
        max_norm: Optional::read(r, 3, defaults.max_norm)?,
        norm_type: Optional::read(r, 4, defaults.norm_type)?,
        scale_grad_by_freq: Optional::read(r, 5, defaults.scale_grad_by_freq)?,
        sparse: Optional::read(r, 6, defaults.sparse)?,
        device,
        dtype,
    };
    let freeze = Optional::read(r, 8, false)?;
    let Some(weight) = r.optional_tensor(7)? else {
        finish_and_reset(r, move || {
            nn::Embedding::try_uninit_opts(num_embeddings, embedding_dim, opts)
        })?;
        if freeze {
            r.self_object().getattr("weight")?.call_method1("requires_grad_", (false,))?;
        }
        return finish_embedding(r);
    };
    if weight.sizes()[..] != [num_embeddings, embedding_dim] {
        return Err(pyo3::exceptions::PyAssertionError::new_err(
            "Shape of weight does not match num_embeddings and embedding_dim",
        ));
    }
    let opts = nn::EmbeddingFromPretrainedOpts {
        freeze,
        padding_idx: opts.padding_idx,
        max_norm: opts.max_norm,
        norm_type: opts.norm_type,
        scale_grad_by_freq: opts.scale_grad_by_freq,
        sparse: opts.sparse,
    };
    finish(r, || nn::Embedding::try_from_pretrained_opts(&*weight, opts))?;
    finish_embedding(r)
}

fn finish_embedding<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().setattr("sparse", false)?;
    none(r.py())
}

options! {
    nn::EmbeddingFromPretrainedOpts {
        freeze, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse
    }
}

/// `Embedding.from_pretrained`.
fn from_pretrained<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (class, weight) = (r.required(0)?, r.tensor(1)?);
    let opts: nn::EmbeddingFromPretrainedOpts = Options::read(r, 2)?;
    if weight.dim() != 2 {
        return Err(pyo3::exceptions::PyAssertionError::new_err(
            "Embeddings parameter is expected to be 2-dimensional",
        ));
    }
    let options = pyo3::types::PyDict::new(r.py());
    options.set_item("num_embeddings", weight.sizes()[0])?;
    options.set_item("embedding_dim", weight.sizes()[1])?;
    options.set_item("_weight", r.required(1)?)?;
    options.set_item("_freeze", opts.freeze)?;
    options.set_item("padding_idx", opts.padding_idx)?;
    options.set_item("max_norm", opts.max_norm)?;
    options.set_item("norm_type", opts.norm_type)?;
    options.set_item("scale_grad_by_freq", opts.scale_grad_by_freq)?;
    options.set_item("sparse", opts.sparse)?;
    class.call((), Some(&options))
}

// Dropout, Flatten and activation functions.

fn init_dropout<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = Options::read(r, 0)?;
    finish(r, move || nn::Dropout::try_new_opts(opts))
}

fn init_fold<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let output: Size<2> = required(r, 0)?;
    let kernel: Size<2> = required(r, 1)?;
    let opts = Options::read(r, 2)?;
    finish(r, move || Ok(nn::Fold::new_opts(output, kernel, opts)))
}

fn init_unfold<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let kernel: Size<2> = required(r, 0)?;
    let opts = Options::read(r, 1)?;
    finish(r, move || Ok(nn::Unfold::new_opts(kernel, opts)))
}

fn init_unflatten<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    use pyo3::exceptions::PyTypeError;
    use pyo3::types::{PyInt, PyList, PyTuple};
    let (dim, size) = (r.required(0)?, r.required(1)?);
    let named = dim.is_instance_of::<PyString>();
    if !named && !dim.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err("invalid argument type for dim parameter"));
    }
    let kind = if named { "tuples" } else { "ints" };
    if !(size.is_instance_of::<PyTuple>() || (!named && size.is_instance_of::<PyList>())) {
        return Err(PyTypeError::new_err(format!(
            "unflattened_size must be a tuple of {kind}, but found type {}",
            size.get_type().name()?
        )));
    }
    for (index, value) in size.try_iter()?.enumerate() {
        let value = value?;
        if !(if named {
            value.is_instance_of::<PyTuple>()
        } else {
            value.is_instance_of::<PyInt>()
        }) {
            return Err(PyTypeError::new_err(format!(
                "unflattened_size must be tuple of {kind}, but found element of type {} at pos {index}",
                value.get_type().name()?
            )));
        }
    }
    let slf = r.self_object();
    init_state(slf)?;
    slf.setattr("dim", dim)?;
    slf.setattr("unflattened_size", size)?;
    none(r.py())
}

fn unflatten_forward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    r.required(0)?
        .call_method1("unflatten", (slf.getattr("dim")?, slf.getattr("unflattened_size")?))
}

fn unflatten_repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    format!("dim={}, unflattened_size={}", slf.getattr("dim")?, slf.getattr("unflattened_size")?)
        .into_bound_py_any(r.py())
}

fn init_flatten<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = Options::read(r, 0)?;
    finish(r, move || Ok(nn::Flatten::new_opts(opts)))
}

fn init_relu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = Options::read(r, 0)?;
    finish(r, move || Ok(nn::ReLU::new_opts(opts)))
}

fn init_silu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = Options::read(r, 0)?;
    finish(r, move || Ok(nn::SiLU::new_opts(opts)))
}

fn init_leaky_relu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = Options::read(r, 0)?;
    finish(r, move || Ok(nn::LeakyReLU::new_opts(opts)))
}

fn init_rrelu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = Options::read(r, 0)?;
    finish(r, move || Ok(nn::RReLU::new_opts(opts)))
}

fn gelu_signature() -> String {
    format!("__init__(PyObject* approximate='{}')", nn::GELUOpts::default().approximate)
}

fn init_gelu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let approximate = nn::GELUOpts::default().approximate.to_owned();
    let approximate: String = Optional::read(r, 0, approximate)?;
    finish(r, || Ok(nn::GELU::new_opts(nn::GELUOpts { approximate: &approximate })))
}

fn init_softmax<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let dim: Option<i64> = Optional::read(r, 0, None)?;
    finish(r, move || Ok(nn::Softmax::new(dim)))
}

fn init_log_softmax<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let dim: Option<i64> = Optional::read(r, 0, None)?;
    finish(r, move || Ok(nn::LogSoftmax::new(dim)))
}

// Attention.

fn init_attention<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (embed_dim, num_heads, opts) = (r.get(0)?, r.get(1)?, Options::read(r, 2)?);
    finish(r, move || nn::MultiheadAttention::try_uninit_opts(embed_dim, num_heads, opts))?;
    let slf = r.self_object();
    let is_packed = !slf.getattr("in_proj_weight")?.is_none();
    slf.setattr("_qkv_same_embed_dim", is_packed)?;
    slf.call_method0("_reset_parameters")
}

fn attention_signature() -> String {
    let opts = nn::MultiheadAttentionForwardOpts::default();
    format!(
        "forward(Tensor query, Tensor key, Tensor value, Tensor? key_padding_mask=None, PyObject* \
         need_weights={}, Tensor? attn_mask=None, PyObject* average_attn_weights={}, PyObject* \
         is_causal={})",
        default_of(opts.need_weights),
        default_of(opts.average_attn_weights),
        default_of(opts.is_causal)
    )
}

fn merge_masks<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    use crate::utils::wrap_outputs::IntoObject;
    let layer = nn::MultiheadAttention::load(r.self_object())?;
    let (mask, padding, query) = (r.optional_tensor(0)?, r.optional_tensor(1)?, r.tensor(2)?);
    let (merged, kind) =
        without_gil(r.py(), || layer.try_merge_masks(mask.as_deref(), padding.as_deref(), &query))?;
    (merged.into_object(r.py())?, kind).into_bound_py_any(r.py())
}

fn forward_attention<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::MultiheadAttention::load(r.self_object())?;
    let (query, key, value) = (r.tensor(0)?, r.tensor(1)?, r.tensor(2)?);
    let (key_padding_mask, attn_mask) = (r.optional_tensor(3)?, r.optional_tensor(5)?);
    let defaults = nn::MultiheadAttentionForwardOpts::default();
    let (need_weights, average_attn_weights, is_causal) = (
        Optional::read(r, 4, defaults.need_weights)?,
        Optional::read(r, 6, defaults.average_attn_weights)?,
        Optional::read(r, 7, defaults.is_causal)?,
    );
    r.call(|| {
        let opts = nn::MultiheadAttentionForwardOpts {
            key_padding_mask: key_padding_mask.as_deref(),
            need_weights,
            attn_mask: attn_mask.as_deref(),
            average_attn_weights,
            is_causal,
        };
        layer.try_forward_opts(&query, &key, &value, opts)
    })
}

// Losses.

fn read_weight(r: &PythonArgs, i: usize) -> PyResult<Option<Buffer>> {
    Ok(r.optional_tensor(i)?.map(|weight| Buffer::new(&*weight)))
}

const SIMPLE_LOSS: Legacy = Legacy { size_average: 0, reduce: 1, reduction: 2 };

fn simple_loss_signature() -> String {
    let reduction = default_of(Reduction::default());
    format!(
        "__init__(PyObject* size_average=None, PyObject* reduce=None, PyObject* reduction={reduction})"
    )
}

fn init_l1_loss<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let reduction = SIMPLE_LOSS.read(r)?;
    finish(r, move || Ok(nn::L1Loss { reduction }))
}

fn init_mse_loss<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let reduction = SIMPLE_LOSS.read(r)?;
    finish(r, move || Ok(nn::MSELoss { reduction }))
}

fn nll_loss_signature() -> String {
    let opts = nn::NLLLossOpts::default();
    format!(
        "__init__(Tensor? weight=None, PyObject* size_average=None, int64_t ignore_index={}, PyObject* \
         reduce=None, PyObject* reduction={})",
        opts.ignore_index,
        default_of(opts.reduction)
    )
}

const CLASS_LOSS: Legacy = Legacy { size_average: 1, reduce: 3, reduction: 4 };

fn init_nll_loss<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (weight, ignore_index) = (read_weight(r, 0)?, r.get(2)?);
    let reduction = CLASS_LOSS.read(r)?;
    finish(r, move || Ok(nn::NLLLoss { weight, ignore_index, reduction }))
}

fn cross_entropy_signature() -> String {
    let opts = nn::CrossEntropyLossOpts::default();
    let smoothing = default_of(opts.label_smoothing);
    let start = format!(
        "__init__(Tensor? weight=None, PyObject* size_average=None, int64_t ignore_index={}, PyObject* \
         reduce=None, PyObject* reduction={}",
        opts.ignore_index,
        default_of(opts.reduction)
    );
    format!("{start}, double label_smoothing={smoothing})")
}

fn init_cross_entropy<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (weight, ignore_index, label_smoothing) = (read_weight(r, 0)?, r.get(2)?, r.get(5)?);
    let reduction = CLASS_LOSS.read(r)?;
    finish(r, move || Ok(nn::CrossEntropyLoss { weight, ignore_index, reduction, label_smoothing }))
}

fn bce_signature() -> String {
    let reduction = default_of(nn::BCEWithLogitsLossOpts::default().reduction);
    format!(
        "__init__(Tensor? weight=None, PyObject* size_average=None, PyObject* reduce=None, PyObject* \
         reduction={reduction}, Tensor? pos_weight=None)"
    )
}

fn init_bce<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (weight, pos_weight) = (read_weight(r, 0)?, read_weight(r, 4)?);
    let reduction = Legacy { size_average: 1, reduce: 2, reduction: 3 }.read(r)?;
    finish(r, move || Ok(nn::BCEWithLogitsLoss { weight, pos_weight, reduction }))
}

fn forward_loss<'py, L>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>>
where
    L: Fields + for<'a> Forward<(&'a Tensor, &'a Tensor), Output = Tensor>,
{
    let (loss, input, target) = (L::load(r.self_object())?, r.tensor(0)?, r.tensor(1)?);
    r.call(|| loss.try_forward((&input, &target)))
}

macro_rules! loss {
    ($init:expr, $forward:path) => {
        vec![$init, binding!(Class, c"forward", ["forward(Tensor input, Tensor target)"], $forward)]
    };
}

/// Makes the classes of one Python file.
struct File<'a, 'py> {
    place: &'a Bound<'py, PyModule>,
    name: &'a str,
}

impl<'py> File<'_, 'py> {
    fn add(
        &self,
        name: &str,
        base: &Bound<'py, PyType>,
        doc: &str,
        methods: Vec<&'static Binding>,
    ) -> PyResult<Bound<'py, PyType>> {
        let module = format!("torch2rust.nn.modules.{}", self.name);
        let class = NewClass { name, module: &module, doc, base: Some(base), methods };
        let class = class.make(self.place.py())?;
        self.place.add(name, &class)?;
        Ok(class)
    }
}

#[path = "embedding_bag.rs"]
pub(super) mod embedding_bag;

#[path = "activation.rs"]
mod activation;
#[path = "loss.rs"]
pub(super) mod loss;

#[path = "bilinear.rs"]
mod bilinear;
#[path = "cross_map.rs"]
mod cross_map;
#[path = "rnn.rs"]
mod rnn;

pub fn init(place: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = place.py();
    let module = MODULE.get(py);
    let file = |name| File { place, name };
    bilinear::register(&file("linear"), module)?;
    cross_map::register(&file("normalization"), module)?;
    rnn::register(&file("rnn"), module)?;

    let linear = file("linear");
    let methods = vec![
        binding!(
            Class, c"__init__", ["__init__(PyObject* *args, PyObject* **kwargs)"], any init_identity
        ),
        binding!(Class, c"forward", ["forward(PyObject* input)"], forward_identity),
    ];
    linear.add(
        "Identity",
        module,
        "Returns its input. It can take the place of any layer.",
        methods,
    )?;
    let mut methods = with_reset!(nn::Linear, layer!(nn::Linear));
    methods.push(init!("int64_t in_features, int64_t out_features", nn::LinearOpts, init_linear));
    let doc = "Computes `x @ weight.T + bias`.\n\n`weight` has the shape `(out_features, in_features)`. Both \
               parameters are drawn from a uniform distribution between `-1 / sqrt(in_features)` and `1 / \
               sqrt(in_features)`.\n";
    let linear_class = linear.add("Linear", module, doc, methods)?;
    let doc = "The last projection of `MultiheadAttention`: a `Linear`.\n";
    linear.add("NonDynamicallyQuantizableLinear", &linear_class, doc, Vec::new())?;

    let conv = file("conv");
    let base = conv.add("_ConvNd", module, "What all convolutions are.\n", Vec::new())?;
    let mut methods = with_reset!(nn::Conv1d, layer!(nn::Conv1d));
    methods.push(init!(
        "int64_t in_channels, int64_t out_channels, PyObject* kernel_size",
        nn::Conv1dOpts,
        init_conv1d
    ));
    let doc = "Computes each element of the output from a window of a signal of the shape `(N, in_channels, \
               L)`.\n\n`padding` can be a number, `'same'` or `'valid'`, and `padding_mode` `'zeros'`, \
               `'reflect'`, `'replicate'` or `'circular'`.\n";
    conv.add("Conv1d", &base, doc, methods)?;
    let mut methods = with_reset!(nn::Conv2d, layer!(nn::Conv2d));
    methods.push(init!(
        "int64_t in_channels, int64_t out_channels, PyObject* kernel_size",
        nn::Conv2dOpts,
        init_conv2d
    ));
    let doc = "Computes each element of the output from a window of an image of the shape `(N, in_channels, \
               H, W)`.\n\n`kernel_size`, `stride`, `padding` and `dilation` are a number, or a tuple with one \
               for the height and one for the width. `padding` can also be `'same'` or `'valid'`, and \
               `padding_mode` is `'zeros'`, `'reflect'`, `'replicate'` or `'circular'`.\n";
    conv.add("Conv2d", &base, doc, methods)?;
    let mut methods = with_reset!(nn::Conv3d, layer!(nn::Conv3d));
    methods.push(init!(
        "int64_t in_channels, int64_t out_channels, PyObject* kernel_size",
        nn::Conv3dOpts,
        init_conv3d
    ));
    conv.add("Conv3d", &base, "Convolution over a volume.\n", methods)?;
    let transpose =
        conv.add("_ConvTransposeNd", &base, "Transposed convolutions.\n", Vec::new())?;
    macro_rules! add_transpose {
        ($layer:ident, $opts:ident, $init:ident, $forward:ident) => {{
            let methods = with_reset!(
                nn::$layer,
                vec![
                    binding!(
                        Class,
                        c"forward",
                        ["forward(Tensor input, IntArrayRef? output_size=None)"],
                        $forward
                    ),
                    binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::$layer>),
                    init!(
                        "int64_t in_channels, int64_t out_channels, PyObject* kernel_size",
                        nn::$opts,
                        $init
                    ),
                ]
            );
            conv.add(stringify!($layer), &transpose, "Transposed convolution.\n", methods)?;
        }};
    }
    add_transpose!(ConvTranspose1d, ConvTranspose1dOpts, init_transpose1d, forward_transpose1d);
    add_transpose!(ConvTranspose2d, ConvTranspose2dOpts, init_transpose2d, forward_transpose2d);
    add_transpose!(ConvTranspose3d, ConvTranspose3dOpts, init_transpose3d, forward_transpose3d);

    let padding = file("padding");
    let circular_base =
        padding.add("_CircularPadNd", module, "Base for circular padding.\n", Vec::new())?;
    let replication_base =
        padding.add("_ReplicationPadNd", module, "Base for replication padding.\n", Vec::new())?;
    let reflection_base =
        padding.add("_ReflectionPadNd", module, "Base for reflection padding.\n", Vec::new())?;
    let constant_base =
        padding.add("_ConstantPadNd", module, "Base for constant padding.\n", Vec::new())?;
    macro_rules! padding_layer {
        ($name:ident, $n:literal, $base:expr, $signature:literal $(, $value:ident)?) => {{
            let mut methods = layer!(nn::$name);
            fn init_pad<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                let padding = required::<[i64; $n]>(r, 0)?;
                $(let $value: f64 = required(r, 1)?;)?
                finish(r, move || Ok(nn::$name::new(padding $(, $value)?)))
            }
            methods.push(binding!(Class, c"__init__", [$signature], init_pad));
            padding.add(stringify!($name), $base, "Pads the last dimensions of the input.\n", methods)?
        }};
    }
    let constant = padding_layer!(
        ConstantPad1d,
        2,
        &constant_base,
        "__init__(PyObject* padding, double value)",
        value
    );
    padding_layer!(ReflectionPad1d, 2, &reflection_base, "__init__(PyObject* padding)");
    padding_layer!(ReplicationPad1d, 2, &replication_base, "__init__(PyObject* padding)");
    padding_layer!(CircularPad1d, 2, &circular_base, "__init__(PyObject* padding)");
    padding_layer!(ZeroPad1d, 2, &constant, "__init__(PyObject* padding)");
    let constant = padding_layer!(
        ConstantPad2d,
        4,
        &constant_base,
        "__init__(PyObject* padding, double value)",
        value
    );
    padding_layer!(ReflectionPad2d, 4, &reflection_base, "__init__(PyObject* padding)");
    padding_layer!(ReplicationPad2d, 4, &replication_base, "__init__(PyObject* padding)");
    padding_layer!(CircularPad2d, 4, &circular_base, "__init__(PyObject* padding)");
    padding_layer!(ZeroPad2d, 4, &constant, "__init__(PyObject* padding)");
    let constant = padding_layer!(
        ConstantPad3d,
        6,
        &constant_base,
        "__init__(PyObject* padding, double value)",
        value
    );
    padding_layer!(ReflectionPad3d, 6, &reflection_base, "__init__(PyObject* padding)");
    padding_layer!(ReplicationPad3d, 6, &replication_base, "__init__(PyObject* padding)");
    padding_layer!(CircularPad3d, 6, &circular_base, "__init__(PyObject* padding)");
    padding_layer!(ZeroPad3d, 6, &constant, "__init__(PyObject* padding)");
    let pooling = file("pooling");
    let base = pooling.add("_MaxPoolNd", module, "What all max poolings are.\n", Vec::new())?;
    let mut methods = layer!(nn::MaxPool1d, forward_max_pool1d);
    methods.push(binding!(Class, c"__init__", max_pool_signature, init_max_pool1d, ""));
    let doc = "The largest element of each window. `stride` is `kernel_size` if it is not given.\n";
    pooling.add("MaxPool1d", &base, doc, methods)?;
    let mut methods = layer!(nn::MaxPool3d, forward_max_pool3d);
    methods.push(binding!(Class, c"__init__", max_pool_signature, init_max_pool3d, ""));
    let doc = "The largest element of each window. `stride` is `kernel_size` if it is not given.\n";
    pooling.add("MaxPool3d", &base, doc, methods)?;
    let mut methods = layer!(nn::MaxPool2d, forward_max_pool2d);
    methods.push(binding!(Class, c"__init__", max_pool_signature, init_max_pool2d, ""));
    let doc = "The largest element of each window. `stride` is `kernel_size` if it is not given.\n";
    pooling.add("MaxPool2d", &base, doc, methods)?;
    let base = pooling.add("_AvgPoolNd", module, "What all average poolings are.\n", Vec::new())?;
    let mut methods = layer!(nn::AvgPool1d);
    methods.push(init!("PyObject* kernel_size", nn::AvgPool1dOpts, init_avg_pool1d));
    let doc = "The mean of each window. `stride` is `kernel_size` if it is not given.\n";
    pooling.add("AvgPool1d", &base, doc, methods)?;
    let mut methods = layer!(nn::AvgPool3d);
    methods.push(init!("PyObject* kernel_size", nn::AvgPool3dOpts, init_avg_pool3d));
    let doc = "The mean of each window. `stride` is `kernel_size` if it is not given.\n";
    pooling.add("AvgPool3d", &base, doc, methods)?;
    let mut methods = layer!(nn::AvgPool2d);
    methods.push(init!("PyObject* kernel_size", nn::AvgPool2dOpts, init_avg_pool2d));
    let doc = "The mean of each window. `stride` is `kernel_size` if it is not given.\n";
    pooling.add("AvgPool2d", &base, doc, methods)?;
    let base =
        pooling.add("_AdaptiveAvgPoolNd", module, "What they have in common.\n", Vec::new())?;
    let mut methods = layer!(nn::AdaptiveAvgPool2d);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* output_size)"],
        init_adaptive_avg_pool2d
    ));
    let doc = "The means of as many windows as the output shall have elements. `None` in `output_size` \
               keeps the size of the input.\n";
    pooling.add("AdaptiveAvgPool2d", &base, doc, methods)?;

    let mut methods = layer!(nn::AdaptiveAvgPool1d);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* output_size)"],
        init_adaptive_avg_pool1d
    ));
    pooling.add("AdaptiveAvgPool1d", &base, "Adaptive pooling.", methods)?;

    let mut methods = layer!(nn::AdaptiveAvgPool3d);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* output_size)"],
        init_adaptive_avg_pool3d
    ));
    pooling.add("AdaptiveAvgPool3d", &base, "Adaptive pooling.", methods)?;
    let base =
        pooling.add("_AdaptiveMaxPoolNd", module, "Adaptive maximum pooling.", Vec::new())?;
    let mut methods = layer!(nn::AdaptiveMaxPool1d, forward_adaptive_max_pool1d);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* output_size, PyObject* return_indices=False)"],
        init_adaptive_max_pool1d
    ));
    pooling.add("AdaptiveMaxPool1d", &base, "Adaptive pooling.", methods)?;

    let mut methods = layer!(nn::AdaptiveMaxPool2d, forward_adaptive_max_pool2d);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* output_size, PyObject* return_indices=False)"],
        init_adaptive_max_pool2d
    ));
    pooling.add("AdaptiveMaxPool2d", &base, "Adaptive pooling.", methods)?;

    let mut methods = layer!(nn::AdaptiveMaxPool3d, forward_adaptive_max_pool3d);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* output_size, PyObject* return_indices=False)"],
        init_adaptive_max_pool3d
    ));
    pooling.add("AdaptiveMaxPool3d", &base, "Adaptive pooling.", methods)?;
    let base =
        pooling.add("_MaxUnpoolNd", module, "Partial inverse of maximum pooling.", Vec::new())?;
    pooling.add(
        "MaxUnpool1d",
        &base,
        "Partial inverse of maximum pooling.",
        vec![
            binding!(
                Class,
                c"__init__",
                ["__init__(PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0)"],
                init_max_unpool1d
            ),
            binding!(
                Class,
                c"forward",
                ["forward(Tensor input, Tensor indices, PyObject* output_size=None)"],
                forward_max_unpool1d
            ),
            binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::MaxUnpool1d>),
        ],
    )?;
    pooling.add(
        "MaxUnpool2d",
        &base,
        "Partial inverse of maximum pooling.",
        vec![
            binding!(
                Class,
                c"__init__",
                ["__init__(PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0)"],
                init_max_unpool2d
            ),
            binding!(
                Class,
                c"forward",
                ["forward(Tensor input, Tensor indices, PyObject* output_size=None)"],
                forward_max_unpool2d
            ),
            binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::MaxUnpool2d>),
        ],
    )?;
    pooling.add(
        "MaxUnpool3d",
        &base,
        "Partial inverse of maximum pooling.",
        vec![
            binding!(
                Class,
                c"__init__",
                ["__init__(PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0)"],
                init_max_unpool3d
            ),
            binding!(
                Class,
                c"forward",
                ["forward(Tensor input, Tensor indices, PyObject* output_size=None)"],
                forward_max_unpool3d
            ),
            binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::MaxUnpool3d>),
        ],
    )?;
    let mut methods = layer!(nn::FractionalMaxPool2d, forward_fractional_max_pool2d);
    methods.push(binding!(Class,c"__init__",["__init__(PyObject* kernel_size, PyObject* output_size=None, PyObject* output_ratio=None, PyObject* return_indices=False, Tensor? _random_samples=None)"],init_fractional_max_pool2d));
    pooling.add("FractionalMaxPool2d", module, "Fractional maximum pooling.", methods)?;
    let mut methods = layer!(nn::FractionalMaxPool3d, forward_fractional_max_pool3d);
    methods.push(binding!(Class,c"__init__",["__init__(PyObject* kernel_size, PyObject* output_size=None, PyObject* output_ratio=None, PyObject* return_indices=False, Tensor? _random_samples=None)"],init_fractional_max_pool3d));
    pooling.add("FractionalMaxPool3d", module, "Fractional maximum pooling.", methods)?;
    let base = pooling.add("_LPPoolNd", module, "Power-average pooling.", Vec::new())?;
    pooling.add("LPPool1d",&base,"Power-average pooling.",vec![
        binding!(Class,c"__init__",["__init__(PyObject* norm_type, PyObject* kernel_size, PyObject* stride=None, PyObject* ceil_mode=False)"],init_lp_pool1d),
        binding!(Class,c"forward",["forward(Tensor input)"],forward_lp_pool1d),
        binding!(Class,c"extra_repr",["extra_repr()"],lp_repr),
    ])?;
    pooling.add("LPPool2d",&base,"Power-average pooling.",vec![
        binding!(Class,c"__init__",["__init__(PyObject* norm_type, PyObject* kernel_size, PyObject* stride=None, PyObject* ceil_mode=False)"],init_lp_pool2d),
        binding!(Class,c"forward",["forward(Tensor input)"],forward_lp_pool2d),
        binding!(Class,c"extra_repr",["extra_repr()"],lp_repr),
    ])?;
    pooling.add("LPPool3d",&base,"Power-average pooling.",vec![
        binding!(Class,c"__init__",["__init__(PyObject* norm_type, PyObject* kernel_size, PyObject* stride=None, PyObject* ceil_mode=False)"],init_lp_pool3d),
        binding!(Class,c"forward",["forward(Tensor input)"],forward_lp_pool3d),
        binding!(Class,c"extra_repr",["extra_repr()"],lp_repr),
    ])?;
    let upsampling = file("upsampling");
    let mut methods = layer!(nn::Upsample);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* size=None, PyObject* scale_factor=None, PyObject* mode='nearest', \
             PyObject* align_corners=None, PyObject* recompute_scale_factor=None)"],
        init_upsample
    ));
    let upsample_cls = upsampling.add(
        "Upsample",
        module,
        "Upsamples a given multi-channel 1D, 2D or 3D signal.\n",
        methods,
    )?;
    let mut methods = layer!(nn::UpsamplingNearest2d);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* size=None, PyObject* scale_factor=None)"],
        init_upsampling_nearest2d
    ));
    upsampling.add(
        "UpsamplingNearest2d",
        &upsample_cls,
        "Applies a 2D nearest neighbor upsampling.\n",
        methods,
    )?;
    let mut methods = layer!(nn::UpsamplingBilinear2d);
    methods.push(binding!(
        Class,
        c"__init__",
        ["__init__(PyObject* size=None, PyObject* scale_factor=None)"],
        init_upsampling_bilinear2d
    ));
    upsampling.add(
        "UpsamplingBilinear2d",
        &upsample_cls,
        "Applies a 2D bilinear upsampling.\n",
        methods,
    )?;

    batch_norms(&file("batchnorm"), &file("instancenorm"), module)?;

    let norm = file("normalization");
    let mut methods = with_reset!(
        nn::RMSNorm,
        vec![
            binding!(Class, c"forward", ["forward(Tensor x)"], forward::<nn::RMSNorm>),
            binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::RMSNorm>),
        ]
    );
    methods.push(init!("PyObject* normalized_shape", nn::RMSNormOpts, init_rms_norm));
    norm.add("RMSNorm", module, "Normalizes by the root mean square.\n", methods)?;
    let mut methods = layer!(nn::LocalResponseNorm);
    methods.push(init!("int64_t size", nn::LocalResponseNormOpts, init_local_response_norm));
    norm.add("LocalResponseNorm", module, "Normalizes across neighbouring channels.\n", methods)?;
    let mut methods = with_reset!(nn::LayerNorm, layer!(nn::LayerNorm));
    methods.push(init!("PyObject* normalized_shape", nn::LayerNormOpts, init_layer_norm));
    let doc = "Shifts and scales the elements of the last dimensions, whose sizes are `normalized_shape`, to a \
               mean of 0 and a variance of 1, and then multiplies them by `weight` and adds `bias`.\n";
    norm.add("LayerNorm", module, doc, methods)?;
    let mut methods = with_reset!(nn::GroupNorm, layer!(nn::GroupNorm));
    methods.push(binding!(Class, c"__init__", group_norm_signature, init_group_norm, ""));
    let doc =
        "Like `LayerNorm`, but over groups of channels. `num_groups` must divide `num_channels`.\n";
    norm.add("GroupNorm", module, doc, methods)?;

    let mut methods = with_reset!(nn::Embedding, layer!(nn::Embedding));
    methods.push(binding!(Class, c"__init__", embedding_signature, init_embedding, ""));
    let doc = "A table of vectors. The input has the numbers of rows, and the output has the rows.\n\nThe row \
               `padding_idx` gets no gradient. `max_norm` shortens the rows that are longer when they are \
               used.\n";
    let embedding = file("sparse").add("Embedding", module, doc, methods)?;
    let function: &'static Binding = binding!(
        Torch,
        c"from_pretrained",
        || signature_with::<nn::EmbeddingFromPretrainedOpts>(
            "from_pretrained(PyObject* cls, Tensor embeddings"
        ),
        from_pretrained,
        "Makes an `Embedding` from a table that exists."
    );
    let function = function.function(py, "torch2rust.nn.modules.sparse")?;
    let method = crate::utils::disable_torch_function::class_method(py, function)?;
    embedding.setattr("from_pretrained", method)?;
    embedding_bag::register(&file("sparse"), module)?;

    let dropout = file("dropout");
    let base = dropout.add("_DropoutNd", module, "What all dropouts are.\n", Vec::new())?;
    let mut methods = layer!(nn::Dropout);
    methods.push(init!("", nn::DropoutOpts, init_dropout));
    let doc = "Sets elements to zero with the probability `p` during training, and divides the others by `1 - \
               p`.\n";
    dropout.add("Dropout", &base, doc, methods)?;
    macro_rules! add_dropout {
        ($layer:ident, $doc:literal) => {{
            let mut methods = layer!(nn::$layer);
            methods.push(init!("", nn::DropoutOpts, init_dropout));
            dropout.add(stringify!($layer), &base, $doc, methods)?;
        }};
    }
    add_dropout!(Dropout1d, "Drops whole channels of a sequence.");
    add_dropout!(Dropout2d, "Drops whole channels of an image.");
    add_dropout!(Dropout3d, "Drops whole channels of a volume.");
    add_dropout!(AlphaDropout, "Applies alpha dropout during training.");
    add_dropout!(FeatureAlphaDropout, "Applies alpha dropout to whole channels during training.");

    macro_rules! shuffle {
        ($file:literal, $name:ident, $signature:literal) => {{
            fn init_shuffle<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                let factor = r.get(0)?;
                finish(r, move || Ok(nn::$name::new(factor)))
            }
            let mut methods = layer!(nn::$name);
            methods.push(binding!(Class, c"__init__", [$signature], init_shuffle));
            file($file).add(
                stringify!($name),
                module,
                "Rearranges channels and spatial dimensions.",
                methods,
            )?;
        }};
    }
    shuffle!("pixelshuffle", PixelShuffle, "__init__(int64_t upscale_factor)");
    shuffle!("pixelshuffle", PixelUnshuffle, "__init__(int64_t downscale_factor)");
    shuffle!("channelshuffle", ChannelShuffle, "__init__(int64_t groups)");

    let mut methods = layer!(nn::Flatten);
    methods.push(init!("", nn::FlattenOpts, init_flatten));
    let doc = "Joins the dimensions from `start_dim` to `end_dim`. The first one is that of the batch, which \
               stays by default.\n";
    file("flatten").add("Flatten", module, doc, methods)?;
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            ["__init__(PyObject* dim, PyObject* unflattened_size)"],
            init_unflatten
        ),
        binding!(Class, c"forward", ["forward(Tensor input)"], unflatten_forward),
        binding!(Class, c"extra_repr", ["extra_repr()"], unflatten_repr),
    ];
    let unflatten =
        file("flatten").add("Unflatten", module, "Splits one dimension into several.", methods)?;
    let builtins = py.import("builtins")?;
    let tuple = builtins.getattr("tuple")?;
    let pair = tuple.get_item((builtins.getattr("str")?, builtins.getattr("int")?))?;
    unflatten.setattr("NamedShape", tuple.get_item(pair)?)?;

    let mut methods = layer!(nn::Fold);
    methods.push(init!("PyObject* output_size, PyObject* kernel_size", nn::FoldOpts, init_fold));
    file("fold").add("Fold", module, "Sums overlapping image blocks.", methods)?;
    let mut methods = layer!(nn::Unfold);
    methods.push(init!("PyObject* kernel_size", nn::UnfoldOpts, init_unfold));
    file("fold").add("Unfold", module, "Extracts sliding image blocks.", methods)?;

    activations(&file("activation"), module)?;
    loss::distances(&file("distance"), module)?;
    losses(&file("loss"), module)
}

fn batch_norms(
    file: &File<'_, '_>,
    instance: &File<'_, '_>,
    module: &Bound<'_, PyType>,
) -> PyResult<()> {
    let base = file.add("_NormBase", module, "What all batch norms are.\n", Vec::new())?;
    base.setattr("_version", 2)?;
    let instance_base =
        instance.add("_InstanceNorm", &base, "Base for instance normalization.\n", Vec::new())?;
    let base = file.add("_BatchNorm", &base, "What all batch norms are.\n", Vec::new())?;
    macro_rules! methods {
        ($signature:path, $layer:ty, $init:path, $load:path, $reset:path) => {{
            let mut methods = with_reset!($layer, layer!($layer));
            methods.push(binding!(Class, c"__init__", $signature, $init, ""));
            methods.push(binding!(
                Class, c"_load_from_state_dict",
                ["_load_from_state_dict(PyObject* state_dict, PyObject* prefix, PyObject* \
                  local_metadata, PyObject* strict, PyObject* missing_keys, PyObject* unexpected_keys, \
                  PyObject* error_msgs)"],
                $load
            ));
            methods.push(binding!(
                Class, c"reset_running_stats", ["reset_running_stats()"], $reset,
                "Forgets the running statistics."
            ));
            methods
        }};
    }
    let methods = methods!(
        batch_norm_signature,
        nn::BatchNorm1d,
        init_batch_norm1d,
        load_batch_norm1d,
        reset_stats1d
    );
    let doc = "Normalizes each channel over the batch, for inputs of the shape `(N, C)` or `(N, C, \
               L)`.\n\nDuring training it uses the statistics of the batch and notes a running mean of them, \
               which it uses in evaluation mode.\n";
    file.add("BatchNorm1d", &base, doc, methods)?;
    let methods = methods!(
        batch_norm_signature,
        nn::BatchNorm2d,
        init_batch_norm2d,
        load_batch_norm2d,
        reset_stats2d
    );
    let doc = "Normalizes each channel over the batch, for images of the shape `(N, C, H, W)`.\n\nDuring \
               training it uses the statistics of the batch and notes a running mean of them, which it uses \
               in evaluation mode. With `momentum=None`, that is the mean of all batches.\n";
    file.add("BatchNorm2d", &base, doc, methods)?;
    let methods = methods!(
        batch_norm_signature,
        nn::BatchNorm3d,
        init_batch_norm3d,
        load_batch_norm3d,
        reset_stats3d
    );
    file.add("BatchNorm3d", &base, "Normalizes channels over a batch of volumes.\n", methods)?;
    let methods = methods!(
        instance_norm_signature,
        nn::InstanceNorm1d,
        init_instance_norm1d,
        load_instance_norm1d,
        reset_instance_stats1d
    );
    instance.add(
        "InstanceNorm1d",
        &instance_base,
        "Normalizes each channel of each sample.\n",
        methods,
    )?;
    let methods = methods!(
        instance_norm_signature,
        nn::InstanceNorm2d,
        init_instance_norm2d,
        load_instance_norm2d,
        reset_instance_stats2d
    );
    instance.add(
        "InstanceNorm2d",
        &instance_base,
        "Normalizes each channel of each sample.\n",
        methods,
    )?;
    let methods = methods!(
        instance_norm_signature,
        nn::InstanceNorm3d,
        init_instance_norm3d,
        load_instance_norm3d,
        reset_instance_stats3d
    );
    instance.add(
        "InstanceNorm3d",
        &instance_base,
        "Normalizes each channel of each sample.\n",
        methods,
    )?;
    Ok(())
}

fn activations(file: &File<'_, '_>, module: &Bound<'_, PyType>) -> PyResult<()> {
    activation::register(file, module)?;
    let mut methods = layer!(nn::ReLU);
    methods.push(init!("", nn::ReLUOpts, init_relu));
    file.add("ReLU", module, "`max(0, x)`\n", methods)?;
    let mut methods = layer!(nn::SiLU);
    methods.push(init!("", nn::SiLUOpts, init_silu));
    file.add("SiLU", module, "`x * sigmoid(x)`\n", methods)?;
    let mut methods = layer!(nn::GELU);
    methods.push(binding!(Class, c"__init__", gelu_signature, init_gelu, ""));
    let doc = "`x * P(X <= x)` for a normal distribution. `approximate='tanh'` is faster and a little \
               different.\n";
    file.add("GELU", module, doc, methods)?;
    let mut methods = layer!(nn::LeakyReLU);
    methods.push(init!("", nn::LeakyReLUOpts, init_leaky_relu));
    file.add(
        "LeakyReLU",
        module,
        "`x` where it is positive, and `negative_slope * x` elsewhere.\n",
        methods,
    )?;
    let mut methods = layer!(nn::RReLU);
    methods.push(init!("", nn::RReLUOpts, init_rrelu));
    file.add("RReLU", module, "Randomized leaky ReLU.\n", methods)?;
    let methods =
        vec![binding!(Class, c"forward", ["forward(Tensor input)"], forward::<nn::Sigmoid>)];
    file.add("Sigmoid", module, "`1 / (1 + exp(-x))`\n", methods)?;
    let methods = vec![binding!(Class, c"forward", ["forward(Tensor input)"], forward::<nn::Tanh>)];
    file.add("Tanh", module, "The hyperbolic tangent.\n", methods)?;
    let mut methods = layer!(nn::Softmax, forward::<nn::Softmax>);
    methods.push(binding!(Class, c"__init__", ["__init__(PyObject* dim=None)"], init_softmax));
    file.add("Softmax", module, "`exp(x) / sum(exp(x))` along the dimension `dim`.\n", methods)?;
    let mut methods = layer!(nn::LogSoftmax, forward::<nn::LogSoftmax>);
    methods.push(binding!(Class, c"__init__", ["__init__(PyObject* dim=None)"], init_log_softmax));
    file.add("LogSoftmax", module, "The logarithm of `Softmax`.\n", methods)?;
    let methods = vec![
        init!("int64_t embed_dim, int64_t num_heads", nn::MultiheadAttentionOpts, init_attention),
        binding!(Class, c"forward", attention_signature, forward_attention, ""),
        binding!(
            Class,
            c"merge_masks",
            ["merge_masks(Tensor? attn_mask, Tensor? key_padding_mask, Tensor query)"],
            merge_masks
        ),
        binding!(
            Class,
            c"_reset_parameters",
            ["_reset_parameters()"],
            reset_parameters::<nn::MultiheadAttention>
        ),
    ];
    let doc = "Attention with several heads (Vaswani et al., 2017).\n\n`forward(query, key, value)` returns \
               the output and the weights, which are `None` with `need_weights=False`. That is also faster. \
               The inputs have the shape `(places, batch, embed_dim)`, or `(batch, places, embed_dim)` with \
               `batch_first=True`. A mask of the type `bool` is true at the places to leave out.\n";
    file.add("MultiheadAttention", module, doc, methods)?;
    Ok(())
}

fn losses(file: &File<'_, '_>, module: &Bound<'_, PyType>) -> PyResult<()> {
    let base = file.add("_Loss", module, "What all losses are.\n", Vec::new())?;
    let weighted = file.add("_WeightedLoss", &base, "Losses with weights.\n", Vec::new())?;
    loss::register(file, &base, &weighted)?;
    let methods = loss!(
        binding!(Class, c"__init__", simple_loss_signature, init_l1_loss, ""),
        forward_loss::<nn::L1Loss>
    );
    let doc = "The mean of `abs(input - target)`. `reduction` is `'mean'`, `'sum'` or `'none'`.\n";
    file.add("L1Loss", &base, doc, methods)?;
    let methods = loss!(
        binding!(Class, c"__init__", simple_loss_signature, init_mse_loss, ""),
        forward_loss::<nn::MSELoss>
    );
    let doc =
        "The mean of `(input - target) ** 2`. `reduction` is `'mean'`, `'sum'` or `'none'`.\n";
    file.add("MSELoss", &base, doc, methods)?;
    let methods = loss!(
        binding!(Class, c"__init__", nll_loss_signature, init_nll_loss, ""),
        forward_loss::<nn::NLLLoss>
    );
    let doc = "The negative logarithm of the probability of the right class. The input has the logarithms of \
               the probabilities, such as `LogSoftmax` computes them.\n";
    let nll = file.add("NLLLoss", &weighted, doc, methods)?;
    let methods = vec![binding!(Class, c"__init__", nll_loss_signature, loss::init_nll2d, "")];
    file.add("NLLLoss2d", &nll, doc, methods)?;
    let methods = loss!(
        binding!(Class, c"__init__", cross_entropy_signature, init_cross_entropy, ""),
        forward_loss::<nn::CrossEntropyLoss>
    );
    let doc = "The cross entropy between the classes that the input predicts and the target.\n\nThe input has \
               a score for each class, without `Softmax`. The target has the numbers of the right classes, or \
               a probability for each class. `weight` says how much each class counts, and targets with the \
               number `ignore_index` do not count.\n";
    file.add("CrossEntropyLoss", &weighted, doc, methods)?;
    let methods = loss!(
        binding!(Class, c"__init__", bce_signature, init_bce, ""),
        forward_loss::<nn::BCEWithLogitsLoss>
    );
    let doc = "The cross entropy of a decision between two classes. The sigmoid of the input is the \
               probability of the first one, and the target the probability that is right.\n";
    file.add("BCEWithLogitsLoss", &base, doc, methods)?;
    Ok(())
}
