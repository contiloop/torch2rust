// SPDX-License-Identifier: BSD-3-Clause

//! # Layers
//!
//! Each function makes a module of torch.nn, which t2r_module_free() frees. Settings that Python can leave
//! out are arguments, or, where there are many, in a structure. NULL for it means the defaults of PyTorch,
//! and the function whose name ends with `_init` writes them into one. Always begin with it, because a
//! structure without values has pointers to anywhere. Then change what you need:
//!
//! ```c
//! t2r_conv2d_options options;
//! t2r_conv2d_options_init(&options);
//! options.same_padding = 1;
//! t2r_conv2d_new(3, 16, (int64_t[]){3, 3}, &options, &layer);
//! ```
//!
//! The first weights are random, and with the same seed those of PyTorch. NULL for `device` is the CPU, and
//! for `dtype` it is T2R_FLOAT32.

use crate::error::{returning, t2r_status};
use crate::get;
use crate::module::t2r_module;
use crate::tensor::t2r_tensor;
use crate::types::{t2r_bool, t2r_device, t2r_dtype};
use std::ffi::{CStr, c_char};
use std::ptr::null;
use std::sync::{Arc, LazyLock};
use torch2rust::nn::{
    AdaptiveAvgPool2d, AvgPool2d, AvgPool2dOpts, BatchNorm1d, BatchNorm2d, BatchNormOpts, Conv1d,
    Conv1dOpts, Conv2d, Conv2dOpts, Dropout, DropoutOpts, Embedding, EmbeddingOpts, Flatten,
    FlattenOpts, GELU, GELUOpts, GroupNorm, GroupNormOpts, Identity, Layer, LayerNorm,
    LayerNormOpts, LeakyReLU, LeakyReLUOpts, Linear, LinearOpts, LogSoftmax, MaxPool2d,
    MaxPool2dOpts, Module, ModuleDict, ModuleList, MultiheadAttention,
    MultiheadAttentionForwardOpts, MultiheadAttentionOpts, OutputSize, Padding, PaddingMode, ReLU,
    ReLUOpts, Sequential, SiLU, SiLUOpts, Sigmoid, Size, Softmax, Tanh, TransformerActivation,
    TransformerEncoder, TransformerEncoderForwardOpts, TransformerEncoderLayer,
    TransformerEncoderLayerForwardOpts, TransformerEncoderLayerOpts, TransformerEncoderOpts,
};
use torch2rust::{Result, Tensor};
use torch2rust_c10::{torch_check_value, torch_error};

/// The pointer for a setting whose default is `None`.
fn none<T, U>(value: Option<T>) -> *const U {
    assert!(value.is_none(), "the default is a value, for which a pointer needs a place");
    null()
}

/// Modules that run one after the other. Their names are their positions, such as "0", or those in `names`,
/// which has a name for each unless it is NULL. The names become parts of those of the parameters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_sequential_new(
    names: *const *const c_char,
    modules: *const *mut t2r_module,
    len: usize,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let mut layers = Vec::new();
            for (name, module) in named_modules(names, modules, len)?.into_iter().enumerate() {
                let (given, module) = module;
                layers
                    .push((given.unwrap_or_else(|| name.to_string()), module.as_layer()?.clone()));
            }
            Ok(t2r_module::layer(Sequential::try_new(layers)?))
        })
    }
}

/// A list of modules that computes nothing. Their names are their positions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_list_new(
    modules: *const *mut t2r_module,
    len: usize,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let modules = named_modules(null(), modules, len)?;
            let list: ModuleList<Arc<dyn Module>> =
                modules.into_iter().map(|(_, module)| module.as_arc().clone()).collect();
            Ok(t2r_module::container(list))
        })
    }
}

/// Modules with names that compute nothing together. It makes one module of the parts of a model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_dict_new(
    names: *const *const c_char,
    modules: *const *mut t2r_module,
    len: usize,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            get::list(names, len, "names")?;
            let modules = named_modules(names, modules, len)?;
            let modules = modules
                .into_iter()
                .map(|(name, module)| (name.unwrap_or_default(), module.as_arc().clone()));
            Ok(t2r_module::container(ModuleDict::try_new(modules)?))
        })
    }
}

/// The modules of a list with their names, which can be missing.
///
/// # Safety
///
/// As in [`crate::get`].
unsafe fn named_modules<'a>(
    names: *const *const c_char,
    modules: *const *mut t2r_module,
    len: usize,
) -> Result<Vec<(Option<String>, &'a t2r_module)>> {
    // SAFETY: the promise is the same.
    let (names, modules) = unsafe {
        let names = if names.is_null() { None } else { Some(get::texts(names, len, "names")?) };
        (names, get::list(modules, len, "modules")?)
    };
    let mut result: Vec<(Option<String>, &t2r_module)> = Vec::new();
    for (i, module) in modules.iter().enumerate() {
        let name = names.as_ref().map(|names| names[i].to_owned());
        torch_check_value!(
            name.is_none() || result.iter().all(|(other, _)| *other != name),
            "the name \"{}\" comes twice",
            name.unwrap_or_default()
        );
        // SAFETY: as above.
        result.push((name, unsafe { get::required(*module, &format!("modules[{i}]")) }?));
    }
    Ok(result)
}

/// Returns its input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_identity_new(result: *mut *mut t2r_module) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(t2r_module::layer(Identity::new()))) }
}

/// Joins the dimensions from `start_dim` to `end_dim` into one. Python has 1 and -1, which are all dimensions
/// but that of the batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_flatten_new(
    start_dim: i64,
    end_dim: i64,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            Ok(t2r_module::layer(Flatten::new_opts(FlattenOpts { start_dim, end_dim })))
        })
    }
}

/// y = x * weight^T + bias, for inputs of the shape (*, in_features).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_linear_new(
    in_features: i64,
    out_features: i64,
    bias: t2r_bool,
    device: *const t2r_device,
    dtype: *const t2r_dtype,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = LinearOpts {
                bias: bias != 0,
                device: get::optional_device(device, "device")?,
                dtype: get::optional_dtype(dtype, "dtype")?,
            };
            Linear::try_new_opts(in_features, out_features, opts).map(t2r_module::layer)
        })
    }
}

/// What a convolution adds around its input.
pub type t2r_padding_mode = i32;
pub const T2R_PADDING_ZEROS: i32 = 0;
/// the elements next to the border, mirrored at it
pub const T2R_PADDING_REFLECT: i32 = 1;
/// the element at the border again and again
pub const T2R_PADDING_REPLICATE: i32 = 2;
/// the elements from the other end
pub const T2R_PADDING_CIRCULAR: i32 = 3;

fn padding_mode(number: t2r_padding_mode) -> Result<PaddingMode> {
    Ok(match number {
        T2R_PADDING_ZEROS => PaddingMode::Zeros,
        T2R_PADDING_REFLECT => PaddingMode::Reflect,
        T2R_PADDING_REPLICATE => PaddingMode::Replicate,
        T2R_PADDING_CIRCULAR => PaddingMode::Circular,
        _ => return Err(torch_error!(Value, "`padding_mode` is {number}, which does not exist")),
    })
}

fn padding_mode_number(mode: PaddingMode) -> t2r_padding_mode {
    match mode {
        PaddingMode::Zeros => T2R_PADDING_ZEROS,
        PaddingMode::Reflect => T2R_PADDING_REFLECT,
        PaddingMode::Replicate => T2R_PADDING_REPLICATE,
        PaddingMode::Circular => T2R_PADDING_CIRCULAR,
    }
}

fn padding<const N: usize>(padding: [i64; N], same: t2r_bool) -> Result<Padding<N>> {
    if same == 0 {
        return Ok(Padding::Each(padding));
    }
    torch_check_value!(padding == [0; N], "`padding` must be 0 if `same_padding` is set");
    Ok(Padding::Same)
}

fn padding_numbers<const N: usize>(padding: Padding<N>) -> ([i64; N], t2r_bool) {
    match padding {
        Padding::Each(padding) => (padding, 0),
        Padding::Same => ([0; N], 1),
        Padding::Valid => ([0; N], 0),
    }
}

/// Settings of t2r_conv1d_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_conv1d_options {
    /// How far the kernel moves for the next element of the output.
    pub stride: i64,
    /// How many elements are added on both sides.
    pub padding: i64,
    /// Adds as many that the output has the length of the input, for a stride of 1 (padding='same').
    pub same_padding: t2r_bool,
    /// What is added.
    pub padding_mode: t2r_padding_mode,
    /// The distance between the elements of the input under neighbours in the kernel.
    pub dilation: i64,
    /// Into how many parts the channels are divided.
    pub groups: i64,
    /// Whether there is a bias.
    pub bias: t2r_bool,
    pub device: *const t2r_device,
    pub dtype: *const t2r_dtype,
}

impl t2r_conv1d_options {
    unsafe fn get(&self) -> Result<Conv1dOpts> {
        // SAFETY: the promise of the caller is that of `get`.
        let (device, dtype) = unsafe { device_and_dtype(self.device, self.dtype) }?;
        Ok(Conv1dOpts {
            stride: Size::Each([self.stride]),
            padding: padding([self.padding], self.same_padding)?,
            dilation: Size::Each([self.dilation]),
            groups: self.groups,
            bias: self.bias != 0,
            padding_mode: padding_mode(self.padding_mode)?,
            device,
            dtype,
        })
    }
}

/// # Safety
///
/// As in [`crate::get`].
unsafe fn device_and_dtype(
    device: *const t2r_device,
    dtype: *const t2r_dtype,
) -> Result<(Option<torch2rust::Device>, Option<torch2rust::ScalarType>)> {
    // SAFETY: the promise is the same.
    unsafe { Ok((get::optional_device(device, "device")?, get::optional_dtype(dtype, "dtype")?)) }
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_conv1d_options_init(options: *mut t2r_conv1d_options) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = Conv1dOpts::default();
            let ([padding], same_padding) = padding_numbers(opts.padding);
            t2r_conv1d_options {
                stride: opts.stride.each()[0],
                padding,
                same_padding,
                padding_mode: padding_mode_number(opts.padding_mode),
                dilation: opts.dilation.each()[0],
                groups: opts.groups,
                bias: opts.bias.into(),
                device: none(opts.device),
                dtype: none(opts.dtype),
            }
        })
    }
}

/// Writes a structure with options.
///
/// # Safety
///
/// As in [`crate::error::returning`].
pub unsafe fn initialize<T>(options: *mut T, new: impl FnOnce() -> T) -> t2r_status {
    // SAFETY: a pointer that is not NULL is one to a place for the structure.
    unsafe {
        returning((), || {
            // The place has no value yet, so there must be no reference to one.
            get::required(options.cast::<std::mem::MaybeUninit<T>>(), "options")?;
            options.write(new());
            Ok(())
        })
    }
}

/// Computes each element of the output from a window of a signal of the shape (N, in_channels, L) or
/// (in_channels, L).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_conv1d_new(
    in_channels: i64,
    out_channels: i64,
    kernel_size: i64,
    options: *const t2r_conv1d_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = options.as_ref().map(|options| options.get()).transpose()?;
            let opts = opts.unwrap_or_default();
            Conv1d::try_new_opts(in_channels, out_channels, kernel_size, opts)
                .map(t2r_module::layer)
        })
    }
}

/// Settings of t2r_conv2d_new(). The first number of a pair is for the height and the second for the width.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_conv2d_options {
    /// How far the kernel moves for the next element of the output.
    pub stride: [i64; 2],
    /// How many elements are added on both sides of each dimension.
    pub padding: [i64; 2],
    /// Adds as many that the output has the size of the input, for a stride of 1 (padding='same').
    pub same_padding: t2r_bool,
    /// What is added.
    pub padding_mode: t2r_padding_mode,
    /// The distance between the elements of the input under neighbours in the kernel.
    pub dilation: [i64; 2],
    /// Into how many parts the channels are divided.
    pub groups: i64,
    /// Whether there is a bias.
    pub bias: t2r_bool,
    pub device: *const t2r_device,
    pub dtype: *const t2r_dtype,
}

impl t2r_conv2d_options {
    unsafe fn get(&self) -> Result<Conv2dOpts> {
        // SAFETY: the promise of the caller is that of `get`.
        let (device, dtype) = unsafe { device_and_dtype(self.device, self.dtype) }?;
        Ok(Conv2dOpts {
            stride: Size::Each(self.stride),
            padding: padding(self.padding, self.same_padding)?,
            dilation: Size::Each(self.dilation),
            groups: self.groups,
            bias: self.bias != 0,
            padding_mode: padding_mode(self.padding_mode)?,
            device,
            dtype,
        })
    }
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_conv2d_options_init(options: *mut t2r_conv2d_options) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = Conv2dOpts::default();
            let (padding, same_padding) = padding_numbers(opts.padding);
            t2r_conv2d_options {
                stride: opts.stride.each(),
                padding,
                same_padding,
                padding_mode: padding_mode_number(opts.padding_mode),
                dilation: opts.dilation.each(),
                groups: opts.groups,
                bias: opts.bias.into(),
                device: none(opts.device),
                dtype: none(opts.dtype),
            }
        })
    }
}

/// Computes each element of the output from a window of an image of the shape (N, in_channels, H, W) or
/// (in_channels, H, W).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_conv2d_new(
    in_channels: i64,
    out_channels: i64,
    kernel_size: *const [i64; 2],
    options: *const t2r_conv2d_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = options.as_ref().map(|options| options.get()).transpose()?;
            let kernel_size = *get::required(kernel_size, "kernel_size")?;
            let opts = opts.unwrap_or_default();
            Conv2d::try_new_opts(in_channels, out_channels, kernel_size, opts)
                .map(t2r_module::layer)
        })
    }
}

/// Settings of t2r_max_pool2d_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_max_pool2d_options {
    /// How far the window moves for the next element of the output, as two numbers. NULL is the size of the
    /// window.
    pub stride: *const i64,
    /// How far the first window begins before the image.
    pub padding: [i64; 2],
    /// The distance between neighbours in the window.
    pub dilation: [i64; 2],
    /// Whether windows may end behind the image.
    pub ceil_mode: t2r_bool,
}

/// The two numbers of a setting that can be missing.
///
/// # Safety
///
/// As in [`crate::get`].
unsafe fn optional_pair(numbers: *const i64) -> Option<Size<2>> {
    // SAFETY: the header asks for two numbers.
    unsafe { numbers.cast::<[i64; 2]>().as_ref() }.copied().map(Size::Each)
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_max_pool2d_options_init(
    options: *mut t2r_max_pool2d_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = MaxPool2dOpts::default();
            t2r_max_pool2d_options {
                stride: none(opts.stride),
                padding: opts.padding.each(),
                dilation: opts.dilation.each(),
                ceil_mode: opts.ceil_mode.into(),
            }
        })
    }
}

/// The largest element in each window of an image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_max_pool2d_new(
    kernel_size: *const [i64; 2],
    options: *const t2r_max_pool2d_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = options.as_ref().map_or(MaxPool2dOpts::default(), |options| MaxPool2dOpts {
                stride: optional_pair(options.stride),
                padding: Size::Each(options.padding),
                dilation: Size::Each(options.dilation),
                ceil_mode: options.ceil_mode != 0,
            });
            let kernel_size = *get::required(kernel_size, "kernel_size")?;
            Ok(t2r_module::layer(MaxPool2d::new_opts(kernel_size, opts)))
        })
    }
}

/// Settings of t2r_avg_pool2d_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_avg_pool2d_options {
    /// How far the window moves for the next element of the output, as two numbers. NULL is the size of the
    /// window.
    pub stride: *const i64,
    /// How far the first window begins before the image.
    pub padding: [i64; 2],
    /// Whether windows may end behind the image.
    pub ceil_mode: t2r_bool,
    /// Whether the zeros of the padding count as elements.
    pub count_include_pad: t2r_bool,
    /// Takes the place of the number of elements by which the sum is divided, unless it is NULL.
    pub divisor_override: *const i64,
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_avg_pool2d_options_init(
    options: *mut t2r_avg_pool2d_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = AvgPool2dOpts::default();
            t2r_avg_pool2d_options {
                stride: none(opts.stride),
                padding: opts.padding.each(),
                ceil_mode: opts.ceil_mode.into(),
                count_include_pad: opts.count_include_pad.into(),
                divisor_override: none(opts.divisor_override),
            }
        })
    }
}

/// The mean of each window of an image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_avg_pool2d_new(
    kernel_size: *const [i64; 2],
    options: *const t2r_avg_pool2d_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = options.as_ref().map_or(AvgPool2dOpts::default(), |options| AvgPool2dOpts {
                stride: optional_pair(options.stride),
                padding: Size::Each(options.padding),
                ceil_mode: options.ceil_mode != 0,
                count_include_pad: options.count_include_pad != 0,
                divisor_override: options.divisor_override.as_ref().copied(),
            });
            let kernel_size = *get::required(kernel_size, "kernel_size")?;
            Ok(t2r_module::layer(AvgPool2d::new_opts(kernel_size, opts)))
        })
    }
}

/// The means of as many windows as the output shall have elements. -1 is None: the size of the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_adaptive_avg_pool2d_new(
    output_size: *const [i64; 2],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let output_size = *get::required(output_size, "output_size")?;
            // As in Python, one number for both also allows an input without channels.
            let output_size: OutputSize = match output_size {
                [height, width] if height == width && height != -1 => height.into(),
                sizes => sizes.map(|size| (size != -1).then_some(size)).into(),
            };
            Ok(t2r_module::layer(AdaptiveAvgPool2d::new(output_size)))
        })
    }
}

/// Settings of t2r_batch_norm1d_new() and t2r_batch_norm2d_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_batch_norm_options {
    /// Is added to the variance, so that nothing is divided by zero.
    pub eps: f64,
    /// How much a new batch counts for the running statistics. NULL gives every batch the same weight.
    pub momentum: *const f64,
    /// Whether there are a weight and a bias, which are learned.
    pub affine: t2r_bool,
    /// Whether there are running statistics, which take the place of those of the batch in evaluation.
    pub track_running_stats: t2r_bool,
    /// Whether there is a bias next to the weight.
    pub bias: t2r_bool,
    pub device: *const t2r_device,
    pub dtype: *const t2r_dtype,
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_batch_norm_options_init(
    options: *mut t2r_batch_norm_options,
) -> t2r_status {
    /// The default momentum needs a place to which the structure can point.
    static DEFAULT: LazyLock<BatchNormOpts> = LazyLock::new(BatchNormOpts::default);
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || t2r_batch_norm_options {
            eps: DEFAULT.eps,
            momentum: DEFAULT.momentum.as_ref().map_or(null(), std::ptr::from_ref),
            affine: DEFAULT.affine.into(),
            track_running_stats: DEFAULT.track_running_stats.into(),
            bias: DEFAULT.bias.into(),
            device: none(DEFAULT.device),
            dtype: none(DEFAULT.dtype),
        })
    }
}

/// # Safety
///
/// As in [`crate::get`].
unsafe fn batch_norm(options: *const t2r_batch_norm_options) -> Result<BatchNormOpts> {
    // SAFETY: the promise is the same.
    unsafe {
        let Some(options) = options.as_ref() else { return Ok(BatchNormOpts::default()) };
        let (device, dtype) = device_and_dtype(options.device, options.dtype)?;
        Ok(BatchNormOpts {
            eps: options.eps,
            momentum: options.momentum.as_ref().copied(),
            affine: options.affine != 0,
            track_running_stats: options.track_running_stats != 0,
            bias: options.bias != 0,
            device,
            dtype,
        })
    }
}

/// Gives each channel of an input of the shape (N, num_features) or (N, num_features, L) the mean 0 and the
/// variance 1 over the batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_batch_norm1d_new(
    num_features: i64,
    options: *const t2r_batch_norm_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            BatchNorm1d::try_new_opts(num_features, batch_norm(options)?).map(t2r_module::layer)
        })
    }
}

/// Like t2r_batch_norm1d_new(), for images of the shape (N, num_features, H, W).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_batch_norm2d_new(
    num_features: i64,
    options: *const t2r_batch_norm_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            BatchNorm2d::try_new_opts(num_features, batch_norm(options)?).map(t2r_module::layer)
        })
    }
}

/// Settings of t2r_layer_norm_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_layer_norm_options {
    /// Is added to the variance, so that nothing is divided by zero.
    pub eps: f64,
    /// Whether there are a weight and a bias, which are learned.
    pub elementwise_affine: t2r_bool,
    /// Whether there is a bias next to the weight.
    pub bias: t2r_bool,
    pub device: *const t2r_device,
    pub dtype: *const t2r_dtype,
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_layer_norm_options_init(
    options: *mut t2r_layer_norm_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = LayerNormOpts::default();
            t2r_layer_norm_options {
                eps: opts.eps,
                elementwise_affine: opts.elementwise_affine.into(),
                bias: opts.bias.into(),
                device: none(opts.device),
                dtype: none(opts.dtype),
            }
        })
    }
}

/// Gives the elements of the last dimensions, whose lengths are `normalized_shape`, the mean 0 and the
/// variance 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_layer_norm_new(
    normalized_shape: *const i64,
    normalized_shape_len: usize,
    options: *const t2r_layer_norm_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let shape = get::list(normalized_shape, normalized_shape_len, "normalized_shape")?;
            let mut opts = LayerNormOpts::default();
            if let Some(options) = options.as_ref() {
                let (device, dtype) = device_and_dtype(options.device, options.dtype)?;
                opts = LayerNormOpts {
                    eps: options.eps,
                    elementwise_affine: options.elementwise_affine != 0,
                    bias: options.bias != 0,
                    device,
                    dtype,
                };
            }
            LayerNorm::try_new_opts(shape, opts).map(t2r_module::layer)
        })
    }
}

/// Settings of t2r_group_norm_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_group_norm_options {
    /// Is added to the variance, so that nothing is divided by zero.
    pub eps: f64,
    /// Whether there are a weight and a bias, which are learned.
    pub affine: t2r_bool,
    /// Whether there is a bias next to the weight.
    pub bias: t2r_bool,
    pub device: *const t2r_device,
    pub dtype: *const t2r_dtype,
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_group_norm_options_init(
    options: *mut t2r_group_norm_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = GroupNormOpts::default();
            t2r_group_norm_options {
                eps: opts.eps,
                affine: opts.affine.into(),
                bias: opts.bias.into(),
                device: none(opts.device),
                dtype: none(opts.dtype),
            }
        })
    }
}

/// Gives each group of channels the mean 0 and the variance 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_group_norm_new(
    num_groups: i64,
    num_channels: i64,
    options: *const t2r_group_norm_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let mut opts = GroupNormOpts::default();
            if let Some(options) = options.as_ref() {
                let (device, dtype) = device_and_dtype(options.device, options.dtype)?;
                opts = GroupNormOpts {
                    eps: options.eps,
                    affine: options.affine != 0,
                    bias: options.bias != 0,
                    device,
                    dtype,
                };
            }
            GroupNorm::try_new_opts(num_groups, num_channels, opts).map(t2r_module::layer)
        })
    }
}

/// Settings of t2r_embedding_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_embedding_options {
    /// The place of a vector that stays as it is and begins with zeros. NULL is none.
    pub padding_idx: *const i64,
    /// Vectors that are longer than this are made shorter when they are used. NULL is no limit.
    pub max_norm: *const f64,
    /// Which norm `max_norm` is about.
    pub norm_type: f64,
    /// Divides the gradients by the number of uses in the batch.
    pub scale_grad_by_freq: t2r_bool,
    /// Not supported.
    pub sparse: t2r_bool,
    pub device: *const t2r_device,
    pub dtype: *const t2r_dtype,
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_embedding_options_init(
    options: *mut t2r_embedding_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = EmbeddingOpts::default();
            t2r_embedding_options {
                padding_idx: none(opts.padding_idx),
                max_norm: none(opts.max_norm),
                norm_type: opts.norm_type,
                scale_grad_by_freq: opts.scale_grad_by_freq.into(),
                sparse: opts.sparse.into(),
                device: none(opts.device),
                dtype: none(opts.dtype),
            }
        })
    }
}

/// A table of `num_embeddings` vectors with `embedding_dim` numbers. The input has their places.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_embedding_new(
    num_embeddings: i64,
    embedding_dim: i64,
    options: *const t2r_embedding_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let mut opts = EmbeddingOpts::default();
            if let Some(options) = options.as_ref() {
                let (device, dtype) = device_and_dtype(options.device, options.dtype)?;
                opts = EmbeddingOpts {
                    padding_idx: options.padding_idx.as_ref().copied(),
                    max_norm: options.max_norm.as_ref().copied(),
                    norm_type: options.norm_type,
                    scale_grad_by_freq: options.scale_grad_by_freq != 0,
                    sparse: options.sparse != 0,
                    device,
                    dtype,
                };
            }
            Embedding::try_new_opts(num_embeddings, embedding_dim, opts).map(t2r_module::layer)
        })
    }
}

/// Sets elements to zero with the probability `p` during training, and divides the others by 1 - p. With
/// `inplace` it changes its input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_dropout_new(
    p: f64,
    inplace: t2r_bool,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            Dropout::try_new_opts(DropoutOpts { p, inplace: inplace != 0 }).map(t2r_module::layer)
        })
    }
}

/// max(0, x). With `inplace` it changes its input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_relu_new(
    inplace: t2r_bool,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            Ok(t2r_module::layer(ReLU::new_opts(ReLUOpts { inplace: inplace != 0 })))
        })
    }
}

/// x * sigmoid(x). With `inplace` it changes its input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_silu_new(
    inplace: t2r_bool,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            Ok(t2r_module::layer(SiLU::new_opts(SiLUOpts { inplace: inplace != 0 })))
        })
    }
}

/// x times the probability that a normally distributed number is less than x. `approximate` is "none", or
/// "tanh" for an approximation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_gelu_new(
    approximate: *const c_char,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let approximate = get::text(approximate, "approximate")?;
            Ok(t2r_module::layer(GELU::new_opts(GELUOpts { approximate })))
        })
    }
}

/// x where it is positive, and negative_slope * x elsewhere. Python has 0.01. With `inplace` it changes its
/// input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_leaky_relu_new(
    negative_slope: f64,
    inplace: t2r_bool,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = LeakyReLUOpts { negative_slope, inplace: inplace != 0 };
            Ok(t2r_module::layer(LeakyReLU::new_opts(opts)))
        })
    }
}

/// 1 / (1 + exp(-x))
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_sigmoid_new(result: *mut *mut t2r_module) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(t2r_module::layer(Sigmoid::new()))) }
}

/// The hyperbolic tangent.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tanh_new(result: *mut *mut t2r_module) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(t2r_module::layer(Tanh::new()))) }
}

/// exp(x) / sum(exp(x)) along a dimension. NULL leaves the choice to an old rule of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_softmax_new(
    dim: *const i64,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(t2r_module::layer(Softmax::new(get::optional(dim, "dim")?)))) }
}

/// The logarithm of t2r_softmax_new().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_log_softmax_new(
    dim: *const i64,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || Ok(t2r_module::layer(LogSoftmax::new(get::optional(dim, "dim")?))))
    }
}

/// Settings of t2r_multihead_attention_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_multihead_attention_options {
    /// The probability with which a weight becomes zero during training.
    pub dropout: f64,
    /// Whether the projections have a bias.
    pub bias: t2r_bool,
    /// Adds a learned place to the key and the value.
    pub add_bias_kv: t2r_bool,
    /// Adds a place of zeros to the key and the value.
    pub add_zero_attn: t2r_bool,
    /// Whether the batch is the first dimension and not the second.
    pub batch_first: t2r_bool,
    /// The elements of the key. NULL is `embed_dim`.
    pub kdim: *const i64,
    /// The elements of the value. NULL is `embed_dim`.
    pub vdim: *const i64,
    pub device: *const t2r_device,
    pub dtype: *const t2r_dtype,
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_multihead_attention_options_init(
    options: *mut t2r_multihead_attention_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = MultiheadAttentionOpts::default();
            t2r_multihead_attention_options {
                dropout: opts.dropout,
                bias: opts.bias.into(),
                add_bias_kv: opts.add_bias_kv.into(),
                add_zero_attn: opts.add_zero_attn.into(),
                batch_first: opts.batch_first.into(),
                kdim: none(opts.kdim),
                vdim: none(opts.vdim),
                device: none(opts.device),
                dtype: none(opts.dtype),
            }
        })
    }
}

/// Attention with several heads. Each place of the query gets a mean of the values, in which a value counts
/// more the better its key fits the query. t2r_multihead_attention_forward() computes it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_multihead_attention_new(
    embed_dim: i64,
    num_heads: i64,
    options: *const t2r_multihead_attention_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let mut opts = MultiheadAttentionOpts::default();
            if let Some(options) = options.as_ref() {
                let (device, dtype) = device_and_dtype(options.device, options.dtype)?;
                opts = MultiheadAttentionOpts {
                    dropout: options.dropout,
                    bias: options.bias != 0,
                    add_bias_kv: options.add_bias_kv != 0,
                    add_zero_attn: options.add_zero_attn != 0,
                    kdim: options.kdim.as_ref().copied(),
                    vdim: options.vdim.as_ref().copied(),
                    batch_first: options.batch_first != 0,
                    device,
                    dtype,
                };
            }
            MultiheadAttention::try_new_opts(embed_dim, num_heads, opts).map(t2r_module::attention)
        })
    }
}

/// The inputs have the shape (places, batch, elements), or (batch, places, elements) with `batch_first`, or
/// (places, elements).
///
/// `key_padding_mask` hides places of the key, and `attn_mask` hides them from places of the query. Both can
/// be NULL. A mask of T2R_BOOL is true at what is hidden, and other masks are added to the scores.
/// `is_causal` says that `attn_mask` hides exactly the later places. With `need_weights`, `weights` gets how
/// much each value counted, as the mean over the heads if `average_attn_weights` is true, and NULL otherwise.
/// Without them it is much faster.
///
/// Free `result` and `weights` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_multihead_attention_forward(
    module: *mut t2r_module,
    query: *const t2r_tensor,
    key: *const t2r_tensor,
    value: *const t2r_tensor,
    key_padding_mask: *const t2r_tensor,
    need_weights: t2r_bool,
    attn_mask: *const t2r_tensor,
    average_attn_weights: t2r_bool,
    is_causal: t2r_bool,
    result: *mut *mut t2r_tensor,
    weights: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((result, weights), || -> Result<(Tensor, Option<Tensor>)> {
            let attention = get::required(module, "module")?.as_attention()?;
            let opts = MultiheadAttentionForwardOpts {
                key_padding_mask: get::optional_tensor(key_padding_mask, "key_padding_mask")?,
                need_weights: need_weights != 0,
                attn_mask: get::optional_tensor(attn_mask, "attn_mask")?,
                average_attn_weights: average_attn_weights != 0,
                is_causal: is_causal != 0,
            };
            let query = get::tensor(query, "query")?;
            let (key, value) = (get::tensor(key, "key")?, get::tensor(value, "value")?);
            attention.try_forward_opts(query, key, value, opts)
        })
    }
}

/// Settings of t2r_transformer_encoder_layer_new().
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct t2r_transformer_encoder_layer_options {
    /// The elements between the two linear layers.
    pub dim_feedforward: i64,
    /// The probability of all dropouts of the layer.
    pub dropout: f64,
    /// The function between the two linear layers: "relu" or "gelu".
    pub activation: *const c_char,
    /// Another module takes its place, unless this is NULL.
    pub activation_module: *const t2r_module,
    /// The `eps` of the normalizations.
    pub layer_norm_eps: f64,
    /// Whether the inputs are (batch, places, elements) and not (places, batch, elements).
    pub batch_first: t2r_bool,
    /// Normalizes the input of each part and not its sum.
    pub norm_first: t2r_bool,
    /// Whether the linear layers and the normalizations have a bias.
    pub bias: t2r_bool,
    pub device: *const t2r_device,
    pub dtype: *const t2r_dtype,
}

/// Writes the defaults of PyTorch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_transformer_encoder_layer_options_init(
    options: *mut t2r_transformer_encoder_layer_options,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        initialize(options, || {
            let opts = TransformerEncoderLayerOpts::default();
            let activation: &CStr = match opts.activation {
                TransformerActivation::ReLU => c"relu",
                TransformerActivation::GELU => c"gelu",
                _ => unreachable!("PyTorch has one of these names as the default"),
            };
            t2r_transformer_encoder_layer_options {
                dim_feedforward: opts.dim_feedforward,
                dropout: opts.dropout,
                activation: activation.as_ptr(),
                activation_module: null(),
                layer_norm_eps: opts.layer_norm_eps,
                batch_first: opts.batch_first.into(),
                norm_first: opts.norm_first.into(),
                bias: opts.bias.into(),
                device: none(opts.device),
                dtype: none(opts.dtype),
            }
        })
    }
}

/// Self-attention with `nhead` heads and then two linear layers for each place, which has `d_model` elements.
/// t2r_module_forward() computes it without masks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_transformer_encoder_layer_new(
    d_model: i64,
    nhead: i64,
    options: *const t2r_transformer_encoder_layer_options,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let mut opts = TransformerEncoderLayerOpts::default();
            if let Some(options) = options.as_ref() {
                let (device, dtype) = device_and_dtype(options.device, options.dtype)?;
                let activation = match options.activation_module.as_ref() {
                    Some(module) => TransformerActivation::Layer(module.as_layer()?.clone()),
                    None => get::text(options.activation, "activation")?.parse()?,
                };
                opts = TransformerEncoderLayerOpts {
                    dim_feedforward: options.dim_feedforward,
                    dropout: options.dropout,
                    activation,
                    layer_norm_eps: options.layer_norm_eps,
                    batch_first: options.batch_first != 0,
                    norm_first: options.norm_first != 0,
                    bias: options.bias != 0,
                    device,
                    dtype,
                };
            }
            TransformerEncoderLayer::try_new_opts(d_model, nhead, opts).map(t2r_module::layer)
        })
    }
}

/// Like t2r_module_forward(), with masks, which are those of t2r_multihead_attention_forward() and can be
/// NULL.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_transformer_encoder_layer_forward(
    module: *mut t2r_module,
    src: *const t2r_tensor,
    src_mask: *const t2r_tensor,
    src_key_padding_mask: *const t2r_tensor,
    is_causal: t2r_bool,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let layer = get::required(module, "module")?.as_encoder_layer()?;
            let padding = get::optional_tensor(src_key_padding_mask, "src_key_padding_mask")?;
            let opts = TransformerEncoderLayerForwardOpts {
                src_mask: get::optional_tensor(src_mask, "src_mask")?,
                src_key_padding_mask: padding,
                is_causal: is_causal != 0,
            };
            layer.try_forward_opts(get::tensor(src, "src")?, opts)
        })
    }
}

/// `num_layers` copies of a t2r_transformer_encoder_layer_new(), one after the other, and then `norm`, which
/// can be NULL. Python has true for `enable_nested_tensor`, which makes the output 0 at the places that a
/// padding mask hides in evaluation, and for `mask_check`, which looks whether these are at the end of each
/// row.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_transformer_encoder_new(
    encoder_layer: *const t2r_module,
    num_layers: i64,
    norm: *const t2r_module,
    enable_nested_tensor: t2r_bool,
    mask_check: t2r_bool,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let layer = get::required(encoder_layer, "encoder_layer")?.as_encoder_layer()?;
            let norm: Option<Arc<dyn Layer>> =
                norm.as_ref().map(|norm| norm.as_layer().cloned()).transpose()?;
            let opts = TransformerEncoderOpts {
                norm,
                enable_nested_tensor: enable_nested_tensor != 0,
                mask_check: mask_check != 0,
            };
            let num_layers = usize::try_from(num_layers)
                .map_err(|_| torch_error!(Value, "`num_layers` is {num_layers}"))?;
            TransformerEncoder::try_new_opts(layer, num_layers, opts).map(t2r_module::layer)
        })
    }
}

/// Like t2r_module_forward(), with masks, which are those of t2r_multihead_attention_forward() and can be
/// NULL. NULL for `is_causal` looks whether `mask` hides exactly the later places.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_transformer_encoder_forward(
    module: *mut t2r_module,
    src: *const t2r_tensor,
    mask: *const t2r_tensor,
    src_key_padding_mask: *const t2r_tensor,
    is_causal: *const t2r_bool,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let encoder = get::required(module, "module")?.as_encoder()?;
            let padding = get::optional_tensor(src_key_padding_mask, "src_key_padding_mask")?;
            let opts = TransformerEncoderForwardOpts {
                mask: get::optional_tensor(mask, "mask")?,
                src_key_padding_mask: padding,
                is_causal: get::optional_flag(is_causal, "is_causal")?,
            };
            encoder.try_forward_opts(get::tensor(src, "src")?, opts)
        })
    }
}

/// Makes a ConstantPad1d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_constant_pad1d_new(
    padding: *const [i64; 2],
    value: f64,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ConstantPad1d::new(padding, value)))
        })
    }
}

/// Makes a ReflectionPad1d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_reflection_pad1d_new(
    padding: *const [i64; 2],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ReflectionPad1d::new(padding)))
        })
    }
}

/// Makes a ReplicationPad1d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_replication_pad1d_new(
    padding: *const [i64; 2],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ReplicationPad1d::new(padding)))
        })
    }
}

/// Makes a CircularPad1d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_circular_pad1d_new(
    padding: *const [i64; 2],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::CircularPad1d::new(padding)))
        })
    }
}

/// Makes a ZeroPad1d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_zero_pad1d_new(
    padding: *const [i64; 2],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ZeroPad1d::new(padding)))
        })
    }
}

/// Makes a ConstantPad2d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_constant_pad2d_new(
    padding: *const [i64; 4],
    value: f64,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ConstantPad2d::new(padding, value)))
        })
    }
}

/// Makes a ReflectionPad2d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_reflection_pad2d_new(
    padding: *const [i64; 4],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ReflectionPad2d::new(padding)))
        })
    }
}

/// Makes a ReplicationPad2d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_replication_pad2d_new(
    padding: *const [i64; 4],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ReplicationPad2d::new(padding)))
        })
    }
}

/// Makes a CircularPad2d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_circular_pad2d_new(
    padding: *const [i64; 4],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::CircularPad2d::new(padding)))
        })
    }
}

/// Makes a ZeroPad2d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_zero_pad2d_new(
    padding: *const [i64; 4],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ZeroPad2d::new(padding)))
        })
    }
}

/// Makes a ConstantPad3d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_constant_pad3d_new(
    padding: *const [i64; 6],
    value: f64,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ConstantPad3d::new(padding, value)))
        })
    }
}

/// Makes a ReflectionPad3d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_reflection_pad3d_new(
    padding: *const [i64; 6],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ReflectionPad3d::new(padding)))
        })
    }
}

/// Makes a ReplicationPad3d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_replication_pad3d_new(
    padding: *const [i64; 6],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ReplicationPad3d::new(padding)))
        })
    }
}

/// Makes a CircularPad3d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_circular_pad3d_new(
    padding: *const [i64; 6],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::CircularPad3d::new(padding)))
        })
    }
}

/// Makes a ZeroPad3d layer. Padding pairs start at the last dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_zero_pad3d_new(
    padding: *const [i64; 6],
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let padding = *get::required(padding, "padding")?;
            Ok(t2r_module::layer(torch2rust::nn::ZeroPad3d::new(padding)))
        })
    }
}
