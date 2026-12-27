// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/__init__.py (missing: what the headers of the other files miss)

//! Neural network modules, functional API and initialization.
//!
//! This crate corresponds to `torch/nn` in PyTorch, with its names, defaults and errors.
//!
//! - [`Module`] is what all modules can do, and `#[derive(Module)]` makes a structure one.
//!   [`Forward`] says what a module computes.
//! - The layers and losses are at the top level, as in `torch.nn`: [`Linear`], [`ReLU`],
//!   [`CrossEntropyLoss`] and so on. [`Sequential`], [`ModuleList`] and [`ModuleDict`] hold others.
//! - [`Parameter`] and [`Buffer`] are the tensors of a module.
//! - [`functional`] has the same computations as functions, [`init`] fills parameters, and [`utils`]
//!   works on gradients.
//!
//! # Adding a module
//!
//! Write the structure into the file with the name of the original, with `#[derive(Module)]`, its
//! fields in the order in which Python registers them, and the settings that `extra_repr` shows there.
//! Its computation goes to [`functional`]. A module with `_version` 2 gets `#[module(version = 2)]`, and
//! with `upgrade_state` it can read what version 1 has written. Add its options to `tests/parity/suites/nn_modules.py`.
#![forbid(unsafe_code)]

// The derive macro names this crate by a path that must also work inside of it.
extern crate self as torch2rust_nn;

pub mod functional;
pub mod grad;
#[allow(non_snake_case, reason = "`_opts` follows the name, and that ends with an underscore")]
pub mod init;
pub mod modules;
pub mod parameter;
#[allow(non_snake_case, reason = "as for `init`")]
pub mod utils;

pub use modules::activation::{
    CELU, CELUOpts, ELU, ELUOpts, GELU, GELUOpts, GLU, GLUOpts, Hardshrink, HardshrinkOpts,
    Hardsigmoid, HardsigmoidOpts, Hardswish, HardswishOpts, Hardtanh, HardtanhOpts, LeakyReLU,
    LeakyReLUOpts, LogSigmoid, LogSoftmax, Mish, MishOpts, MultiheadAttention,
    MultiheadAttentionForwardOpts, MultiheadAttentionOpts, PReLU, PReLUOpts, RReLU, RReLUOpts,
    ReLU, ReLU6, ReLU6Opts, ReLUOpts, SELU, SELUOpts, SiLU, SiLUOpts, Sigmoid, Softmax, Softmax2d,
    Softmin, Softplus, SoftplusOpts, Softshrink, SoftshrinkOpts, Softsign, Tanh, Tanhshrink,
    Threshold, ThresholdOpts,
};
pub use modules::adaptive::{
    ASMOutput, AdaptiveLogSoftmaxWithLoss, AdaptiveLogSoftmaxWithLossOpts,
};
pub use modules::batchnorm::{BatchNorm1d, BatchNorm2d, BatchNorm3d, BatchNormOpts};
pub use modules::bilinear::{Bilinear, BilinearOpts};
pub use modules::channelshuffle::ChannelShuffle;
pub use modules::container::{
    Container, IntoLayer, IntoLayers, Layer, ModuleDict, ModuleList, ParameterDict, Sequential,
    layer,
};
pub use modules::conv::{
    Conv1d, Conv1dOpts, Conv2d, Conv2dOpts, Conv3d, Conv3dOpts, ConvTranspose1d,
    ConvTranspose1dOpts, ConvTranspose2d, ConvTranspose2dOpts, ConvTranspose3d,
    ConvTranspose3dOpts, Padding, PaddingMode,
};
pub use modules::cross_map::{CrossMapLRN2d, CrossMapLRN2dOpts};
pub use modules::distance::*;
pub use modules::dropout::{
    AlphaDropout, Dropout, Dropout1d, Dropout2d, Dropout3d, DropoutOpts, FeatureAlphaDropout,
};
pub use modules::flatten::{Flatten, FlattenOpts, Unflatten};
pub use modules::fold::{Fold, FoldOpts, Unfold, UnfoldOpts};
pub use modules::instancenorm::{InstanceNorm1d, InstanceNorm2d, InstanceNorm3d, InstanceNormOpts};
pub use modules::linear::{Identity, Linear, LinearOpts};
pub use modules::loss::*;
pub use modules::module::{
    Forward, HookHandle, Hooked, IncompatibleKeys, LoadStateDictOpts, Member, Module, ModuleField,
    NamedOpts, StateDictOpts, Training,
};
pub use modules::normalization::{
    GroupNorm, GroupNormOpts, LayerNorm, LayerNormOpts, LocalResponseNorm, LocalResponseNormOpts,
    RMSNorm, RMSNormOpts,
};
pub use modules::padding::*;
pub use modules::pixelshuffle::{PixelShuffle, PixelUnshuffle};
pub use modules::pooling::{
    AdaptiveAvgPool1d, AdaptiveAvgPool2d, AdaptiveAvgPool3d, AdaptiveMaxPool1d, AdaptiveMaxPool2d,
    AdaptiveMaxPool3d, AvgPool1d, AvgPool1dOpts, AvgPool2d, AvgPool2dOpts, AvgPool3d,
    AvgPool3dOpts, FractionalMaxPool2d, FractionalMaxPool3d, LPPool1d, LPPool2d, LPPool3d,
    MaxPool1d, MaxPool1dOpts, MaxPool2d, MaxPool2dOpts, MaxPool3d, MaxPool3dOpts, MaxUnpool1d,
    MaxUnpool2d, MaxUnpool3d,
};
pub use modules::sparse::{
    Embedding, EmbeddingBag, EmbeddingBagFromPretrainedOpts, EmbeddingBagOpts,
    EmbeddingFromPretrainedOpts, EmbeddingOpts,
};
pub use modules::transformer::{
    GenerateSquareSubsequentMaskOpts, Transformer, TransformerActivation, TransformerDecoder,
    TransformerDecoderForwardOpts, TransformerDecoderLayer, TransformerDecoderLayerForwardOpts,
    TransformerDecoderLayerOpts, TransformerDecoderOpts, TransformerEncoder,
    TransformerEncoderForwardOpts, TransformerEncoderLayer, TransformerEncoderLayerForwardOpts,
    TransformerEncoderLayerOpts, TransformerEncoderOpts, TransformerForwardOpts, TransformerOpts,
};
pub use modules::upsampling::{Upsample, UpsampleOpts, UpsamplingBilinear2d, UpsamplingNearest2d};
pub use modules::utils::{OutputSize, Size};
pub use parameter::{Buffer, BufferOpts, Parameter, ParameterOpts};
pub use torch2rust_aten::Reduction;
pub use torch2rust_autograd::ZeroGradOpts;
/// Makes a structure a [`trait@Module`].
pub use torch2rust_macros::ModuleInWorkspace as Module;

/// What the code from the derive macro names.
#[doc(hidden)]
pub mod __private {
    pub use torch2rust_aten::Dict;
    pub use torch2rust_c10::Result;
}
pub use modules::rnn::*;
