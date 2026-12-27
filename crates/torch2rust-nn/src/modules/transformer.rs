// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/transformer.py (missing: nested tensors as inputs)
//   merged torch/csrc/api/include/torch/nn/modules/transformercoder.h
//   merged torch/csrc/api/include/torch/nn/modules/transformerlayer.h
//   merged torch/csrc/api/include/torch/nn/options/transformercoder.h
//   merged torch/csrc/api/include/torch/nn/options/transformerlayer.h
//   merged torch/csrc/api/src/nn/modules/transformer.cpp
//   merged torch/csrc/api/src/nn/options/transformer.cpp

//! Transformer encoder and decoder (Vaswani et al., 2017).

use super::activation::{
    GELU, MultiheadAttention, MultiheadAttentionForwardOpts, MultiheadAttentionOpts, ReLU,
    copy_linear,
};
use super::container::Layer;
use super::dropout::Dropout;
use super::linear::{Linear, LinearOpts};
use super::module::{Forward, Member, ModuleField, Training};
use super::normalization::{LayerNorm, LayerNormOpts};
use crate::{Module, functional};
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::is_grad_enabled;
use torch2rust_c10::{
    Device, DeviceType, Error, Result, Scalar, ScalarType, torch_check_not_implemented, torch_error,
};

/// The function between the two linear layers of a [`TransformerEncoderLayer`].
///
/// ```
/// use torch2rust_nn::TransformerActivation;
///
/// assert!(matches!("gelu".parse(), Ok(TransformerActivation::GELU)));
/// ```
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum TransformerActivation {
    #[default]
    ReLU,
    GELU,
    /// Any other module, made with [`crate::layer`].
    Layer(Arc<dyn Layer>),
}

/// The name in PyTorch.
impl FromStr for TransformerActivation {
    type Err = Error;

    fn from_str(name: &str) -> Result<TransformerActivation> {
        match name {
            "relu" => Ok(TransformerActivation::ReLU),
            "gelu" => Ok(TransformerActivation::GELU),
            name => Err(torch_error!(Runtime, "activation should be relu/gelu, not {name}")),
        }
    }
}

impl fmt::Debug for TransformerActivation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransformerActivation::ReLU => f.write_str("ReLU"),
            TransformerActivation::GELU => f.write_str("GELU"),
            TransformerActivation::Layer(layer) => f.write_str(&layer.repr()),
        }
    }
}

/// A module is a member of the layer, and a function is a setting.
impl ModuleField for TransformerActivation {
    fn visit<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, Member<'a>)) {
        if let TransformerActivation::Layer(layer) = self {
            visit(name, Member::Module(layer.as_module()));
        }
    }
}

impl TransformerActivation {
    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        match self {
            TransformerActivation::ReLU => functional::try_relu(input),
            TransformerActivation::GELU => functional::try_gelu(input),
            TransformerActivation::Layer(layer) => layer.try_forward(input),
        }
    }

    fn is_relu_or_gelu(&self) -> bool {
        match self {
            TransformerActivation::ReLU | TransformerActivation::GELU => true,
            TransformerActivation::Layer(layer) => layer.is::<ReLU>() || layer.is::<GELU>(),
        }
    }

    /// Copies of a layer need parameters of their own, and a module of any type has no way to copy them.
    fn deep_copy(&self) -> Result<TransformerActivation> {
        if let TransformerActivation::Layer(layer) = self {
            torch_check_not_implemented!(
                layer.parameters().is_empty() && layer.buffers().is_empty(),
                "a transformer stack cannot copy an activation with parameters or buffers"
            );
        }
        Ok(self.clone())
    }
}

/// Self-attention and then two linear layers for each place. Both parts are added to their inputs, with
/// a [`LayerNorm`] after each sum, or before each part with `norm_first`.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, TransformerEncoderLayer, TransformerEncoderLayerOpts};
///
/// let opts = TransformerEncoderLayerOpts {
///     dim_feedforward: 64,
///     batch_first: true,
///     ..Default::default()
/// };
/// let layer = TransformerEncoderLayer::new_opts(16, 4, opts);
/// // Two sentences with ten words.
/// assert_eq!(layer.forward(&randn([2, 10, 16])).shape()[..], [2, 10, 16]);
/// ```
#[derive(Debug, Module)]
pub struct TransformerEncoderLayer {
    pub self_attn: MultiheadAttention,
    pub linear1: Linear,
    pub dropout: Dropout,
    pub linear2: Linear,
    pub norm_first: bool,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub dropout1: Dropout,
    pub dropout2: Dropout,
    pub activation: TransformerActivation,
    pub training: Training,
}

/// Optional arguments of [`TransformerEncoderLayer::new`].
#[derive(Debug, Clone)]
pub struct TransformerEncoderLayerOpts {
    /// The elements between the two linear layers.
    pub dim_feedforward: i64,
    /// The probability of all dropouts of the layer.
    pub dropout: f64,
    pub activation: TransformerActivation,
    pub layer_norm_eps: f64,
    /// Whether the inputs are `(batch, places, elements)` and not `(places, batch, elements)`.
    pub batch_first: bool,
    /// Normalizes the input of each part and not its sum.
    pub norm_first: bool,
    /// Whether the linear layers and the normalizations have a bias.
    pub bias: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for TransformerEncoderLayerOpts {
    fn default() -> TransformerEncoderLayerOpts {
        TransformerEncoderLayerOpts {
            dim_feedforward: 2048,
            dropout: 0.1,
            activation: TransformerActivation::ReLU,
            layer_norm_eps: 1e-5,
            batch_first: false,
            norm_first: false,
            bias: true,
            device: None,
            dtype: None,
        }
    }
}

/// Optional arguments of [`TransformerEncoderLayer::forward_opts`]. The masks are those of
/// [`MultiheadAttentionForwardOpts`].
#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerEncoderLayerForwardOpts<'a> {
    pub src_mask: Option<&'a Tensor>,
    pub src_key_padding_mask: Option<&'a Tensor>,
    /// Says that `src_mask` hides exactly the later places, so that a faster way can be used.
    pub is_causal: bool,
}

impl TransformerEncoderLayer {
    /// `d_model` is the number of elements of a place, and `nhead` that of the heads.
    #[track_caller]
    pub fn new(d_model: i64, nhead: i64) -> TransformerEncoderLayer {
        TransformerEncoderLayer::new_opts(d_model, nhead, TransformerEncoderLayerOpts::default())
    }

    /// Like [`TransformerEncoderLayer::new`], but returns the error.
    pub fn try_new(d_model: i64, nhead: i64) -> Result<TransformerEncoderLayer> {
        let opts = TransformerEncoderLayerOpts::default();
        TransformerEncoderLayer::try_new_opts(d_model, nhead, opts)
    }

    #[track_caller]
    pub fn new_opts(
        d_model: i64,
        nhead: i64,
        opts: TransformerEncoderLayerOpts,
    ) -> TransformerEncoderLayer {
        TransformerEncoderLayer::try_new_opts(d_model, nhead, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`TransformerEncoderLayer::new_opts`], but returns the error.
    pub fn try_new_opts(
        d_model: i64,
        nhead: i64,
        opts: TransformerEncoderLayerOpts,
    ) -> Result<TransformerEncoderLayer> {
        let TransformerEncoderLayerOpts { dim_feedforward, dropout, bias, device, dtype, .. } =
            opts;
        let attention = MultiheadAttentionOpts {
            dropout,
            bias,
            batch_first: opts.batch_first,
            device,
            dtype,
            ..Default::default()
        };
        let linear = LinearOpts { bias, device, dtype };
        let norm =
            LayerNormOpts { eps: opts.layer_norm_eps, bias, device, dtype, ..Default::default() };
        // The order of the fields is the one in which the original draws the weights.
        Ok(TransformerEncoderLayer {
            self_attn: MultiheadAttention::try_new_opts(d_model, nhead, attention)?,
            linear1: Linear::try_new_opts(d_model, dim_feedforward, linear)?,
            dropout: Dropout::try_new(dropout)?,
            linear2: Linear::try_new_opts(dim_feedforward, d_model, linear)?,
            norm_first: opts.norm_first,
            norm1: LayerNorm::try_new_opts(d_model, norm)?,
            norm2: LayerNorm::try_new_opts(d_model, norm)?,
            dropout1: Dropout::try_new(dropout)?,
            dropout2: Dropout::try_new(dropout)?,
            activation: opts.activation,
            training: Training::default(),
        })
    }

    /// Copies the layer with its parameters.
    fn deep_copy(&self) -> Result<TransformerEncoderLayer> {
        let dropout = |dropout: &Dropout| Dropout {
            p: dropout.p,
            inplace: dropout.inplace,
            training: Training::new(dropout.training.get()),
        };
        Ok(TransformerEncoderLayer {
            self_attn: self.self_attn.deep_copy()?,
            linear1: copy_linear(&self.linear1)?,
            dropout: dropout(&self.dropout),
            linear2: copy_linear(&self.linear2)?,
            norm_first: self.norm_first,
            norm1: self.norm1.deep_copy()?,
            norm2: self.norm2.deep_copy()?,
            dropout1: dropout(&self.dropout1),
            dropout2: dropout(&self.dropout2),
            activation: self.activation.deep_copy()?,
            training: Training::new(self.training.get()),
        })
    }

    /// [`Forward::forward`] with masks.
    #[track_caller]
    pub fn forward_opts(&self, src: &Tensor, opts: TransformerEncoderLayerForwardOpts) -> Tensor {
        self.try_forward_opts(src, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`TransformerEncoderLayer::forward_opts`], but returns the error.
    pub fn try_forward_opts(
        &self,
        src: &Tensor,
        opts: TransformerEncoderLayerForwardOpts,
    ) -> Result<Tensor> {
        let mask = |mask, name| functional::canonical_mask(mask, name, src.dtype());
        functional::check_mask_types(
            opts.src_key_padding_mask,
            "src_key_padding_mask",
            opts.src_mask,
            "src_mask",
        );
        let padding = mask(opts.src_key_padding_mask, "src_key_padding_mask")?;
        let src_mask = mask(opts.src_mask, "src_mask")?;
        let attention = MultiheadAttentionForwardOpts {
            key_padding_mask: padding.as_ref(),
            need_weights: false,
            attn_mask: src_mask.as_ref(),
            is_causal: opts.is_causal,
            ..Default::default()
        };
        if self.norm_first {
            let x = src.try_add(&self.attend(&self.norm1.try_forward(src)?, attention)?)?;
            x.try_add(&self.feed_forward(&self.norm2.try_forward(&x)?)?)
        } else {
            let x = self.norm1.try_forward(&src.try_add(&self.attend(src, attention)?)?)?;
            self.norm2.try_forward(&x.try_add(&self.feed_forward(&x)?)?)
        }
    }

    /// `_sa_block`
    fn attend(&self, x: &Tensor, opts: MultiheadAttentionForwardOpts) -> Result<Tensor> {
        let (output, _) = self.self_attn.try_forward_opts(x, x, x, opts)?;
        self.dropout1.try_forward(&output)
    }

    /// `_ff_block`
    fn feed_forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.activation.try_forward(&self.linear1.try_forward(x)?)?;
        let x = self.linear2.try_forward(&self.dropout.try_forward(&x)?)?;
        self.dropout2.try_forward(&x)
    }
}

impl Forward<&Tensor> for TransformerEncoderLayer {
    type Output = Tensor;

    fn try_forward(&self, src: &Tensor) -> Result<Tensor> {
        self.try_forward_opts(src, TransformerEncoderLayerForwardOpts::default())
    }
}

/// Several [`TransformerEncoderLayer`]s, one after the other.
///
/// All of them begin with the parameters of the layer that is given, of which each gets a copy.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::Tensor;
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{TransformerEncoder, TransformerEncoderForwardOpts, TransformerEncoderLayer};
/// use torch2rust_nn::TransformerEncoderLayerOpts;
///
/// let opts = TransformerEncoderLayerOpts { batch_first: true, ..Default::default() };
/// let encoder = TransformerEncoder::new(&TransformerEncoderLayer::new_opts(16, 4, opts), 2);
/// // The first sentence has three words, and the second one four.
/// let padding = Tensor::from_slice(&[0u8, 0, 0, 1, 0, 0, 0, 0], [2, 4]).ne_scalar(0);
/// let opts = TransformerEncoderForwardOpts {
///     src_key_padding_mask: Some(&padding),
///     ..Default::default()
/// };
/// assert_eq!(encoder.forward_opts(&randn([2, 4, 16]), opts).shape()[..], [2, 4, 16]);
/// ```
///
/// # The output at hidden places
///
/// In evaluation mode without gradients, PyTorch leaves out the places that `src_key_padding_mask` hides,
/// and returns zeros there before `norm`. It does so under many conditions, among them
/// `enable_nested_tensor`, `batch_first`, no `norm_first`, no `mask`, hidden places only at the end of
/// each row, and tensors on the CPU or CUDA. This module has the same zeros under the same conditions.
/// Otherwise the output at these places is what the layers compute for them.
///
/// In this mode, PyTorch also takes every number but 0 in a mask for hidden. Here the numbers of a mask
/// are always added to the scores, as PyTorch does during training.
#[derive(Module)]
pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
    pub norm: Option<Arc<dyn Layer>>,
    pub enable_nested_tensor: bool,
    /// Whether the layers allow what `enable_nested_tensor` asks for.
    pub use_nested_tensor: bool,
    pub mask_check: bool,
}

/// Optional arguments of [`TransformerEncoder::new`].
#[derive(Clone)]
pub struct TransformerEncoderOpts {
    /// Comes after the last layer. Make it with [`crate::layer`].
    pub norm: Option<Arc<dyn Layer>>,
    /// See [the output at hidden places](TransformerEncoder#the-output-at-hidden-places).
    pub enable_nested_tensor: bool,
    /// Without it, the module does not look whether the hidden places are at the end of each row, which
    /// they must be then.
    pub mask_check: bool,
}

impl Default for TransformerEncoderOpts {
    fn default() -> TransformerEncoderOpts {
        TransformerEncoderOpts { norm: None, enable_nested_tensor: true, mask_check: true }
    }
}

/// Optional arguments of [`TransformerEncoder::forward_opts`]. The masks are those of
/// [`MultiheadAttentionForwardOpts`].
#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerEncoderForwardOpts<'a> {
    pub mask: Option<&'a Tensor>,
    pub src_key_padding_mask: Option<&'a Tensor>,
    /// Whether `mask` hides exactly the later places. Without an answer, the module looks at its
    /// elements, for which a GPU has to finish its work.
    pub is_causal: Option<bool>,
}

impl TransformerEncoder {
    #[track_caller]
    pub fn new(encoder_layer: &TransformerEncoderLayer, num_layers: usize) -> TransformerEncoder {
        let opts = TransformerEncoderOpts::default();
        TransformerEncoder::new_opts(encoder_layer, num_layers, opts)
    }

    /// Like [`TransformerEncoder::new`], but returns the error.
    pub fn try_new(
        encoder_layer: &TransformerEncoderLayer,
        num_layers: usize,
    ) -> Result<TransformerEncoder> {
        let opts = TransformerEncoderOpts::default();
        TransformerEncoder::try_new_opts(encoder_layer, num_layers, opts)
    }

    #[track_caller]
    pub fn new_opts(
        encoder_layer: &TransformerEncoderLayer,
        num_layers: usize,
        opts: TransformerEncoderOpts,
    ) -> TransformerEncoder {
        TransformerEncoder::try_new_opts(encoder_layer, num_layers, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`TransformerEncoder::new_opts`], but returns the error.
    pub fn try_new_opts(
        encoder_layer: &TransformerEncoderLayer,
        num_layers: usize,
        opts: TransformerEncoderOpts,
    ) -> Result<TransformerEncoder> {
        let TransformerEncoderOpts { norm, enable_nested_tensor, mask_check } = opts;
        let layers = (0..num_layers).map(|_| encoder_layer.deep_copy()).collect::<Result<_>>()?;
        // The original warns if the layer does not allow it.
        let attention = &encoder_layer.self_attn;
        let layer = NestedTensorConditions {
            norm_first: encoder_layer.norm_first,
            batch_first: attention.batch_first,
            qkv_same_embed_dim: attention.in_proj_weight.is_some(),
            has_in_proj_bias: attention.in_proj_bias.is_some(),
            activation_relu_or_gelu: encoder_layer.activation.is_relu_or_gelu(),
            eps: [encoder_layer.norm1.eps, encoder_layer.norm2.eps],
            num_heads: attention.num_heads,
        };
        let use_nested_tensor =
            NestedTensorConditions::use_nested_tensor(enable_nested_tensor, layer.why_not());
        Ok(TransformerEncoder { layers, norm, enable_nested_tensor, use_nested_tensor, mask_check })
    }

    /// [`Forward::forward`] with masks.
    #[track_caller]
    pub fn forward_opts(&self, src: &Tensor, opts: TransformerEncoderForwardOpts) -> Tensor {
        self.try_forward_opts(src, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`TransformerEncoder::forward_opts`], but returns the error.
    pub fn try_forward_opts(
        &self,
        src: &Tensor,
        opts: TransformerEncoderForwardOpts,
    ) -> Result<Tensor> {
        let first = self.layers.first();
        let first = first.ok_or_else(|| torch_error!(Index, "index 0 is out of range"))?;
        let layer = EncoderLayerState {
            batch_first: first.self_attn.batch_first,
            training: first.training.get(),
            requires_grad: first.parameters().iter().any(|parameter| parameter.requires_grad()),
        };
        let mask_check = self.use_nested_tensor.then_some(self.mask_check);
        let pass = EncoderPass::try_new(src, opts, layer, mask_check)?;
        let mut output = src.shallow_clone();
        for layer in &self.layers {
            output = layer.try_forward_opts(&output, pass.layer_opts())?;
        }
        output = pass.try_finish(output)?;
        self.norm.as_ref().map_or(Ok(output.shallow_clone()), |norm| norm.try_forward(&output))
    }
}

/// What decides whether the original uses nested tensors for the layers of an encoder.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct NestedTensorConditions {
    pub norm_first: bool,
    pub batch_first: bool,
    pub qkv_same_embed_dim: bool,
    pub has_in_proj_bias: bool,
    pub activation_relu_or_gelu: bool,
    pub eps: [f64; 2],
    pub num_heads: i64,
}

impl NestedTensorConditions {
    #[doc(hidden)]
    pub fn use_nested_tensor(enabled: bool, reason: Option<&str>) -> bool {
        if let Some(reason) = reason.filter(|_| enabled) {
            torch2rust_c10::torch_warn!(
                "enable_nested_tensor is True, but self.use_nested_tensor is False because {reason}"
            );
        }
        enabled && reason.is_none()
    }

    /// Why it does not use them, in the words of its warning.
    pub fn why_not(&self) -> Option<&'static str> {
        [
            (self.norm_first, "encoder_layer.norm_first was True"),
            (
                !self.batch_first,
                "encoder_layer.self_attn.batch_first was not True(use batch_first for better \
                 inference performance)",
            ),
            (!self.qkv_same_embed_dim, "encoder_layer.self_attn._qkv_same_embed_dim was not True"),
            (!self.has_in_proj_bias, "encoder_layer.self_attn was passed bias=False"),
            (!self.activation_relu_or_gelu, "encoder_layer.activation_relu_or_gelu was not True"),
            (
                self.eps[0] != self.eps[1],
                "encoder_layer.norm1.eps was not equal to encoder_layer.norm2.eps",
            ),
            (self.num_heads % 2 != 0, "encoder_layer.self_attn.num_heads is odd"),
        ]
        .into_iter()
        .find_map(|(is_reason, reason)| is_reason.then_some(reason))
    }
}

/// What an encoder needs to know about its first layer.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct EncoderLayerState {
    pub batch_first: bool,
    pub training: bool,
    pub requires_grad: bool,
}

/// What [`TransformerEncoder`] computes before and after its layers. It is a part of its own so that a
/// binding whose layers are objects of another language can use it.
#[doc(hidden)]
pub struct EncoderPass {
    src_mask: Option<Tensor>,
    src_key_padding_mask: Option<Tensor>,
    is_causal: bool,
    /// The places whose output becomes zero.
    hidden: Option<Tensor>,
}

impl EncoderPass {
    /// `mask_check` is the setting of the encoder, or `None` if it uses no nested tensors.
    pub fn try_new(
        src: &Tensor,
        opts: TransformerEncoderForwardOpts,
        first: EncoderLayerState,
        mask_check: Option<bool>,
    ) -> Result<EncoderPass> {
        let mask = |mask, name| functional::canonical_mask(mask, name, src.dtype());
        functional::check_mask_types(
            opts.src_key_padding_mask,
            "src_key_padding_mask",
            opts.mask,
            "mask",
        );
        let padding = mask(opts.src_key_padding_mask, "src_key_padding_mask")?;
        let src_mask = mask(opts.mask, "mask")?;
        let len_dim = i64::from(src.dim() != 2 && first.batch_first);
        let len = src.try_size(len_dim)?;
        let is_causal = detect_is_causal_mask(src_mask.as_ref(), opts.is_causal, len)?;
        let mut pass =
            EncoderPass { src_mask, src_key_padding_mask: padding, is_causal, hidden: None };
        if let (Some(mask), None, Some(mask_check)) =
            (&pass.src_key_padding_mask, &pass.src_mask, mask_check)
            && leaves_out_hidden_places(first, src, mask, mask_check)?
        {
            pass.hidden = Some(ops::ne_scalar::call(mask, 0.into())?);
            pass.is_causal = false;
        }
        Ok(pass)
    }

    /// The arguments for every layer.
    pub fn layer_opts(&self) -> TransformerEncoderLayerForwardOpts<'_> {
        TransformerEncoderLayerForwardOpts {
            src_mask: self.src_mask.as_ref(),
            src_key_padding_mask: self.src_key_padding_mask.as_ref(),
            is_causal: self.is_causal,
        }
    }

    /// Changes the output of the last layer, before the last norm.
    pub fn try_finish(&self, output: Tensor) -> Result<Tensor> {
        let Some(hidden) = &self.hidden else { return Ok(output) };
        ops::masked_fill_scalar::call(&output, &ops::unsqueeze::call(hidden, -1)?, 0.into())
    }
}

/// Whether the original converts the input to a nested tensor, which has no hidden places.
fn leaves_out_hidden_places(
    first: EncoderLayerState,
    src: &Tensor,
    padding: &Tensor,
    mask_check: bool,
) -> Result<bool> {
    let is_possible = !first.training
        && src.dim() == 3
        && padding.sizes()[..] == src.sizes()[..2]
        && matches!(src.device().device_type(), DeviceType::CPU | DeviceType::CUDA);
    if !is_possible {
        return Ok(false);
    }
    if is_grad_enabled() && (src.requires_grad() || first.requires_grad) {
        return Ok(false);
    }
    // The original takes every number but 0 for hidden here, although it adds the numbers of a mask
    // elsewhere. So this only does the same if both mean the same.
    let is_hidden = ops::ne_scalar::call(padding, 0.into())?;
    let hides = ops::eq_scalar::call(padding, f64::NEG_INFINITY.into())?;
    if is_true(&ops::any::call(&ops::ne::call(&is_hidden, &hides)?)?)? {
        return Ok(false);
    }
    let len = padding.try_size(1)?;
    if !mask_check || len < 2 {
        return Ok(true);
    }
    // A hidden place must not have a visible one after it.
    let part = |start| ops::narrow::call(&is_hidden, 1, start, len - 1);
    let is_wrong = ops::gt::call(&part(0)?, &part(1)?)?;
    Ok(!is_true(&ops::any::call(&is_wrong)?)?)
}

impl Forward<&Tensor> for TransformerEncoder {
    type Output = Tensor;

    fn try_forward(&self, src: &Tensor) -> Result<Tensor> {
        self.try_forward_opts(src, TransformerEncoderForwardOpts::default())
    }
}

/// The value of a tensor with one element of the type `bool`.
fn is_true(tensor: &Tensor) -> Result<bool> {
    tensor.try_item()?.to::<bool>()
}

/// `_detect_is_causal_mask`: whether the mask, which is added to the scores, hides exactly the later
/// places. An answer of the caller is taken as it is.
fn detect_is_causal_mask(
    mask: Option<&Tensor>,
    is_causal: Option<bool>,
    size: i64,
) -> Result<bool> {
    let (None, Some(mask)) = (is_causal, mask) else { return Ok(is_causal == Some(true)) };
    let opts =
        GenerateSquareSubsequentMaskOpts { dtype: Some(mask.dtype()), device: Some(mask.device()) };
    let causal = Transformer::try_generate_square_subsequent_mask_opts(size, opts)?;
    if mask.sizes()[..] != [size, size] {
        return Ok(false);
    }
    is_true(&ops::all::call(&ops::eq::call(mask, &causal)?)?)
}

/// Self-attention, attention over encoder memory, and a feed-forward block.
#[derive(Debug, Module)]
pub struct TransformerDecoderLayer {
    pub self_attn: MultiheadAttention,
    pub multihead_attn: MultiheadAttention,
    pub linear1: Linear,
    pub dropout: Dropout,
    pub linear2: Linear,
    pub norm_first: bool,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub norm3: LayerNorm,
    pub dropout1: Dropout,
    pub dropout2: Dropout,
    pub dropout3: Dropout,
    pub activation: TransformerActivation,
    // DecoderLayer.__setstate__ adds F.relu when the activation is a registered child.
    // Keep the child visible to module traversal even when the function shadows it.
    activation_shadowed: bool,
    pub training: Training,
}

pub type TransformerDecoderLayerOpts = TransformerEncoderLayerOpts;

#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerDecoderForwardOpts<'a> {
    pub tgt_mask: Option<&'a Tensor>,
    pub memory_mask: Option<&'a Tensor>,
    pub tgt_key_padding_mask: Option<&'a Tensor>,
    pub memory_key_padding_mask: Option<&'a Tensor>,
    pub tgt_is_causal: Option<bool>,
    pub memory_is_causal: bool,
}

pub type TransformerDecoderLayerForwardOpts<'a> = TransformerDecoderForwardOpts<'a>;

impl TransformerDecoderLayer {
    /// `d_model` is the number of elements of a place, and `nhead` that of the heads.
    #[track_caller]
    pub fn new(d_model: i64, nhead: i64) -> TransformerDecoderLayer {
        TransformerDecoderLayer::new_opts(d_model, nhead, TransformerDecoderLayerOpts::default())
    }

    /// Like [`TransformerDecoderLayer::new`], but returns the error.
    pub fn try_new(d_model: i64, nhead: i64) -> Result<TransformerDecoderLayer> {
        let opts = TransformerDecoderLayerOpts::default();
        TransformerDecoderLayer::try_new_opts(d_model, nhead, opts)
    }

    #[track_caller]
    pub fn new_opts(
        d_model: i64,
        nhead: i64,
        opts: TransformerDecoderLayerOpts,
    ) -> TransformerDecoderLayer {
        TransformerDecoderLayer::try_new_opts(d_model, nhead, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`TransformerDecoderLayer::new_opts`], but returns the error.
    pub fn try_new_opts(
        d_model: i64,
        nhead: i64,
        opts: TransformerDecoderLayerOpts,
    ) -> Result<TransformerDecoderLayer> {
        let TransformerDecoderLayerOpts { dim_feedforward, dropout, bias, device, dtype, .. } =
            opts;
        let attention = MultiheadAttentionOpts {
            dropout,
            bias,
            batch_first: opts.batch_first,
            device,
            dtype,
            ..Default::default()
        };
        let linear = LinearOpts { bias, device, dtype };
        let norm =
            LayerNormOpts { eps: opts.layer_norm_eps, bias, device, dtype, ..Default::default() };
        // The order of the fields is the one in which the original draws the weights.
        Ok(TransformerDecoderLayer {
            self_attn: MultiheadAttention::try_new_opts(d_model, nhead, attention)?,
            multihead_attn: MultiheadAttention::try_new_opts(d_model, nhead, attention)?,
            linear1: Linear::try_new_opts(d_model, dim_feedforward, linear)?,
            dropout: Dropout::try_new(dropout)?,
            linear2: Linear::try_new_opts(dim_feedforward, d_model, linear)?,
            norm_first: opts.norm_first,
            norm1: LayerNorm::try_new_opts(d_model, norm)?,
            norm2: LayerNorm::try_new_opts(d_model, norm)?,
            norm3: LayerNorm::try_new_opts(d_model, norm)?,
            dropout1: Dropout::try_new(dropout)?,
            dropout2: Dropout::try_new(dropout)?,
            dropout3: Dropout::try_new(dropout)?,
            activation: opts.activation,
            activation_shadowed: false,
            training: Training::default(),
        })
    }

    /// Copies the layer with its parameters.
    fn deep_copy(&self) -> Result<TransformerDecoderLayer> {
        let dropout = |dropout: &Dropout| Dropout {
            p: dropout.p,
            inplace: dropout.inplace,
            training: Training::new(dropout.training.get()),
        };
        Ok(TransformerDecoderLayer {
            self_attn: self.self_attn.deep_copy()?,
            multihead_attn: self.multihead_attn.deep_copy()?,
            linear1: copy_linear(&self.linear1)?,
            dropout: dropout(&self.dropout),
            linear2: copy_linear(&self.linear2)?,
            norm_first: self.norm_first,
            norm1: self.norm1.deep_copy()?,
            norm2: self.norm2.deep_copy()?,
            norm3: self.norm3.deep_copy()?,
            dropout1: dropout(&self.dropout1),
            dropout2: dropout(&self.dropout2),
            dropout3: dropout(&self.dropout3),
            activation: self.activation.deep_copy()?,
            activation_shadowed: matches!(self.activation, TransformerActivation::Layer(_)),
            training: Training::new(self.training.get()),
        })
    }

    pub fn forward_opts(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        opts: TransformerDecoderLayerForwardOpts,
    ) -> Tensor {
        self.try_forward_opts(tgt, memory, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_forward_opts(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        opts: TransformerDecoderLayerForwardOpts,
    ) -> Result<Tensor> {
        let residual = |x: &Tensor, norm: &LayerNorm, block: &dyn Fn(&Tensor) -> Result<Tensor>| {
            if self.norm_first {
                x.try_add(&block(&norm.try_forward(x)?)?)
            } else {
                norm.try_forward(&x.try_add(&block(x)?)?)
            }
        };
        let x = residual(tgt, &self.norm1, &|x| {
            let attention = MultiheadAttentionForwardOpts {
                key_padding_mask: opts.tgt_key_padding_mask,
                need_weights: false,
                attn_mask: opts.tgt_mask,
                is_causal: opts.tgt_is_causal.unwrap_or(false),
                ..Default::default()
            };
            let (output, _) = self.self_attn.try_forward_opts(x, x, x, attention)?;
            self.dropout1.try_forward(&output)
        })?;
        let x = residual(&x, &self.norm2, &|x| {
            let attention = MultiheadAttentionForwardOpts {
                key_padding_mask: opts.memory_key_padding_mask,
                need_weights: false,
                attn_mask: opts.memory_mask,
                is_causal: opts.memory_is_causal,
                ..Default::default()
            };
            let (output, _) = self.multihead_attn.try_forward_opts(x, memory, memory, attention)?;
            self.dropout2.try_forward(&output)
        })?;
        residual(&x, &self.norm3, &|x| {
            let hidden = self.linear1.try_forward(x)?;
            let x = if self.activation_shadowed {
                functional::try_relu(&hidden)?
            } else {
                self.activation.try_forward(&hidden)?
            };
            let x = self.linear2.try_forward(&self.dropout.try_forward(&x)?)?;
            self.dropout3.try_forward(&x)
        })
    }
}

#[derive(Module)]
pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
    pub norm: Option<Arc<dyn Layer>>,
}

#[derive(Default, Clone)]
pub struct TransformerDecoderOpts {
    pub norm: Option<Arc<dyn Layer>>,
}

#[doc(hidden)]
pub fn decoder_is_causal(
    tgt: &Tensor,
    batch_first: bool,
    mask: Option<&Tensor>,
    hint: Option<bool>,
) -> Result<bool> {
    let len = tgt.try_size(i64::from(tgt.dim() != 2 && batch_first))?;
    detect_is_causal_mask(mask, hint, len)
}

impl TransformerDecoder {
    pub fn new(layer: &TransformerDecoderLayer, num_layers: usize) -> Self {
        Self::new_opts(layer, num_layers, Default::default())
    }

    pub fn try_new(layer: &TransformerDecoderLayer, num_layers: usize) -> Result<Self> {
        Self::try_new_opts(layer, num_layers, Default::default())
    }

    pub fn new_opts(
        layer: &TransformerDecoderLayer,
        num_layers: usize,
        opts: TransformerDecoderOpts,
    ) -> Self {
        Self::try_new_opts(layer, num_layers, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_new_opts(
        layer: &TransformerDecoderLayer,
        num_layers: usize,
        opts: TransformerDecoderOpts,
    ) -> Result<Self> {
        let layers = (0..num_layers).map(|_| layer.deep_copy()).collect::<Result<_>>()?;
        Ok(Self { layers, norm: opts.norm })
    }

    pub fn forward_opts(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        opts: TransformerDecoderForwardOpts,
    ) -> Tensor {
        self.try_forward_opts(tgt, memory, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_forward_opts(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        mut opts: TransformerDecoderForwardOpts,
    ) -> Result<Tensor> {
        let first =
            self.layers.first().ok_or_else(|| torch_error!(Index, "index 0 is out of range"))?;
        opts.tgt_is_causal = Some(decoder_is_causal(
            tgt,
            first.self_attn.batch_first,
            opts.tgt_mask,
            opts.tgt_is_causal,
        )?);
        let mut output = tgt.shallow_clone();
        for layer in &self.layers {
            output = layer.try_forward_opts(&output, memory, opts)?;
        }
        if let Some(norm) = &self.norm {
            output = norm.try_forward(&output)?;
        }
        Ok(output)
    }
}

macro_rules! forward_pair {
    ($name:ident) => {
        impl Forward<(&Tensor, &Tensor)> for $name {
            type Output = Tensor;
            fn try_forward(&self, (first, second): (&Tensor, &Tensor)) -> Result<Tensor> {
                self.try_forward_opts(first, second, Default::default())
            }
        }
    };
}

forward_pair!(TransformerDecoderLayer);
forward_pair!(TransformerDecoder);

/// An encoder followed by a decoder that attends to its output.
#[derive(Module)]
pub struct Transformer {
    pub encoder: TransformerEncoder,
    pub decoder: TransformerDecoder,
    pub d_model: i64,
    pub nhead: i64,
    pub batch_first: bool,
}

pub struct TransformerOpts {
    pub d_model: i64,
    pub nhead: i64,
    pub num_encoder_layers: usize,
    pub num_decoder_layers: usize,
    pub dim_feedforward: i64,
    pub dropout: f64,
    pub activation: TransformerActivation,
    pub custom_encoder: Option<TransformerEncoder>,
    pub custom_decoder: Option<TransformerDecoder>,
    pub layer_norm_eps: f64,
    pub batch_first: bool,
    pub norm_first: bool,
    pub bias: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for TransformerOpts {
    fn default() -> Self {
        let layer = TransformerEncoderLayerOpts::default();
        Self {
            d_model: 512,
            nhead: 8,
            num_encoder_layers: 6,
            num_decoder_layers: 6,
            dim_feedforward: layer.dim_feedforward,
            dropout: layer.dropout,
            activation: layer.activation,
            custom_encoder: None,
            custom_decoder: None,
            layer_norm_eps: layer.layer_norm_eps,
            batch_first: layer.batch_first,
            norm_first: layer.norm_first,
            bias: layer.bias,
            device: None,
            dtype: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerForwardOpts<'a> {
    pub src_mask: Option<&'a Tensor>,
    pub tgt_mask: Option<&'a Tensor>,
    pub memory_mask: Option<&'a Tensor>,
    pub src_key_padding_mask: Option<&'a Tensor>,
    pub tgt_key_padding_mask: Option<&'a Tensor>,
    pub memory_key_padding_mask: Option<&'a Tensor>,
    pub src_is_causal: Option<bool>,
    pub tgt_is_causal: Option<bool>,
    pub memory_is_causal: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GenerateSquareSubsequentMaskOpts {
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for Transformer {
    fn default() -> Self {
        Self::new()
    }
}

impl Transformer {
    pub fn new() -> Self {
        Self::new_opts(Default::default())
    }

    pub fn try_new() -> Result<Self> {
        Self::try_new_opts(Default::default())
    }

    pub fn new_opts(opts: TransformerOpts) -> Self {
        Self::try_new_opts(opts).unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_new_opts(opts: TransformerOpts) -> Result<Self> {
        let TransformerOpts {
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            layer_norm_eps,
            batch_first,
            norm_first,
            bias,
            device,
            dtype,
            ..
        } = opts;
        let layer = TransformerEncoderLayerOpts {
            dim_feedforward,
            dropout,
            activation,
            layer_norm_eps,
            batch_first,
            norm_first,
            bias,
            device,
            dtype,
        };
        let norm = || {
            let opts =
                LayerNormOpts { eps: layer_norm_eps, bias, device, dtype, ..Default::default() };
            Ok::<_, Error>(Some(crate::layer(LayerNorm::try_new_opts(d_model, opts)?)))
        };
        let encoder = match opts.custom_encoder {
            Some(encoder) => encoder,
            None => {
                let encoder = TransformerEncoderLayer::try_new_opts(d_model, nhead, layer.clone())?;
                TransformerEncoder::try_new_opts(
                    &encoder,
                    opts.num_encoder_layers,
                    TransformerEncoderOpts { norm: norm()?, ..Default::default() },
                )?
            }
        };
        let decoder = match opts.custom_decoder {
            Some(decoder) => decoder,
            None => {
                let decoder = TransformerDecoderLayer::try_new_opts(d_model, nhead, layer)?;
                TransformerDecoder::try_new_opts(
                    &decoder,
                    opts.num_decoder_layers,
                    TransformerDecoderOpts { norm: norm()? },
                )?
            }
        };
        let net = Self { encoder, decoder, d_model, nhead, batch_first };
        for parameter in net.parameters() {
            Self::reset_parameter(&parameter)?;
        }
        Ok(net)
    }

    #[doc(hidden)]
    pub fn reset_parameter(parameter: &Tensor) -> Result<()> {
        if parameter.dim() > 1 {
            crate::init::try_xavier_uniform_(parameter)?;
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn check_inputs(src: &Tensor, tgt: &Tensor, d_model: i64, batch_first: bool) -> Result<()> {
        let batch = i64::from(!batch_first);
        if src.try_size(batch)? != tgt.try_size(batch)? && src.dim() == 3 {
            return Err(torch_error!(Runtime, "the batch number of src and tgt must be equal"));
        }
        if src.try_size(-1)? != d_model || tgt.try_size(-1)? != d_model {
            return Err(torch_error!(
                Runtime,
                "the feature number of src and tgt must be equal to d_model"
            ));
        }
        Ok(())
    }

    pub fn forward_opts(&self, src: &Tensor, tgt: &Tensor, opts: TransformerForwardOpts) -> Tensor {
        self.try_forward_opts(src, tgt, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_forward_opts(
        &self,
        src: &Tensor,
        tgt: &Tensor,
        opts: TransformerForwardOpts,
    ) -> Result<Tensor> {
        Self::check_inputs(src, tgt, self.d_model, self.batch_first)?;
        let memory = self.encoder.try_forward_opts(
            src,
            TransformerEncoderForwardOpts {
                mask: opts.src_mask,
                src_key_padding_mask: opts.src_key_padding_mask,
                is_causal: opts.src_is_causal,
            },
        )?;
        self.decoder.try_forward_opts(
            tgt,
            &memory,
            TransformerDecoderForwardOpts {
                tgt_mask: opts.tgt_mask,
                memory_mask: opts.memory_mask,
                tgt_key_padding_mask: opts.tgt_key_padding_mask,
                memory_key_padding_mask: opts.memory_key_padding_mask,
                tgt_is_causal: opts.tgt_is_causal,
                memory_is_causal: opts.memory_is_causal,
            },
        )
    }

    pub fn generate_square_subsequent_mask(sz: i64) -> Tensor {
        Self::generate_square_subsequent_mask_opts(sz, Default::default())
    }

    pub fn try_generate_square_subsequent_mask(sz: i64) -> Result<Tensor> {
        Self::try_generate_square_subsequent_mask_opts(sz, Default::default())
    }

    pub fn generate_square_subsequent_mask_opts(
        sz: i64,
        opts: GenerateSquareSubsequentMaskOpts,
    ) -> Tensor {
        Self::try_generate_square_subsequent_mask_opts(sz, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_generate_square_subsequent_mask_opts(
        sz: i64,
        opts: GenerateSquareSubsequentMaskOpts,
    ) -> Result<Tensor> {
        let infinity = Scalar::Double(f64::NEG_INFINITY);
        let mask = ops::full::call(&[sz, sz], infinity, opts.dtype, None, opts.device, None)?;
        ops::triu::call(&mask, 1)
    }
}

forward_pair!(Transformer);
