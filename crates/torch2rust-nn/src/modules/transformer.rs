// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/transformer.py (missing: Transformer, TransformerDecoder, TransformerDecoderLayer, nested tensors as inputs)
//   partial torch/csrc/api/include/torch/nn/modules/transformercoder.h (missing: TransformerDecoder)
//   partial torch/csrc/api/include/torch/nn/modules/transformerlayer.h (missing: TransformerDecoderLayer)
//   partial torch/csrc/api/include/torch/nn/options/transformercoder.h (missing: TransformerDecoder)
//   partial torch/csrc/api/include/torch/nn/options/transformerlayer.h (missing: TransformerDecoderLayer)
//   partial torch/csrc/api/src/nn/modules/transformer.cpp (missing: Transformer, TransformerDecoder, TransformerDecoderLayer)
//   partial torch/csrc/api/src/nn/options/transformer.cpp (missing: Transformer, TransformerDecoder, TransformerDecoderLayer)

//! The encoder of a transformer (Vaswani et al., 2017).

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
                "a TransformerEncoder cannot copy an activation with parameters or buffers"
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
    if mask.sizes()[..] != [size, size] {
        return Ok(false);
    }
    let infinity = Scalar::Double(f64::NEG_INFINITY);
    let (dtype, device) = (Some(mask.dtype()), Some(mask.device()));
    let causal = ops::full::call(&[size, size], infinity, dtype, None, device, None)?;
    let causal = ops::triu::call(&causal, 1)?;
    is_true(&ops::all::call(&ops::eq::call(mask, &causal)?)?)
}
