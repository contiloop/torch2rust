// SPDX-License-Identifier: BSD-3-Clause

use super::python_float;
use crate::{
    Embedding, EmbeddingFromPretrainedOpts, EmbeddingOpts, Forward, Module, Parameter, functional,
    init,
};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Device, Result, ScalarType};

/// A learned table with one pooled result per group of indices.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct EmbeddingBag {
    pub num_embeddings: i64,
    pub embedding_dim: i64,
    pub max_norm: Option<f64>,
    pub norm_type: f64,
    pub scale_grad_by_freq: bool,
    pub mode: String,
    pub sparse: bool,
    pub include_last_offset: bool,
    pub padding_idx: Option<i64>,
    pub weight: Parameter,
}

#[derive(Debug, Clone)]
pub struct EmbeddingBagOpts {
    pub max_norm: Option<f64>,
    pub norm_type: f64,
    pub scale_grad_by_freq: bool,
    pub mode: String,
    pub sparse: bool,
    pub include_last_offset: bool,
    pub padding_idx: Option<i64>,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for EmbeddingBagOpts {
    fn default() -> Self {
        let o = functional::EmbeddingBagOpts::default();
        Self {
            max_norm: o.max_norm,
            norm_type: o.norm_type,
            scale_grad_by_freq: o.scale_grad_by_freq,
            mode: o.mode.to_owned(),
            sparse: o.sparse,
            include_last_offset: o.include_last_offset,
            padding_idx: o.padding_idx,
            device: None,
            dtype: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EmbeddingBagFromPretrainedOpts {
    pub freeze: bool,
    pub max_norm: Option<f64>,
    pub norm_type: f64,
    pub scale_grad_by_freq: bool,
    pub mode: String,
    pub sparse: bool,
    pub include_last_offset: bool,
    pub padding_idx: Option<i64>,
}

impl Default for EmbeddingBagFromPretrainedOpts {
    fn default() -> Self {
        let o = EmbeddingBagOpts::default();
        Self {
            freeze: EmbeddingFromPretrainedOpts::default().freeze,
            max_norm: o.max_norm,
            norm_type: o.norm_type,
            scale_grad_by_freq: o.scale_grad_by_freq,
            mode: o.mode,
            sparse: o.sparse,
            include_last_offset: o.include_last_offset,
            padding_idx: o.padding_idx,
        }
    }
}

impl EmbeddingBag {
    fn from_table(t: Embedding, mode: String, include_last_offset: bool) -> Self {
        Self {
            num_embeddings: t.num_embeddings,
            embedding_dim: t.embedding_dim,
            max_norm: t.max_norm,
            norm_type: t.norm_type,
            scale_grad_by_freq: t.scale_grad_by_freq,
            mode,
            sparse: false,
            include_last_offset,
            padding_idx: t.padding_idx,
            weight: t.weight,
        }
    }
    pub fn try_uninit_opts(n: i64, d: i64, o: EmbeddingBagOpts) -> Result<Self> {
        let opts = EmbeddingOpts {
            max_norm: o.max_norm,
            norm_type: o.norm_type,
            scale_grad_by_freq: o.scale_grad_by_freq,
            sparse: o.sparse,
            padding_idx: o.padding_idx,
            device: o.device,
            dtype: o.dtype,
        };
        Ok(Self::from_table(Embedding::try_uninit_opts(n, d, opts)?, o.mode, o.include_last_offset))
    }
    pub fn try_new_opts(n: i64, d: i64, o: EmbeddingBagOpts) -> Result<Self> {
        let layer = Self::try_uninit_opts(n, d, o)?;
        layer.try_reset_parameters()?;
        Ok(layer)
    }
    pub fn try_new(n: i64, d: i64) -> Result<Self> {
        Self::try_new_opts(n, d, Default::default())
    }
    #[track_caller]
    pub fn new(n: i64, d: i64) -> Self {
        Self::try_new(n, d).unwrap_or_else(|e| panic!("{e}"))
    }
    #[track_caller]
    pub fn new_opts(n: i64, d: i64, o: EmbeddingBagOpts) -> Self {
        Self::try_new_opts(n, d, o).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_from_pretrained_opts(w: &Tensor, o: EmbeddingBagFromPretrainedOpts) -> Result<Self> {
        let opts = EmbeddingFromPretrainedOpts {
            freeze: o.freeze,
            max_norm: o.max_norm,
            norm_type: o.norm_type,
            scale_grad_by_freq: o.scale_grad_by_freq,
            sparse: o.sparse,
            padding_idx: o.padding_idx,
        };
        Ok(Self::from_table(
            Embedding::try_from_pretrained_opts(w, opts)?,
            o.mode,
            o.include_last_offset,
        ))
    }
    pub fn try_from_pretrained(w: &Tensor) -> Result<Self> {
        Self::try_from_pretrained_opts(w, Default::default())
    }
    #[track_caller]
    pub fn from_pretrained(w: &Tensor) -> Self {
        Self::try_from_pretrained(w).unwrap_or_else(|e| panic!("{e}"))
    }
    #[track_caller]
    pub fn from_pretrained_opts(w: &Tensor, o: EmbeddingBagFromPretrainedOpts) -> Self {
        Self::try_from_pretrained_opts(w, o).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_reset_parameters(&self) -> Result<()> {
        init::try_normal_(&self.weight)?;
        if let Some(p) = self.padding_idx {
            let _guard = torch2rust_autograd::no_grad();
            ops::zero_::call(&ops::select::call(&self.weight, 0, p)?)?;
        }
        Ok(())
    }
    #[track_caller]
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|e| panic!("{e}"))
    }
    fn extra_repr(&self) -> String {
        let mut s = format!("{}, {}", self.num_embeddings, self.embedding_dim);
        if let Some(m) = self.max_norm {
            s += &format!(", max_norm={}", python_float(m));
        }
        if self.norm_type != 2.0 {
            s += &format!(", norm_type={}", python_float(self.norm_type));
        }
        if self.scale_grad_by_freq {
            s += ", scale_grad_by_freq=True";
        }
        s += &format!(", mode='{}'", self.mode);
        if let Some(p) = self.padding_idx {
            s += &format!(", padding_idx={p}");
        }
        s
    }
}

impl Forward<(&Tensor, Option<&Tensor>, Option<&Tensor>)> for EmbeddingBag {
    type Output = Tensor;
    fn try_forward(
        &self,
        (input, offsets, per_sample_weights): (&Tensor, Option<&Tensor>, Option<&Tensor>),
    ) -> Result<Tensor> {
        let opts = functional::EmbeddingBagOpts {
            offsets,
            max_norm: self.max_norm,
            norm_type: self.norm_type,
            scale_grad_by_freq: self.scale_grad_by_freq,
            mode: &self.mode,
            sparse: self.sparse,
            per_sample_weights,
            include_last_offset: self.include_last_offset,
            padding_idx: self.padding_idx,
        };
        functional::try_embedding_bag_opts(input, &self.weight, opts)
    }
}

impl Forward<&Tensor> for EmbeddingBag {
    type Output = Tensor;
    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        self.try_forward((input, None, None))
    }
}
