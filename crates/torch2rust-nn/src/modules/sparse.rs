// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/sparse.py (missing: sparse gradients)
//   merged  torch/csrc/api/include/torch/nn/modules/embedding.h
//   merged  torch/csrc/api/include/torch/nn/options/embedding.h
//   merged  torch/csrc/api/src/nn/modules/embedding.cpp
//   merged  torch/csrc/api/src/nn/options/embedding.cpp

//! Tables of vectors.

pub use super::embedding_bag::{EmbeddingBag, EmbeddingBagFromPretrainedOpts, EmbeddingBagOpts};
use super::module::Forward;
use super::python_float;
use crate::{Module, Parameter, ParameterOpts, functional, init};
use std::borrow::Borrow;
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Device, Result, ScalarType, torch_check_with};

/// A table with a learned vector for each number, such as one for each word of a language.
///
/// The input has integers from 0 to `num_embeddings - 1`. The output has a vector in the place of each.
/// The vectors are drawn from the normal distribution.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::Tensor;
/// use torch2rust_nn::{Embedding, EmbeddingOpts, Forward};
///
/// let words = Tensor::from_slice(&[1i64, 2, 4, 5, 4, 3, 2, 9], [2, 4]);
/// let embedding = Embedding::new(10, 3);
/// assert_eq!(embedding.forward(&words).shape()[..], [2, 4, 3]);
///
/// // Number 0 stands for no word. Its vector is zero and stays that way.
/// let opts = EmbeddingOpts { padding_idx: Some(0), ..Default::default() };
/// let embedding = Embedding::new_opts(10, 3, opts);
/// assert_eq!(embedding.weight.select(0, 0).to_vec::<f32>(), [0.0; 3]);
/// ```
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Embedding {
    pub num_embeddings: i64,
    pub embedding_dim: i64,
    /// The row for places without content, counted from the start.
    pub padding_idx: Option<i64>,
    pub max_norm: Option<f64>,
    pub norm_type: f64,
    pub scale_grad_by_freq: bool,
    /// Has the shape `(num_embeddings, embedding_dim)`.
    pub weight: Parameter,
}

/// Optional arguments of [`Embedding::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbeddingOpts {
    /// The row for places without content. It is zero at first and gets no gradient. A negative number
    /// counts from the end.
    pub padding_idx: Option<i64>,
    /// Shortens each vector that is used to this length, if it is longer.
    pub max_norm: Option<f64>,
    /// The `p` of the norm for `max_norm`.
    pub norm_type: f64,
    /// Divides the gradient of a vector by the number of times that the input has it.
    pub scale_grad_by_freq: bool,
    /// Not implemented, because there are no sparse tensors yet.
    pub sparse: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for EmbeddingOpts {
    fn default() -> EmbeddingOpts {
        EmbeddingOpts {
            padding_idx: None,
            max_norm: None,
            norm_type: 2.0,
            scale_grad_by_freq: false,
            sparse: false,
            device: None,
            dtype: None,
        }
    }
}

/// Optional arguments of [`Embedding::from_pretrained`]. Those of the same name as in [`EmbeddingOpts`]
/// mean the same.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbeddingFromPretrainedOpts {
    /// Keeps the vectors as they are.
    pub freeze: bool,
    /// The row for places without content. It gets no gradient, but it is not set to zero.
    pub padding_idx: Option<i64>,
    pub max_norm: Option<f64>,
    pub norm_type: f64,
    pub scale_grad_by_freq: bool,
    pub sparse: bool,
}

impl Default for EmbeddingFromPretrainedOpts {
    fn default() -> EmbeddingFromPretrainedOpts {
        let EmbeddingOpts { padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse, .. } =
            EmbeddingOpts::default();
        EmbeddingFromPretrainedOpts {
            freeze: true,
            padding_idx,
            max_norm,
            norm_type,
            scale_grad_by_freq,
            sparse,
        }
    }
}

impl Embedding {
    #[track_caller]
    pub fn new(num_embeddings: i64, embedding_dim: i64) -> Embedding {
        Embedding::new_opts(num_embeddings, embedding_dim, EmbeddingOpts::default())
    }

    /// Like [`Embedding::new`], but returns the error.
    pub fn try_new(num_embeddings: i64, embedding_dim: i64) -> Result<Embedding> {
        Embedding::try_new_opts(num_embeddings, embedding_dim, EmbeddingOpts::default())
    }

    #[track_caller]
    pub fn new_opts(num_embeddings: i64, embedding_dim: i64, opts: EmbeddingOpts) -> Embedding {
        Embedding::try_new_opts(num_embeddings, embedding_dim, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Embedding::new_opts`], but returns the error.
    pub fn try_new_opts(
        num_embeddings: i64,
        embedding_dim: i64,
        opts: EmbeddingOpts,
    ) -> Result<Embedding> {
        let embedding = Embedding::try_uninit_opts(num_embeddings, embedding_dim, opts)?;
        embedding.try_reset_parameters()?;
        Ok(embedding)
    }

    /// A layer whose table has no values yet. [`Embedding::try_reset_parameters`] draws them.
    pub fn try_uninit_opts(
        num_embeddings: i64,
        embedding_dim: i64,
        opts: EmbeddingOpts,
    ) -> Result<Embedding> {
        let wrap = |padding_idx| functional::wrap_padding_idx(padding_idx, num_embeddings);
        let padding_idx = opts.padding_idx.map(wrap).transpose()?;
        functional::check_not_sparse(opts.sparse)?;
        let size = [num_embeddings, embedding_dim];
        let weight = ops::empty::call(&size, opts.dtype, None, opts.device, None, None)?;
        Ok(Embedding {
            num_embeddings,
            embedding_dim,
            padding_idx,
            max_norm: opts.max_norm,
            norm_type: opts.norm_type,
            scale_grad_by_freq: opts.scale_grad_by_freq,
            weight: Parameter::try_new(weight)?,
        })
    }

    /// An embedding with the rows of a matrix as its vectors. They are not learned further, unless the
    /// options say so. The embedding shares the memory of the matrix.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// use torch2rust_aten::Tensor;
    /// use torch2rust_nn::{Embedding, Forward};
    ///
    /// let weight = Tensor::from_slice(&[1f32, 2.3, 3.0, 4.0, 5.1, 6.3], [2, 3]);
    /// let embedding = Embedding::from_pretrained(weight);
    /// let output = embedding.forward(&Tensor::from_slice(&[1i64], [1]));
    /// assert_eq!(output.to_vec::<f32>(), [4.0, 5.1, 6.3]);
    /// ```
    #[track_caller]
    pub fn from_pretrained(embeddings: impl Borrow<Tensor>) -> Embedding {
        Embedding::from_pretrained_opts(embeddings, EmbeddingFromPretrainedOpts::default())
    }

    /// Like [`Embedding::from_pretrained`], but returns the error.
    pub fn try_from_pretrained(embeddings: impl Borrow<Tensor>) -> Result<Embedding> {
        Embedding::try_from_pretrained_opts(embeddings, EmbeddingFromPretrainedOpts::default())
    }

    /// [`Embedding::from_pretrained`] with optional arguments.
    #[track_caller]
    pub fn from_pretrained_opts(
        embeddings: impl Borrow<Tensor>,
        opts: EmbeddingFromPretrainedOpts,
    ) -> Embedding {
        Embedding::try_from_pretrained_opts(embeddings, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Embedding::from_pretrained_opts`], but returns the error.
    pub fn try_from_pretrained_opts(
        embeddings: impl Borrow<Tensor>,
        opts: EmbeddingFromPretrainedOpts,
    ) -> Result<Embedding> {
        let weight = embeddings.borrow();
        torch_check_with!(
            Assertion,
            weight.dim() == 2,
            "Embeddings parameter is expected to be 2-dimensional"
        );
        let (num_embeddings, embedding_dim) = (weight.try_size(0)?, weight.try_size(1)?);
        let wrap = |padding_idx| functional::wrap_padding_idx(padding_idx, num_embeddings);
        let padding_idx = opts.padding_idx.map(wrap).transpose()?;
        functional::check_not_sparse(opts.sparse)?;
        let parameter = ParameterOpts { requires_grad: !opts.freeze };
        Ok(Embedding {
            num_embeddings,
            embedding_dim,
            padding_idx,
            max_norm: opts.max_norm,
            norm_type: opts.norm_type,
            scale_grad_by_freq: opts.scale_grad_by_freq,
            weight: Parameter::try_new_opts(weight, parameter)?,
        })
    }

    /// Draws new vectors.
    #[track_caller]
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Embedding::reset_parameters`], but returns the error.
    pub fn try_reset_parameters(&self) -> Result<()> {
        init::try_normal_(&self.weight)?;
        let Some(padding_idx) = self.padding_idx else { return Ok(()) };
        let _guard = no_grad();
        ops::zero_::call(&ops::select::call(&self.weight, 0, padding_idx)?).map(|_| ())
    }

    fn extra_repr(&self) -> String {
        let mut text = format!("{}, {}", self.num_embeddings, self.embedding_dim);
        if let Some(padding_idx) = self.padding_idx {
            text += &format!(", padding_idx={padding_idx}");
        }
        if let Some(max_norm) = self.max_norm {
            text += &format!(", max_norm={}", python_float(max_norm));
        }
        if self.norm_type != 2.0 {
            text += &format!(", norm_type={}", python_float(self.norm_type));
        }
        if self.scale_grad_by_freq {
            text += ", scale_grad_by_freq=True";
        }
        text
    }
}

impl Forward<&Tensor> for Embedding {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = functional::EmbeddingOpts {
            padding_idx: self.padding_idx,
            max_norm: self.max_norm,
            norm_type: self.norm_type,
            scale_grad_by_freq: self.scale_grad_by_freq,
            sparse: false,
        };
        functional::try_embedding_opts(input, &self.weight, opts)
    }
}
