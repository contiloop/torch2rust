// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/modules/adaptive.py

//! Adaptive softmax for a large vocabulary ordered by decreasing frequency.

use crate::functional::adaptive::Projections;
use crate::{Forward, Linear, LinearOpts, Module, ModuleList, Sequential};
use torch2rust_aten::Tensor;
use torch2rust_c10::{Device, Error, Result, ScalarType, torch_check_value, torch_error};

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveLogSoftmaxWithLossOpts {
    pub div_value: f64,
    pub head_bias: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for AdaptiveLogSoftmaxWithLossOpts {
    fn default() -> Self {
        Self { div_value: 4., head_bias: false, device: None, dtype: None }
    }
}

/// Log probabilities of the targets and their mean negative log likelihood.
#[derive(Debug)]
pub struct ASMOutput {
    pub output: Tensor,
    pub loss: Tensor,
}

#[derive(Module)]
pub struct AdaptiveLogSoftmaxWithLoss {
    pub in_features: i64,
    pub n_classes: i64,
    pub cutoffs: Vec<i64>,
    pub div_value: f64,
    pub head_bias: bool,
    pub shortlist_size: i64,
    pub n_clusters: i64,
    pub head_size: i64,
    pub head: Linear,
    pub tail: ModuleList<Sequential>,
}

#[doc(hidden)]
pub const INVALID_CUTOFFS: &str = "cutoffs should be a sequence of unique, positive integers sorted in an increasing order, where each value is between 1 and n_classes-1";

/// Both front ends build the same projections, in the order the generator draws weights.
#[doc(hidden)]
pub fn dimensions(
    in_features: i64,
    n_classes: i64,
    cutoffs: &[i64],
    div_value: f64,
) -> Result<(i64, Vec<(i64, i64)>)> {
    torch_check_value!(!cutoffs.is_empty(), "cutoffs should be a sequence of length larger than 0");
    torch_check_value!(
        cutoffs[0] > 0
            && cutoffs.iter().all(|&c| c < n_classes)
            && cutoffs.windows(2).all(|w| w[0] < w[1]),
        "{INVALID_CUTOFFS}"
    );
    let head = cutoffs[0]
        .checked_add(cutoffs.len() as i64)
        .ok_or_else(|| torch_error!(Runtime, "head size overflow"))?;
    let mut tail = Vec::new();
    for (i, &start) in cutoffs.iter().enumerate() {
        let divisor = div_value.powf((i + 1) as f64);
        torch_check_value!(divisor != 0. && !divisor.is_nan(), "invalid div_value");
        let hidden = (in_features as f64 / divisor).floor() as i64;
        tail.push((hidden, cutoffs.get(i + 1).copied().unwrap_or(n_classes) - start));
    }
    Ok((head, tail))
}

impl AdaptiveLogSoftmaxWithLoss {
    #[track_caller]
    pub fn new(in_features: i64, n_classes: i64, cutoffs: impl AsRef<[i64]>) -> Self {
        Self::try_new(in_features, n_classes, cutoffs).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_new(in_features: i64, n_classes: i64, cutoffs: impl AsRef<[i64]>) -> Result<Self> {
        Self::try_new_opts(in_features, n_classes, cutoffs, Default::default())
    }
    #[track_caller]
    pub fn new_opts(
        in_features: i64,
        n_classes: i64,
        cutoffs: impl AsRef<[i64]>,
        opts: AdaptiveLogSoftmaxWithLossOpts,
    ) -> Self {
        Self::try_new_opts(in_features, n_classes, cutoffs, opts).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_new_opts(
        in_features: i64,
        n_classes: i64,
        cutoffs: impl AsRef<[i64]>,
        opts: AdaptiveLogSoftmaxWithLossOpts,
    ) -> Result<Self> {
        let AdaptiveLogSoftmaxWithLossOpts { div_value, head_bias, device, dtype } = opts;
        let mut cutoffs = cutoffs.as_ref().to_vec();
        let (head_size, sizes) = dimensions(in_features, n_classes, &cutoffs, div_value)?;
        let n_clusters = cutoffs.len() as i64;
        let shortlist_size = cutoffs[0];
        cutoffs.push(n_classes);
        let linear = |m, n, bias| Linear::try_new_opts(m, n, LinearOpts { bias, device, dtype });
        let head = linear(in_features, head_size, head_bias)?;
        let mut tail = Vec::new();
        for (hidden, out) in sizes {
            tail.push(Sequential::try_new((
                linear(in_features, hidden, false)?,
                linear(hidden, out, false)?,
            ))?);
        }
        Ok(Self {
            in_features,
            n_classes,
            cutoffs,
            div_value,
            head_bias,
            shortlist_size,
            n_clusters,
            head_size,
            head,
            tail,
        })
    }
    #[track_caller]
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_reset_parameters(&self) -> Result<()> {
        self.head.try_reset_parameters()?;
        for projection in &self.tail {
            for layer in projection.iter() {
                layer
                    .as_ref()
                    .downcast_ref::<Linear>()
                    .ok_or_else(|| torch_error!(Runtime, "Expected a linear projection"))?
                    .try_reset_parameters()?;
            }
        }
        Ok(())
    }
    #[track_caller]
    pub fn log_prob(&self, input: &Tensor) -> Tensor {
        self.try_log_prob(input).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_log_prob(&self, input: &Tensor) -> Result<Tensor> {
        self.full(input, &self.head.try_forward(input)?, self.shortlist_size, self.tail.len())
    }
    #[track_caller]
    pub fn predict(&self, input: &Tensor) -> Tensor {
        self.try_predict(input).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_predict(&self, input: &Tensor) -> Result<Tensor> {
        self.predictions(input, self.shortlist_size, self.tail.len())
    }
}

impl Projections for AdaptiveLogSoftmaxWithLoss {
    type Error = Error;
    fn run<T: Send>(&self, f: impl FnOnce() -> Result<T> + Send) -> Result<T> {
        f()
    }
    fn head(&self, x: &Tensor) -> Result<Tensor> {
        self.head.try_forward(x)
    }
    fn tail(&self, i: usize, x: &Tensor) -> Result<Tensor> {
        self.tail
            .get(i)
            .ok_or_else(|| torch_error!(Index, "missing tail projection"))?
            .try_forward(x)
    }
}

impl Forward<(&Tensor, &Tensor)> for AdaptiveLogSoftmaxWithLoss {
    type Output = ASMOutput;
    fn try_forward(&self, (input, target): (&Tensor, &Tensor)) -> Result<ASMOutput> {
        self.classify(input, target, &self.cutoffs)
    }
}
