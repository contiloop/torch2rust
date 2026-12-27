// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/nn/modules/distance.py
//   merged  torch/csrc/api/include/torch/nn/modules/distance.h
//   merged  torch/csrc/api/include/torch/nn/options/distance.h
//   merged  torch/csrc/api/src/nn/modules/distance.cpp

use crate::{Forward, Module, functional};
use torch2rust_aten::Tensor;
use torch2rust_c10::Result;

#[derive(Debug, Module)]
pub struct PairwiseDistance {
    pub norm: f64,
    pub eps: f64,
    pub keepdim: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct PairwiseDistanceOpts {
    pub p: f64,
    pub eps: f64,
    pub keepdim: bool,
}

impl Default for PairwiseDistanceOpts {
    fn default() -> Self {
        Self { p: 2., eps: 1e-6, keepdim: false }
    }
}

#[derive(Debug, Module)]
pub struct CosineSimilarity {
    pub dim: i64,
    pub eps: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CosineSimilarityOpts {
    pub dim: i64,
    pub eps: f64,
}

impl Default for CosineSimilarityOpts {
    fn default() -> Self {
        Self { dim: 1, eps: 1e-8 }
    }
}

macro_rules! distance {
    ($name:ident, $opts:ident, $function:ident, $($attr:ident => $arg:ident),+) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }

            pub fn new_opts(opts: $opts) -> Self {
                Self { $($attr: opts.$arg),+ }
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new_opts($opts::default())
            }
        }

        impl Forward<(&Tensor, &Tensor)> for $name {
            type Output = Tensor;
            fn try_forward(&self, (x1, x2): (&Tensor, &Tensor)) -> Result<Tensor> {
                functional::$function(x1, x2, $opts { $($arg: self.$attr),+ })
            }
        }
    };
}
distance!(PairwiseDistance, PairwiseDistanceOpts, try_pairwise_distance_opts, norm => p, eps => eps, keepdim => keepdim);
distance!(CosineSimilarity, CosineSimilarityOpts, try_cosine_similarity_opts, dim => dim, eps => eps);
