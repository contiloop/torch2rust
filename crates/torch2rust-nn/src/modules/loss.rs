// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/loss.py (missing: size_average, reduce)
//   merged  torch/csrc/api/include/torch/nn/modules/loss.h
//   merged  torch/csrc/api/include/torch/nn/options/loss.h
//   merged  torch/csrc/api/src/nn/modules/loss.cpp

//! Losses as modules. Their inputs are the predictions, targets and optional third tensor.

use super::module::Forward;
use crate::{Buffer, Module, functional};
use torch2rust_aten::{Reduction, Tensor};
use torch2rust_c10::Result;

/// Defines a loss whose fields other than the buffers are its settings.
macro_rules! losses {
    (@tensor $arg:ident) => { &Tensor };
    ($(
        $(#[$doc:meta])*
        $name:ident, $opts:ident {
            buffers { $($(#[$buffer_doc:meta])* $buffer:ident),* }
            settings { $($(#[$setting_doc:meta])* $setting:ident: $ty:ty = $default:expr),* }
        }
        |$self:ident, $input:ident, $target:ident $(, $third:ident)*| $body:expr;
    )*) => { $(
        $(#[$doc])*
        #[derive(Debug, Module)]
        pub struct $name {
            $(pub $buffer: Option<Buffer>,)*
            $(pub $setting: $ty,)*
        }

        #[doc = concat!("Optional arguments of [`", stringify!($name), "::new`].")]
        #[derive(Debug, Clone)]
        pub struct $opts {
            $($(#[$buffer_doc])* pub $buffer: Option<Tensor>,)*
            $($(#[$setting_doc])* pub $setting: $ty,)*
        }

        impl Default for $opts {
            fn default() -> $opts {
                $opts { $($buffer: None,)* $($setting: $default,)* }
            }
        }

        impl $name {
            pub fn new() -> $name {
                $name::default()
            }

            pub fn new_opts(opts: $opts) -> $name {
                $name { $($buffer: opts.$buffer.map(Buffer::new),)* $($setting: opts.$setting,)* }
            }
        }

        impl Default for $name {
            fn default() -> $name {
                $name::new_opts($opts::default())
            }
        }

        impl Forward<(&Tensor, &Tensor $(, losses!(@tensor $third))*)> for $name {
            type Output = Tensor;

            fn try_forward(&$self, ($input, $target $(, $third)*): (&Tensor, &Tensor $(, losses!(@tensor $third))*)) -> Result<Tensor> {
                $body
            }
        }
    )* };
}

losses! {
    /// The mean of `|input - target|`.
    L1Loss, L1LossOpts {
        buffers {}
        settings {
            /// What to return for the losses of the elements.
            reduction: Reduction = Reduction::Mean
        }
    }
    |self, input, target| {
        let opts = functional::LossOpts { reduction: self.reduction, weight: None };
        functional::try_l1_loss_opts(input, target, opts)
    };

    /// The mean of `(input - target)^2`.
    MSELoss, MSELossOpts {
        buffers {}
        settings {
            /// What to return for the losses of the elements.
            reduction: Reduction = Reduction::Mean
        }
    }
    |self, input, target| {
        let opts = functional::LossOpts { reduction: self.reduction, weight: None };
        functional::try_mse_loss_opts(input, target, opts)
    };

    /// The negative logarithm of the probability of the right class. The input has the logarithms of
    /// the probabilities, such as [`crate::LogSoftmax`] computes them.
    NLLLoss, NLLLossOpts {
        buffers {
            /// How much each class counts.
            weight
        }
        settings {
            /// Targets with this number do not count.
            ignore_index: i64 = -100,
            /// What to return for the losses of the samples.
            reduction: Reduction = Reduction::Mean
        }
    }
    |self, input, target| {
        let weight = self.weight.as_ref().map(Buffer::get);
        let opts = functional::NllLossOpts {
            weight: weight.as_ref(),
            ignore_index: self.ignore_index,
            reduction: self.reduction,
        };
        functional::try_nll_loss_opts(input, target, opts)
    };

    /// The cross entropy between the classes that the input predicts and the target. The input has a
    /// number for each class, whose exponentials are in proportion to the probabilities. The target has
    /// the numbers of the right classes, or a probability for each class.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// use torch2rust_aten::{Tensor, functions::randn};
    /// use torch2rust_nn::{CrossEntropyLoss, CrossEntropyLossOpts, Forward};
    ///
    /// let (output, target) = (randn([3, 5]), Tensor::from_slice(&[1i64, 0, 4], [3]));
    /// let loss = CrossEntropyLoss::new().forward((&output, &target));
    /// assert_eq!(loss.dim(), 0);
    ///
    /// let opts = CrossEntropyLossOpts { label_smoothing: 0.1, ..Default::default() };
    /// let smooth = CrossEntropyLoss::new_opts(opts).forward((&output, &target));
    /// ```
    CrossEntropyLoss, CrossEntropyLossOpts {
        buffers {
            /// How much each class counts.
            weight
        }
        settings {
            /// Targets with this number do not count.
            ignore_index: i64 = -100,
            /// What to return for the losses of the samples.
            reduction: Reduction = Reduction::Mean,
            /// The part of the probability that is spread over all classes.
            label_smoothing: f64 = 0.0
        }
    }
    |self, input, target| {
        let weight = self.weight.as_ref().map(Buffer::get);
        let opts = functional::CrossEntropyOpts {
            weight: weight.as_ref(),
            ignore_index: self.ignore_index,
            reduction: self.reduction,
            label_smoothing: self.label_smoothing,
        };
        functional::try_cross_entropy_opts(input, target, opts)
    };

    /// The cross entropy of a decision between two classes. The target is the probability of the first
    /// one, and the sigmoid of the input is the probability that the model gives it.
    BCEWithLogitsLoss, BCEWithLogitsLossOpts {
        buffers {
            /// How much each element counts.
            weight,
            /// How much more a target of 1 counts than one of 0.
            pos_weight
        }
        settings {
            /// What to return for the losses of the elements.
            reduction: Reduction = Reduction::Mean
        }
    }
    |self, input, target| {
        let weight = self.weight.as_ref().map(Buffer::get);
        let pos_weight = self.pos_weight.as_ref().map(Buffer::get);
        let opts = functional::BinaryCrossEntropyWithLogitsOpts {
            weight: weight.as_ref(),
            pos_weight: pos_weight.as_ref(),
            reduction: self.reduction,
        };
        functional::try_binary_cross_entropy_with_logits_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::binary_cross_entropy`].
    BCELoss, BCELossOpts {
        buffers {weight}
        settings {  reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let weight = self.weight.as_ref().map(Buffer::get);
        let opts = functional::LossOpts {
            weight: weight.as_ref(),
            reduction: self.reduction,
        };
        functional::try_binary_cross_entropy_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::multilabel_soft_margin_loss`].
    MultiLabelSoftMarginLoss, MultiLabelSoftMarginLossOpts {
        buffers {weight}
        settings {  reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let weight = self.weight.as_ref().map(Buffer::get);
        let opts = functional::LossOpts {
            weight: weight.as_ref(),
            reduction: self.reduction,
        };
        functional::try_multilabel_soft_margin_loss_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::huber_loss`].
    HuberLoss, HuberLossOpts {
        buffers {}
        settings { delta: f64 = 1.0, reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let opts = functional::HuberLossOpts {
            weight: None,
            delta: self.delta,
            reduction: self.reduction,
        };
        functional::try_huber_loss_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::smooth_l1_loss`].
    SmoothL1Loss, SmoothL1LossOpts {
        buffers {}
        settings { beta: f64 = 1.0, reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let opts = functional::SmoothL1LossOpts {
            beta: self.beta,
            reduction: self.reduction,
        };
        functional::try_smooth_l1_loss_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::soft_margin_loss`].
    SoftMarginLoss, SoftMarginLossOpts {
        buffers {}
        settings {  reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let opts = functional::SoftMarginLossOpts {
            reduction: self.reduction,
        };
        functional::try_soft_margin_loss_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::hinge_embedding_loss`].
    HingeEmbeddingLoss, HingeEmbeddingLossOpts {
        buffers {}
        settings { margin: f64 = 1.0, reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let opts = functional::HingeEmbeddingLossOpts {
            margin: self.margin,
            reduction: self.reduction,
        };
        functional::try_hinge_embedding_loss_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::poisson_nll_loss`].
    PoissonNLLLoss, PoissonNLLLossOpts {
        buffers {}
        settings { log_input: bool = true, full: bool = false, eps: f64 = 1e-8, reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let opts = functional::PoissonNLLLossOpts {
            log_input: self.log_input,
            full: self.full,
            eps: self.eps,
            reduction: self.reduction,
        };
        functional::try_poisson_nll_loss_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::kl_div`].
    KLDivLoss, KLDivLossOpts {
        buffers {}
        settings { log_target: bool = false, reduction: String = "mean".to_owned() }
    }
    |self, input, target| {
        let opts = functional::KLDivLossOpts {
            log_target: self.log_target,
            reduction: self.reduction.clone(),
        };
        functional::try_kl_div_opts(input, target, opts)
    };
}

losses! {
    /// See [`functional::cosine_embedding_loss`].
    CosineEmbeddingLoss, CosineEmbeddingLossOpts {
        buffers {}
        settings { margin: f64 = 0.0, reduction: Reduction = Reduction::Mean }
    }
    |self, input1, input2, target| {
        let opts = CosineEmbeddingLossOpts {
            margin: self.margin,
            reduction: self.reduction,
        };
        functional::try_cosine_embedding_loss_opts(input1, input2, target, opts)
    };
}

losses! {
    /// See [`functional::margin_ranking_loss`].
    MarginRankingLoss, MarginRankingLossOpts {
        buffers {}
        settings { margin: f64 = 0.0, reduction: Reduction = Reduction::Mean }
    }
    |self, input1, input2, target| {
        let opts = MarginRankingLossOpts {
            margin: self.margin,
            reduction: self.reduction,
        };
        functional::try_margin_ranking_loss_opts(input1, input2, target, opts)
    };
}

losses! {
    /// See [`functional::triplet_margin_loss`].
    TripletMarginLoss, TripletMarginLossOpts {
        buffers {}
        settings { margin: f64 = 1.0, p: f64 = 2.0, eps: f64 = 1e-6, swap: bool = false, reduction: Reduction = Reduction::Mean }
    }
    |self, anchor, positive, negative| {
        let opts = TripletMarginLossOpts {
            margin: self.margin,
            p: self.p,
            eps: self.eps,
            swap: self.swap,
            reduction: self.reduction,
        };
        functional::try_triplet_margin_loss_opts(anchor, positive, negative, opts)
    };
}

losses! {
    /// See [`functional::gaussian_nll_loss`].
    GaussianNLLLoss, GaussianNLLLossOpts {
        buffers {}
        settings { full: bool = false, eps: f64 = 1e-6, reduction: Reduction = Reduction::Mean }
    }
    |self, input, target, var| {
        let opts = GaussianNLLLossOpts {
            full: self.full,
            eps: self.eps,
            reduction: self.reduction,
        };
        functional::try_gaussian_nll_loss_opts(input, target, var, opts)
    };
}

/// The two-dimensional spelling of NLLLoss accepts the same inputs and settings.
pub type NLLLoss2d = NLLLoss;
pub type NLLLoss2dOpts = NLLLossOpts;

losses! {
    /// See [`functional::multi_margin_loss`].
    MultiMarginLoss, MultiMarginLossOpts {
        buffers { weight }
        settings { p: i64 = 1, margin: f64 = 1.0, reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let opts = MultiMarginLossOpts {
            weight: self.weight.as_ref().map(Buffer::get),
            p: self.p,
            margin: self.margin,
            reduction: self.reduction,
        };
        functional::try_multi_margin_loss_opts(input, target, opts)
    };

    /// See [`functional::multilabel_margin_loss`].
    MultiLabelMarginLoss, MultiLabelMarginLossOpts {
        buffers {}
        settings { reduction: Reduction = Reduction::Mean }
    }
    |self, input, target| {
        let opts = MultiLabelMarginLossOpts { reduction: self.reduction };
        functional::try_multilabel_margin_loss_opts(input, target, opts)
    };
}

/// A distance between corresponding vectors in two tensors.
pub type DistanceFunction = fn(&Tensor, &Tensor) -> Result<Tensor>;

#[derive(Debug, Clone, Copy)]
pub struct TripletMarginWithDistanceLossOpts {
    pub distance_function: Option<DistanceFunction>,
    pub margin: f64,
    pub swap: bool,
    pub reduction: Reduction,
}

impl Default for TripletMarginWithDistanceLossOpts {
    fn default() -> Self {
        let opts = TripletMarginLossOpts::default();
        Self {
            distance_function: None,
            margin: opts.margin,
            swap: opts.swap,
            reduction: opts.reduction,
        }
    }
}

#[derive(Debug, Module)]
pub struct TripletMarginWithDistanceLoss {
    pub distance_function: Option<crate::PairwiseDistance>,
    #[module(skip)]
    pub custom_distance: Option<DistanceFunction>,
    pub margin: f64,
    pub swap: bool,
    pub reduction: Reduction,
}

impl Default for TripletMarginWithDistanceLoss {
    fn default() -> Self {
        Self::new_opts(Default::default())
    }
}

impl TripletMarginWithDistanceLoss {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn new_opts(opts: TripletMarginWithDistanceLossOpts) -> Self {
        Self {
            distance_function: opts.distance_function.is_none().then(crate::PairwiseDistance::new),
            custom_distance: opts.distance_function,
            margin: opts.margin,
            swap: opts.swap,
            reduction: opts.reduction,
        }
    }
}

impl Forward<(&Tensor, &Tensor, &Tensor)> for TripletMarginWithDistanceLoss {
    type Output = Tensor;
    fn try_forward(&self, (a, p, n): (&Tensor, &Tensor, &Tensor)) -> Result<Tensor> {
        if let Some(d) = &self.distance_function {
            let opts = TripletMarginLossOpts {
                margin: self.margin,
                swap: self.swap,
                reduction: self.reduction,
                p: d.norm,
                eps: d.eps,
            };
            return functional::try_triplet_margin_loss_opts(a, p, n, opts);
        }
        let opts = TripletMarginWithDistanceLossOpts {
            distance_function: self.custom_distance,
            margin: self.margin,
            swap: self.swap,
            reduction: self.reduction,
        };
        functional::try_triplet_margin_with_distance_loss_opts(a, p, n, opts)
    }
}

losses! {
    /// Connectionist temporal classification for unsegmented sequences.
    CTCLoss, CTCLossOpts {
        buffers {}
        settings { blank: i64 = 0, reduction: Reduction = Reduction::Mean, zero_infinity: bool = false }
    }
    |self, log_probs, targets, input_lengths, target_lengths| {
        let opts = CTCLossOpts {
            blank: self.blank,
            reduction: self.reduction,
            zero_infinity: self.zero_infinity,
        };
        functional::try_ctc_loss_opts(log_probs, targets, input_lengths, target_lengths, opts)
    };
}
