// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/nn/modules/upsampling.py
//   merged  torch/csrc/api/include/torch/nn/modules/upsampling.h
//   merged  torch/csrc/api/include/torch/nn/options/upsampling.h
//   merged  torch/csrc/api/src/nn/modules/upsampling.cpp
//   merged  torch/csrc/api/src/nn/options/upsampling.cpp

//! Upsampling layers: `Upsample`, `UpsamplingNearest2d`, `UpsamplingBilinear2d`.

use super::module::Forward;
use super::python_float;
use crate::functional::{InterpolateMode, InterpolateOpts, InterpolateSize, ScaleFactor};
use crate::{Module, functional};
use torch2rust_aten::Tensor;
use torch2rust_c10::Result;

fn format_size(size: &Option<InterpolateSize>) -> String {
    match size {
        None => "None".to_owned(),
        Some(InterpolateSize::Single(v)) => v.to_string(),
        Some(InterpolateSize::Multiple(vs)) => {
            if vs.len() == 1 {
                format!("({},)", vs[0])
            } else {
                let parts: Vec<String> = vs.iter().map(ToString::to_string).collect();
                format!("({})", parts.join(", "))
            }
        }
    }
}

fn format_scale_factor(sf: &ScaleFactor) -> String {
    match sf {
        ScaleFactor::Single(v) => python_float(*v),
        ScaleFactor::Multiple(vs) => {
            if vs.len() == 1 {
                format!("({},)", python_float(vs[0]))
            } else {
                let parts: Vec<String> = vs.iter().map(|&v| python_float(v)).collect();
                format!("({})", parts.join(", "))
            }
        }
    }
}

/// Optional arguments of [`Upsample::new`].
#[derive(Debug, Clone, Default)]
pub struct UpsampleOpts {
    pub size: Option<InterpolateSize>,
    pub scale_factor: Option<ScaleFactor>,
    pub mode: InterpolateMode,
    pub align_corners: Option<bool>,
    pub recompute_scale_factor: Option<bool>,
}

// Python exposes the same mutable settings on all three layers.
macro_rules! upsampling_layer {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $name {
            #[module(skip)]
            pub size: Option<InterpolateSize>,
            #[module(skip)]
            pub scale_factor: Option<ScaleFactor>,
            #[module(skip)]
            pub mode: InterpolateMode,
            pub align_corners: Option<bool>,
            pub recompute_scale_factor: Option<bool>,
        }

        impl $name {
            fn extra_repr(&self) -> String {
                let head = match &self.scale_factor {
                    Some(sf) => format!("scale_factor={}", format_scale_factor(sf)),
                    None => format!("size={}", format_size(&self.size)),
                };
                format!("{head}, mode='{}'", self.mode.as_str())
            }
        }

        impl Forward<&Tensor> for $name {
            type Output = Tensor;

            fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
                functional::try_interpolate(
                    input,
                    InterpolateOpts {
                        size: self.size.clone(),
                        scale_factor: self.scale_factor.clone(),
                        mode: self.mode.clone(),
                        align_corners: self.align_corners,
                        recompute_scale_factor: self.recompute_scale_factor,
                        antialias: false,
                    },
                )
            }
        }
    };
}

upsampling_layer!(Upsample, "Resizes a multi-channel 1D, 2D or 3D signal.");
upsampling_layer!(UpsamplingNearest2d, "Applies nearest neighbor upsampling to a 2D image.");
upsampling_layer!(UpsamplingBilinear2d, "Applies bilinear upsampling with `align_corners=True`.");

impl Upsample {
    pub fn new(opts: UpsampleOpts) -> Upsample {
        Upsample {
            size: opts.size,
            scale_factor: normalize_scale(opts.scale_factor),
            mode: opts.mode,
            align_corners: opts.align_corners,
            recompute_scale_factor: opts.recompute_scale_factor,
        }
    }
}
macro_rules! fixed_mode {
    ($name:ident, $mode:ident, $align:expr) => {
        impl $name {
            pub fn new(size: Option<InterpolateSize>, scale_factor: Option<ScaleFactor>) -> Self {
                Self {
                    size,
                    scale_factor: normalize_scale(scale_factor),
                    mode: InterpolateMode::$mode,
                    align_corners: $align,
                    recompute_scale_factor: None,
                }
            }
        }
    };
}

fixed_mode!(UpsamplingNearest2d, Nearest, None);
fixed_mode!(UpsamplingBilinear2d, Bilinear, Some(true));

fn normalize_scale(scale: Option<ScaleFactor>) -> Option<ScaleFactor> {
    scale.filter(|value| !matches!(value, ScaleFactor::Single(0.0)))
}
