// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/modules/pixelshuffle.py

use super::module::Forward;
use crate::{Module, functional};
use torch2rust_aten::Tensor;
use torch2rust_c10::Result;

#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct PixelShuffle {
    pub upscale_factor: i64,
}

impl PixelShuffle {
    pub fn new(upscale_factor: i64) -> Self {
        Self { upscale_factor }
    }
    fn extra_repr(&self) -> String {
        format!("upscale_factor={}", self.upscale_factor)
    }
}

impl Forward<&Tensor> for PixelShuffle {
    type Output = Tensor;
    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        functional::try_pixel_shuffle(input, self.upscale_factor)
    }
}

#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct PixelUnshuffle {
    pub downscale_factor: i64,
}

impl PixelUnshuffle {
    pub fn new(downscale_factor: i64) -> Self {
        Self { downscale_factor }
    }
    fn extra_repr(&self) -> String {
        format!("downscale_factor={}", self.downscale_factor)
    }
}

impl Forward<&Tensor> for PixelUnshuffle {
    type Output = Tensor;
    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        functional::try_pixel_unshuffle(input, self.downscale_factor)
    }
}
