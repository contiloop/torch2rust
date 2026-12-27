// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/modules/channelshuffle.py

use super::module::Forward;
use crate::{Module, functional};
use torch2rust_aten::Tensor;
use torch2rust_c10::Result;

#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct ChannelShuffle {
    pub groups: i64,
}

impl ChannelShuffle {
    pub fn new(groups: i64) -> Self {
        Self { groups }
    }
    fn extra_repr(&self) -> String {
        format!("groups={}", self.groups)
    }
}

impl Forward<&Tensor> for ChannelShuffle {
    type Output = Tensor;
    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        functional::try_channel_shuffle(input, self.groups)
    }
}
