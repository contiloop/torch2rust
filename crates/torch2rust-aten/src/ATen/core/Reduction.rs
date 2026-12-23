// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/core/Reduction.h

//! What a loss does with the losses of the elements. Operators take it as an integer.

use torch2rust_c10::{Result, torch_error};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i64)]
pub enum Reduction {
    None = 0,
    #[default]
    Mean = 1,
    Sum = 2,
}

impl TryFrom<i64> for Reduction {
    type Error = torch2rust_c10::Error;

    fn try_from(value: i64) -> Result<Reduction> {
        match value {
            0 => Ok(Reduction::None),
            1 => Ok(Reduction::Mean),
            2 => Ok(Reduction::Sum),
            other => Err(torch_error!(Runtime, "Invalid reduction type encountered: {other}")),
        }
    }
}

impl From<Reduction> for i64 {
    fn from(reduction: Reduction) -> i64 {
        reduction as i64
    }
}
