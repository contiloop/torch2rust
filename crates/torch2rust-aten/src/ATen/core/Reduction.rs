// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/core/Reduction.h

//! What a loss does with the losses of the elements. Operators take it as an integer.

use std::str::FromStr;
use torch2rust_c10::{Error, Result, torch_error};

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

impl Reduction {
    /// The name in Python.
    pub fn name(self) -> &'static str {
        match self {
            Reduction::None => "none",
            Reduction::Mean => "mean",
            Reduction::Sum => "sum",
        }
    }
}

impl FromStr for Reduction {
    type Err = Error;

    fn from_str(name: &str) -> Result<Reduction> {
        if name == "elementwise_mean" {
            torch2rust_c10::torch_warn!(
                "reduction='elementwise_mean' is deprecated. Please use reduction='mean' instead."
            );
            return Ok(Reduction::Mean);
        }
        const ALL: [Reduction; 3] = [Reduction::None, Reduction::Mean, Reduction::Sum];
        let known = ALL.into_iter().find(|reduction| reduction.name() == name);
        known.ok_or_else(|| torch_error!(Value, "{name} is not a valid value for reduction"))
    }
}
