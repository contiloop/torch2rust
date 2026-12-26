// SPDX-License-Identifier: BSD-3-Clause

//! GPU-only temporaries for kernels whose entire calculation uses float32.
//! Prepare them before locking operands. Copy back only after successful dispatch,
//! preserving the user's output strides, storage and aliases.

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType};

pub(super) fn input(tensor: &Tensor) -> Result<Tensor> {
    tensor.try_to(ScalarType::Float)
}

pub(super) fn optional(tensor: Option<&Tensor>) -> Result<Option<Tensor>> {
    tensor.map(input).transpose()
}

#[derive(Default)]
pub(super) struct Outputs<'a>(Vec<(&'a Tensor, Tensor)>);

impl<'a> Outputs<'a> {
    pub fn output(&mut self, dest: &'a Tensor) -> Result<Tensor> {
        let temp = ops::empty_like::call(dest, Some(ScalarType::Float), None, None, None, None)?;
        self.0.push((dest, temp.shallow_clone()));
        Ok(temp)
    }

    pub fn optional(&mut self, dest: Option<&'a Tensor>) -> Result<Option<Tensor>> {
        dest.map(|t| self.output(t)).transpose()
    }

    pub fn updated(&mut self, dest: Option<&'a Tensor>) -> Result<Option<Tensor>> {
        let temp = optional(dest)?;
        if let (Some(dest), Some(temp)) = (dest, &temp) {
            self.0.push((dest, temp.shallow_clone()));
        }
        Ok(temp)
    }

    pub fn finish(self) -> Result<()> {
        for (dest, temp) in self.0 {
            ops::copy_::call(dest, &temp, false)?;
        }
        Ok(())
    }
}
