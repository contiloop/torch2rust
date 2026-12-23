// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Onehot.cpp

//! Classes as vectors with a one at the place of the class.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, Scalar, ScalarType, torch_check};

pub fn one_hot(self_: &Tensor, num_classes: i64) -> Result<Tensor> {
    torch_check!(
        self_.dtype() == ScalarType::Long,
        "one_hot is only applicable to index tensor of type LongTensor."
    );
    let mut shape = self_.sizes();
    let (dtype, device) = (Some(ScalarType::Long), Some(self_.device()));
    if self_.numel() == 0 {
        torch_check!(num_classes > 0, "Can not infer total number of classes from empty tensor.");
        shape.push(num_classes);
        return ops::empty::call(&shape, dtype, None, device, None, None);
    }
    let largest = || ops::item::call(&ops::max::call(self_)?)?.to::<i64>();
    // Reading elements makes a GPU wait, so only the CPU checks them.
    if self_.is_cpu() {
        let smallest: i64 = ops::item::call(&ops::min::call(self_)?)?.to()?;
        torch_check!(smallest >= 0, "Class values must be non-negative.");
    }
    let num_classes = if num_classes == -1 {
        largest()? + 1
    } else {
        torch_check!(num_classes >= 1, "num_classes should be positive");
        torch_check!(
            !self_.is_cpu() || num_classes > largest()?,
            "Class values must be smaller than num_classes."
        );
        num_classes
    };
    shape.push(num_classes);
    let result = ops::zeros::call(&shape, dtype, None, device, None)?;
    let index = ops::unsqueeze::call(self_, -1)?;
    ops::scatter__value::call(&result, -1, &index, Scalar::Long(1))
}
