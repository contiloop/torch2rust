// SPDX-License-Identifier: BSD-3-Clause

pub fn _to_copy_backward(grad: &Tensor, self_options: TensorOptions) -> Result<Tensor> {
    to_options(grad, self_options)
}
