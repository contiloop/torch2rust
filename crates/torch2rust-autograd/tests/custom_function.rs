// SPDX-License-Identifier: BSD-3-Clause

use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_autograd::{
    VariableList,
    custom_function::{Function, FunctionCtx, apply},
    grad,
};
use torch2rust_c10::Result;

struct Square;
impl Function for Square {
    fn forward(&self, ctx: &mut FunctionCtx, xs: &VariableList) -> Result<VariableList> {
        let x = xs[0].as_ref().unwrap();
        ctx.save_for_backward(vec![Some(x.shallow_clone())]);
        Ok(vec![Some(x.try_mul(x)?)])
    }
    fn backward(&self, ctx: &FunctionCtx, grads: VariableList) -> Result<VariableList> {
        let x = ctx.saved_tensors()[0].as_ref().unwrap();
        let g = grads[0].as_ref().unwrap();
        Ok(vec![Some(g.try_mul(x)?.try_mul_scalar(2)?)])
    }
}
#[test]
fn custom_backward_matches_native() {
    torch2rust_cpu::register();
    torch2rust_autograd::register();
    let x = Tensor::from_slice(&[1.5f64, -0.7], [2]).requires_grad_();
    let y = apply(Arc::new(Square), vec![Some(x.shallow_clone())]).remove(0).unwrap();
    let derivative = |t: Tensor| grad(&[t.sum()], std::slice::from_ref(&x))[0].to_vec::<f64>();
    assert_eq!(derivative(y), derivative(x.square()));
}
