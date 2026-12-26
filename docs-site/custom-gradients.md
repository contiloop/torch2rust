# Define a gradient

In Python, call a subclass of `Function` through `apply`. Save tensors with
`save_for_backward` so the engine checks for in-place changes. Use `save_for_forward` for the JVP.

```python
import torch2rust as torch

class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)
        return x * x

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return 2 * x * grad

    @staticmethod
    def jvp(ctx, tangent):
        x, = ctx.saved_tensors
        return 2 * x * tangent

x = torch.tensor([3.0], requires_grad=True)
Square.apply(x).sum().backward()
```

In Rust, each application owns its function instance. Use fields for non-tensor arguments.
Each slot in the input and gradient lists corresponds to one argument. A missing tensor is `None`.

```rust
use std::sync::Arc;
use torch2rust::{Result, Tensor};
use torch2rust::autograd::{apply, Function, FunctionCtx};

type Slots = Vec<Option<Tensor>>;
struct Square;

impl Function for Square {
    fn forward(&self, ctx: &mut FunctionCtx, inputs: &Slots) -> Result<Slots> {
        let x = inputs[0].as_ref().unwrap();
        ctx.save_for_backward(vec![Some(x.shallow_clone())]);
        Ok(vec![Some(x.try_mul(x)?)])
    }
    fn backward(&self, ctx: &FunctionCtx, grads: Slots) -> Result<Slots> {
        let x = ctx.saved_tensors()[0].as_ref().unwrap();
        let grad = grads[0].as_ref().unwrap();
        Ok(vec![Some(grad.try_mul(x)?.try_mul_scalar(2)?)])
    }
}

let x = Tensor::from_slice(&[3.0f32], [1]).requires_grad_();
let result = apply(Arc::new(Square), vec![Some(x.shallow_clone())]);
result[0].as_ref().unwrap().sum().backward();
```
