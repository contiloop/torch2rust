# Getting started in Rust

torch2rust needs Rust 1.95 or later. A program depends on one crate:

```sh
cargo add torch2rust
```

Compile with `--release` or with `opt-level = 3`. The kernels are very slow without optimization.

## A first training

With `use torch2rust as torch;`, everything is where Python has it:

```rust
use torch2rust as torch;

use torch::nn::{self, Forward, Module, functional as F};
use torch::optim::{Adam, AdamOpts};
use torch::{Result, Tensor};

#[derive(Module)]
struct Net {
    hidden: nn::Linear,
    output: nn::Linear,
}

impl Forward<&Tensor> for Net {
    type Output = Tensor;

    fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
        self.output.try_forward(&self.hidden.try_forward(x)?.try_relu()?)
    }
}

fn main() {
    // Whether a point is inside of a circle.
    torch::manual_seed(0);
    let points = torch::rand([1000, 2]) * 2.0 - 1.0;
    let labels = points.square().sum_dim_intlist(1).lt_scalar(0.5).to(torch::int64);

    let model = Net { hidden: nn::Linear::new(2, 16), output: nn::Linear::new(16, 2) };
    let mut optimizer = Adam::new(model.parameters(), AdamOpts { lr: 0.01, ..Default::default() });
    for _ in 0..300 {
        optimizer.zero_grad();
        let loss = F::cross_entropy(&model.forward(&points), &labels);
        loss.backward();
        optimizer.step();
    }

    let _guard = torch::no_grad();
    let opts = torch::ArgmaxOpts { dim: Some(1), ..Default::default() };
    let correct = model.forward(&points).argmax_opts(opts).eq(&labels);
    let correct = correct.to(torch::float32).mean().item().to_double();
    assert!(correct > 0.95);
}
```

`#[derive(Module)]` finds the parameters in the fields, so `model.parameters()`, `model.state_dict()` and
`model.to(device)` work as in Python.

## Names

Rust has no overloading and no optional arguments, so a function of Python can have several names here:

| in Python | in Rust |
| --- | --- |
| `torch.randn(2, 3)` | `torch::randn([2, 3])` |
| `torch.randn(2, 3, dtype=torch.float64)` | `torch::randn_opts([2, 3], RandnOpts { dtype: Some(torch::float64), ..Default::default() })` |
| `x.sum()` | `x.sum()` |
| `x.sum(1)` | `x.sum_dim_intlist(1)` |
| `x + 1`, `x @ y` | `&x + 1.0`, `x.matmul(&y)` |
| `x < 0.5` | `x.lt_scalar(0.5)` |
| `x[0, 1:]` | `x.i((0, 1..))` |
| `x.item()` | `x.item().to_double()` |

The part after the name, as in `sum_dim_intlist`, is what PyTorch's `native_functions.yaml` calls that form. The
[documentation of the crate](https://docs.rs/torch2rust) explains the rules.

## Errors

A function panics with the message of PyTorch. The one with `try_` in front of its name returns the error:

```rust
use torch2rust as torch;

let error = torch::ones([2, 3]).try_matmul(&torch::ones([2, 3])).unwrap_err();
assert_eq!(error.kind(), torch::ErrorKind::Runtime);
assert_eq!(error.message(), "mat1 and mat2 shapes cannot be multiplied (2x3 and 2x3)");
```

## Examples

[`examples/rust`](https://github.com/contiloop/torch2rust/tree/main/examples/rust) has complete programs. `mnist_mlp`
and `mnist_cnn` read digits, and `char_gpt` learns to write like Shakespeare. In the repository:

```sh
cargo xtask data
cargo run --release -p mnist_mlp
```

## Warnings

The default handler writes `UserWarning: message` or `DeprecationWarning: message` to standard error.
To collect warnings on one thread, install a callback and restore the previous one when done.

```rust
use std::sync::{Arc, Mutex};
use torch2rust as torch;

let messages = Arc::new(Mutex::new(Vec::new()));
let collected = messages.clone();
let previous = torch::set_thread_warning_handler(Some(Arc::new(move |warning| {
    collected.lock().unwrap().push(warning.message.clone());
})));
let _ = torch::nn::functional::softmax(&torch::ones([2]), None);
torch::set_thread_warning_handler(previous);
assert_eq!(messages.lock().unwrap().len(), 1);
```

Use `set_warning_handler` for the whole process. A thread override takes precedence. Callbacks must be
`Send + Sync` and can call operators. A warning marked once appears once per process unless you call
`set_warn_always(true)`. Use `is_warn_always_enabled()` to read the current setting.
