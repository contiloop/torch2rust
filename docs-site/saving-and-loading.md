# Saving and loading

torch2rust reads and writes two formats, and both exchange files with PyTorch:

| | `.pt` | safetensors |
| --- | --- | --- |
| Python | `torch.save`, `torch.load` | `torch.safetensors.save_file`, `load_file` |
| Rust | `torch::save`, `torch::load` | `torch::safetensors::save_file`, `load_file` |
| C | no | `t2r_safetensors_save_file`, `t2r_safetensors_load_file` |
| what it stores | tensors, numbers and texts in nested lists and dictionaries, such as the state of an optimizer | tensors with names |

```python
import torch2rust as torch

model = torch.nn.Linear(4, 2)
optimizer = torch.optim.Adam(model.parameters())

torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, "checkpoint.pt")
checkpoint = torch.load("checkpoint.pt")
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])

torch.safetensors.save_file(model.state_dict(), "model.safetensors")
print(sorted(torch.safetensors.load_file("model.safetensors")))  # ['bias', 'weight']
```

In Rust:

```rust
use torch2rust as torch;
use torch::nn::{Linear, Module};

let path = std::env::temp_dir().join("torch2rust-saving.pt");
let model = Linear::new(4, 2);
torch::save(model.state_dict(), &path);
model.load_state_dict(torch::load(&path).to_dict());
std::fs::remove_file(path).unwrap();
```

## Safety of files

**A file cannot run code.** A `.pt` file is a zip archive with a pickle, a small program that builds the values.
PyTorch's `weights_only=True`, its default, allows only harmless steps in it. torch2rust allows only the steps that
build tensors, their types and devices, parameters, sizes, numbers, texts, lists and dictionaries. Any other name in the
file is an error that says the name.

- `weights_only=False`, which runs code from the file, is a `NotImplementedError`.
- Sizes and positions in a file are compared with the file before memory is reserved.
- Saving writes to a temporary file first and then renames it. If it fails halfway, the old file is still there.

## Old files

PyTorch wrote another format before version 1.6. torch2rust does not read it, because that cannot be done safely.
PyTorch can convert such a file:

```sh
python -c 'import torch; torch.save(torch.load("old.pt"), "new.pt")'
```

## Devices

A tensor comes back on the device from which it was saved. `torch.load(path, map_location="cpu")` puts all of them on
the CPU, for a file from a machine with another GPU.
