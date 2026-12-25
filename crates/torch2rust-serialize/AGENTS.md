# torch2rust-serialize

**Owns:** `.pt` files (zip and pickle) and safetensors, loading to another device, writing by way of a temporary file.

**Does not own:** the meaning of a `state_dict`, which modules and optimizers know.

**Must hold**
- Every byte may come from an attacker. Compare each size and position with the file before memory is reserved.
- The list `get_allowed_globals` contains only names that PyTorch allows as well and that build data. Adding one needs the
  maintainer's consent.
- Memory while reading is limited in proportion to the size of the file, also for objects that are used many times.
- No recursion over the content of a file.
- Broken input is an error, never a panic.
- A file that we write opens in PyTorch with `weights_only=True`. For what a `Dict` can hold, the bytes are those of
  `torch.save`, except the serialization id.

**Patterns:** the unpickler is a machine with a stack whose objects refer to each other by number. `_metadata` of a
`state_dict` travels in `Dict::metadata`.

**Tests:** `hostile.rs` cuts a file at each length, changes bytes and makes random pickles under a memory limit.
`pytorch.rs` exchanges files with PyTorch. A new kind of value needs both.
