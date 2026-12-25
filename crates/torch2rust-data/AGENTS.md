# torch2rust-data

**Owns:** `Dataset`, `TensorDataset`, `Subset`, `random_split`, samplers, `default_collate`, and the `DataLoader` with threads.

**Does not own:** worker processes, which exist only in the Python package, or downloads of datasets.

**Must hold**
- The order of batches is the same for any number of workers, and with the same seed that of PyTorch.
- An error or panic of a worker arrives at the place of its batch with its text. The workers end after it.
- Dropping the iterator ends its workers, also in the middle of a batch.
- A generator is asked for a number at the same moments as in PyTorch, or later random numbers of the program shift.

**Tests:** `order.rs` compares orders with PyTorch, `workers.rs` errors, early ends and slow workers, `threads.rs` that no
thread stays.
