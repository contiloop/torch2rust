# Refuse `.pt` files from before 1.6

**Situation.** PyTorch still reads the format from before version 1.6. The code execution CVE-2025-32434 of 2025 came through
that path, also with `weights_only=True`.

**Decision.** Only the zip format is read. An older file is an `UnpicklingError` that says how to convert it with PyTorch.

**Alternatives.** Reading it with our own machine would run no code either, but its layout gives sizes in the pickle that
cannot be compared with the file before reading. Few new files have it.

**Consequences.** Some old checkpoints need PyTorch once. `weights_only=False` does not exist, so files with classes of their
own cannot be read.
