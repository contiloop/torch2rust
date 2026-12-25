# Ship `cuda` switched off

**Situation.** Kernels for CUDA exist and compile, but nobody could run them. Programs often say
`"cuda" if torch.cuda.is_available() else "cpu"`.

**Decision.** The Linux files contain `cuda`, and `is_available()` is `False` until the program or an environment variable
switches it on. The first use prints that it was never tested on hardware.

**Alternatives.** Leaving it out would mean that nobody ever tries it. Switching it on by itself would let programs compute
with untested kernels without a choice.

**Consequences.** The library for C on Linux grows from 33 to 129 MB because of LLVM. The switch stays until somebody has run
the comparison with PyTorch on a GPU. Removing it is a decision for the maintainer.
