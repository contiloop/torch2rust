# Compile LLVM for the Linux files

**Situation.** CubeCL needs LLVM to write PTX, and one of its crates downloads it. That build needs glibc 2.34. The wheels
promise 2.28, which covers RHEL 8.

**Decision.** `.github/scripts/llvm.sh` compiles the same version from the official source, checked by SHA-256, in the
container of the wheels with the compiler of the system.

**Alternatives.** `manylinux_2_34` would leave out systems that are still in use. Wheels without `cuda` would leave out the
experiment. Two wheels cannot have one name on PyPI.

**Consequences.** The release build takes half an hour longer when CubeCL's LLVM changes, and its checksum has to be updated
by hand. All 8,319 PTX texts were equal to those from the downloaded LLVM; a new version needs that comparison again.
