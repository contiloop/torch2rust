#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
#
#     llvm.sh <folder>
#
# Compiles the libraries of LLVM that the experiment `cuda` links, into a folder for TRACEL_LLVM_PATH. The crate
# `tracel-llvm-bundler` would download them, but its build needs glibc 2.34, and our wheels promise 2.28. So this
# runs in the container of the wheels. It leaves out what our kernels do not use: every target but NVPTX.
#
# The compiler in CC and CXX has to be the one of the system, GCC 8. The library for C contains LLVM, and who links
# it on such a system has the C++ library of that compiler. The newer one in the container wants more of it.
set -eu
prefix=$1
"$CXX" --version | sed -n 1p

# The version belongs to the crate, and the checksum to the version.
version=$(sed -n '/^name = "tracel-llvm-bundler"$/{n;s/^version = "\([0-9.]*\)-.*/\1/p;}' Cargo.lock)
sha256=ab1f0e3ec52448c33e8782eaf0422504b87c7b016b22514653ee0d8fcee479ff

work=$(mktemp -d)
archive=llvm-project-$version.src.tar.xz
curl -fsSL --retry 3 -o "$work/$archive" \
    "https://github.com/llvm/llvm-project/releases/download/llvmorg-$version/$archive"
echo "$sha256  $work/$archive" | sha256sum --check
tar -xJf "$work/$archive" -C "$work" --strip-components=1 --wildcards \
    '*/llvm' '*/cmake' '*/third-party' '*/libc'

# These options are those of the crate, without its linker and without tests.
cmake -S "$work/llvm" -B "$work/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DLLVM_TARGETS_TO_BUILD=NVPTX \
    -DLLVM_ENABLE_RTTI=ON \
    -DLLVM_ENABLE_LIBEDIT=OFF \
    -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_ENABLE_ZLIB=OFF \
    -DLLVM_ENABLE_ZSTD=OFF \
    -DLLVM_ENABLE_WARNINGS=OFF \
    -DLLVM_BUILD_TOOLS=OFF \
    -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INCLUDE_DOCS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_INCLUDE_TESTS=OFF
ninja -C "$work/build" llvm-config install
mkdir -p "$prefix/bin"
cp "$work/build/bin/llvm-config" "$prefix/bin/"
rm -rf "$work"
