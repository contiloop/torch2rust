#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
#
# Builds the documentation of every published crate as docs.rs does (https://docs.rs/about/builds): with nightly
# Rust, on Linux for the targets that the crate names, and without network. Its limits are 15 minutes and 6.4 GB.
set -euo pipefail

rustup toolchain install nightly --profile minimal --target aarch64-apple-darwin
cargo +nightly --version
cargo +nightly fetch --locked

# The name and a target, one pair in each line.
cargo metadata --format-version 1 --no-deps | python3 -c '
import json, sys
for package in json.load(sys.stdin)["packages"]:
    if package["publish"] is None:
        for target in package["metadata"]["docs"]["rs"]["targets"]:
            print(package["name"], target)
' > "$RUNNER_TEMP/documentation"

while read -r package target; do
    echo "== $package for $target"
    start=$SECONDS
    # A new network namespace has no way out.
    sudo unshare --net sudo --user "$USER" --set-home env "PATH=$PATH" DOCS_RS=1 RUSTDOCFLAGS='--cfg docsrs' \
        cargo +nightly rustdoc --offline --lib --package "$package" --target "$target" \
        --target-dir "$RUNNER_TEMP/docs-rs"
    echo "$((SECONDS - start)) s"
    # Macros run in the compiler, so cargo puts their documentation where that of the machine is.
    page=doc/${package//-/_}/index.html
    test -s "$RUNNER_TEMP/docs-rs/$target/$page" || test -s "$RUNNER_TEMP/docs-rs/$page"
done < "$RUNNER_TEMP/documentation"
