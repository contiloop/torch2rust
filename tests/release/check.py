# SPDX-License-Identifier: BSD-3-Clause
"""Looks into the files of a release and prints a table of them. It installs and runs nothing.

    python tests/release/check.py <folder>          # fails when something is wrong or a file is missing
    python tests/release/check.py <folder> --some   # the same, but not all files have to be there
"""

import hashlib
import re
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
WORKSPACE = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
VERSION = WORKSPACE["package"]["version"]
# PyPI and crates.io show it for ever, so the files must not come from an older commit.
README = ROOT / "README.md"

MB = 1_000_000
# What PyPI and crates.io accept in a file. GitHub takes 2 GB.
MOST = {"wheel": 100 * MB, "source": 100 * MB, "C": 2000 * MB, "crate": 10 * 1024 * 1024}

LICENCES = ["LICENSE", "NOTICE"]
# Binaries contain the software of others as well.
BINARY_LICENCES = [*LICENCES, "THIRD_PARTY_LICENSES"]

# The folder of a person. The machines of GitHub have the user `runner`.
HOME = re.compile(rb"/(?:Users|home)/(?!runner/|linuxbrew/)[A-Za-z0-9._-]+/")


def expected():
    """The names of all files that a release has."""
    crates = []
    for path in sorted((ROOT / "crates").glob("*/Cargo.toml")):
        package = tomllib.loads(path.read_text())["package"]
        if package.get("publish", True):
            crates.append(package["name"])
    wheel = f"torch2rust-{VERSION}-cp310-abi3"
    return {
        f"{wheel}-macosx_14_0_arm64.whl": "wheel",
        f"{wheel}-manylinux_2_28_x86_64.whl": "wheel",
        f"torch2rust-{VERSION}.tar.gz": "source",
        f"torch2rust-c-{VERSION}-linux-x86_64.tar.gz": "C",
        f"torch2rust-c-{VERSION}-macos-aarch64.tar.gz": "C",
        **{f"{name}-{VERSION}.crate": "crate" for name in crates},
    }


def contents(path):
    """The files in an archive."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    with tarfile.open(path) as archive:
        members = [member for member in archive.getmembers() if not member.isdir()]
        assert all(member.isfile() for member in members), "it has links"
        # On one machine that packs, the user would come along.
        users = {member.uname for member in members} - {"", "root"}
        assert not users, f"it names the user {users}"
        return {member.name: archive.extractfile(member).read() for member in members}


def problems(path, kind):
    files = contents(path)
    size = path.stat().st_size
    if size > MOST[kind]:
        yield f"{size / MB:.0f} MB are too many"

    name = path.name.removesuffix(".tar.gz").removesuffix(".crate")
    folder = f"torch2rust-{VERSION}.dist-info/licenses" if kind == "wheel" else name
    for licence in LICENCES if kind == "crate" else BINARY_LICENCES:
        if files.get(f"{folder}/{licence}") != (ROOT / licence).read_bytes():
            yield f"{licence} is missing or another one"

    if kind in ("wheel", "source"):
        metadata = f"torch2rust-{VERSION}.dist-info/METADATA" if kind == "wheel" else f"{name}/PKG-INFO"
        text = files.get(metadata, b"").decode()
        if f"\nVersion: {VERSION}\n" not in text:
            yield "the version is missing or another one"
        if README.read_text().strip() not in text:
            yield "the README is not that of this commit"
    if kind == "crate" and f'\nversion = "{VERSION}"\n'.encode() not in files[f"{name}/Cargo.toml"]:
        yield "the version is missing or another one"
    # The other crates have a README of their own.
    if name == f"torch2rust-{VERSION}" and kind == "crate" and files[f"{name}/README.md"] != README.read_bytes():
        yield "the README is not that of this commit"
    if kind == "C":
        libraries = [file for file in files if file.startswith(f"{name}/lib/")]
        if len(libraries) != 2 or f"{name}/include/torch2rust.h" not in files:
            yield f"expected a header and two libraries, found {libraries}"

    for file, data in files.items():
        found = sorted(set(HOME.findall(data)))
        if found:
            yield f"{file} has paths of a person: {found[:3]}"


def main():
    folder = Path(sys.argv[1])
    is_complete = sys.argv[2:] != ["--some"]
    files = {path.name: path for path in folder.rglob("*") if path.is_file()}
    kinds = expected()
    failed = [f"{name}: nobody expects this file" for name in files.keys() - kinds.keys()]
    if is_complete:
        failed += [f"{name}: the file is missing" for name in kinds.keys() - files.keys()]
    print("| file | MB | SHA-256 |\n| --- | ---: | --- |")
    for name, kind in kinds.items():
        if name not in files:
            continue
        failed += [f"{name}: {problem}" for problem in problems(files[name], kind)]
        digest = hashlib.sha256(files[name].read_bytes()).hexdigest()
        print(f"| {name} | {files[name].stat().st_size / MB:.2f} | `{digest}` |")
    if failed:
        sys.exit("\n".join(["", *sorted(failed)]))


if __name__ == "__main__":
    main()
