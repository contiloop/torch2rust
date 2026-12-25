# SPDX-License-Identifier: BSD-3-Clause
"""The code in ``README.md`` and ``docs-site`` works and prints what stands behind it.

The blocks in Python of a page run one after the other as one program. A comment after ``print(...)`` is what it
prints. A block with a comment ``<!-- from <file> -->`` before it is a part of that file. ``rustdoc`` runs the blocks
in Rust (``crates/torch2rust/src/lib.rs``), and ``crates/torch2rust-capi/tests/programs.rs`` has the program in C.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
PAGES = [ROOT / "README.md", ROOT / "crates/README.md", ROOT / "crates/torch2rust-capi/README.md"]
PAGES += sorted((ROOT / "docs-site").glob("*.md"))

BLOCK = re.compile(r"(?:<!-- from (?P<file>\S+) -->\n)?^(?P<indent> *)```(?P<language>\w+)\n(?P<code>.*?)^ *```$", re.M | re.S)


def name(page):
    return str(page.relative_to(ROOT))


def blocks(page, language):
    """The code of the blocks in a language that are no parts of other files."""
    found = [match for match in BLOCK.finditer(page.read_text()) if not match["file"]]
    return [re.sub(f"^{m['indent']}", "", m["code"], flags=re.M) for m in found if m["language"] == language]


def run(code, folder):
    result = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


@pytest.mark.parametrize("page", [page for page in PAGES if blocks(page, "python")], ids=name)
def test_python(page, tmp_path):
    code = blocks(page, "python")
    # A page need not repeat the import of the first block.
    program = "import torch2rust as torch\n" + "\n".join(code)
    shown = re.findall(r"^ *print\(.*\)  # (.*)$", program, flags=re.M)
    assert len(shown) == len(re.findall(r"^ *print\(", program, flags=re.M)), "a print without its output"
    assert run(program, tmp_path) == shown


def test_the_first_example_prints_the_same_with_pytorch(tmp_path):
    [code] = blocks(ROOT / "README.md", "python")
    assert run(code.replace("import torch2rust as torch", "import torch"), tmp_path) == run(code, tmp_path)


@pytest.mark.parametrize("page", PAGES, ids=name)
def test_parts_of_files(page):
    for match in BLOCK.finditer(page.read_text()):
        if match["file"]:
            assert match["code"] in (ROOT / match["file"]).read_text(), match["code"]


@pytest.mark.parametrize("page", PAGES, ids=name)
def test_links(page):
    """Links go to files that exist. The pages that PyPI and crates.io show have whole addresses, because these sites
    have no other files."""
    text = page.read_text()
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r"^\[[^\]]+\]: (\S+)$", text, flags=re.M)
    repository = "https://github.com/contiloop/torch2rust/"
    for link in links:
        path = link.partition("#")[0]
        ours = re.match(re.escape(repository) + r"(?:blob|tree)/main/(.+)", path)
        if ours:
            assert (ROOT / ours[1]).exists(), link
        elif path and not path.startswith("https://"):
            assert page.parent.name == "docs-site", f"{link} works only on GitHub"
            assert (page.parent / path).exists(), link


def test_the_oldest_rust():
    """The pages name the version that ``Cargo.toml`` defines."""
    defined = re.search(r'^rust-version = "(.*)"$', (ROOT / "Cargo.toml").read_text(), flags=re.M)[1]
    named = [version for page in PAGES for version in re.findall(r"\b(1\.\d+) or later", page.read_text())]
    assert named and set(named) == {defined}


def test_every_page_is_in_the_summary():
    pages = {page.name for page in (ROOT / "docs-site").glob("*.md")} - {"SUMMARY.md"}
    assert set(re.findall(r"\]\((\S+)\)", (ROOT / "docs-site/SUMMARY.md").read_text())) == pages
