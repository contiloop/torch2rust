#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
#
#     wheel.sh <python> <wheel> <folder with the data of the examples>
#
# Installs a wheel into a new virtual environment and trains with it, as its users do. The examples of the
# repository import PyTorch, so their imports change on the way.
set -eu
python=$1
wheel=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
data=$(cd "$3" && pwd)
examples=$(cd "$(dirname "$0")/../../examples/python" && pwd)
# The version is the second part of the name.
version=$(basename "$wheel" | cut -d- -f2)

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$python" -m venv "$work/new"
cd "$work"
new/bin/python --version

echo "== without NumPy"
new/bin/pip install --quiet --no-index "$wheel"
new/bin/python - "$version" "$(basename "$wheel")" <<'PYTHON'
import sys
import torch2rust as torch

assert torch.__version__ == sys.argv[1], torch.__version__
x = torch.arange(6.0).reshape(2, 3).requires_grad_()
(x @ x.T).sum().backward()
assert x.grad.tolist() == [[6.0, 10.0, 14.0]] * 2, x.grad
assert "numpy" not in sys.modules
# The experiment is in the published wheel for Linux and switched off. pip compiles the source without it.
assert torch.backends.cuda.is_built() == ("manylinux" in sys.argv[2])
assert not torch.cuda.is_available()
if torch.backends.cuda.is_built():
    # Without a driver, it stays unavailable after the switch as well.
    torch.cuda.enable_experimental()
    assert not torch.cuda.is_available()
# This device needs macOS 15.
if torch.backends.mps.is_available():
    assert (torch.ones(3, device="mps") * 2).tolist() == [2.0] * 3
print(torch.__version__, "with mps" if torch.backends.mps.is_available() else "without mps")
PYTHON

echo "== the examples"
new/bin/pip install --quiet --only-binary :all: numpy
for example in mnist_mlp mnist_cnn char_gpt; do
    sed -e 's/^import torch$/import torch2rust as torch/' -e 's/^from torch\([ .]\)/from torch2rust\1/' \
        "$examples/$example.py" > "$example.py"
done
# Fails when the last accuracy is not above the number.
learns() {
    tail -1 "$1" | sed 's/.*accuracy \([0-9.]*\) %.*/\1/' | awk -v least="$2" '{ exit !($1 > least) }'
}
run() {
    echo "$*"
    new/bin/python "$@" > output || { cat output; exit 1; }
    cat output
}
run mnist_mlp.py --data "$data/mnist" --epochs 1 --workers 2 --save mlp.pt
learns output 90
run mnist_mlp.py --data "$data/mnist" --epochs 1 --load mlp.pt
learns output 93
run mnist_cnn.py --data "$data/mnist" --epochs 1
learns output 97
run char_gpt.py --data "$data/tinyshakespeare.txt" --steps 100 --length 40
if new/bin/python -c 'import sys, torch2rust as torch; sys.exit(not torch.backends.mps.is_available())'; then
    run mnist_mlp.py --data "$data/mnist" --epochs 1 --device mps
    learns output 90
fi
