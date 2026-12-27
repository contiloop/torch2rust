# SPDX-License-Identifier: BSD-3-Clause
"""State sizes and permutation of a projected, bidirectional LSTM."""

import torch
from parity import Case


def projected():
    model = torch.nn.LSTM(3, 4, num_layers=2, bidirectional=True, proj_size=2)
    x, sizes = torch.zeros(5, 3), torch.tensor([3, 2])
    h = model.get_expected_hidden_size(x, sizes)
    c = model.get_expected_cell_size(x, sizes)
    hx = torch.arange(24).reshape(h), torch.arange(48).reshape(c)
    model.check_forward_args(x, hx, sizes)
    return (torch.tensor(h), torch.tensor(c), *model.permute_hidden(hx, torch.tensor([2, 0, 2])))


def cases():
    yield Case("Projected LSTM packed state", "permute_hidden", projected)
