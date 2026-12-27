# SPDX-License-Identifier: BSD-3-Clause
"""Resume an averaged BatchNorm model and recalibrate its running statistics."""

import torch
from parity import Case


def run():
    model = torch.nn.BatchNorm1d(2)
    avg = torch.optim.swa_utils.AveragedModel(model, use_buffers=True)
    for i in range(3):
        if i == 2:
            state = avg.state_dict()
            avg = torch.optim.swa_utils.AveragedModel(model, use_buffers=True)
            avg.load_state_dict(state)
        with torch.no_grad():
            model.weight.fill_(i + 1.)
            model.running_mean.fill_(2. * i)
        avg.update_parameters(model)
    x = torch.tensor([[1., 3.], [3., 9.], [5., 6.]])
    avg.eval()
    before = avg(x)
    torch.optim.swa_utils.update_bn([x, x[:2]], avg)
    return (before, avg.n_averaged, avg.module.running_mean, avg.module.running_var,
            avg.module.num_batches_tracked, avg(x))


def cases():
    yield Case("BatchNorm running statistics", "swa", run)
