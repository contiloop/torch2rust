# SPDX-License-Identifier: BSD-3-Clause
"""Trains a small GPT to write in the style of Shakespeare, one character after the other.

    cargo xtask data                     # downloads the text, once
    python examples/python/char_gpt.py
    python examples/python/char_gpt.py --device mps --steps 5000 --save gpt.pt

``examples/rust/char_gpt`` is the same program in Rust.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

CONTEXT = 64
BATCH_SIZE = 32


class GPT(nn.Module):
    """Predicts the next character at every place of a text, from the characters up to there.

    The input has numbers of characters with the shape ``(batch, length)``, where the length is at most
    ``context``. The output has a score for each of the ``num_chars`` characters: ``(batch, length, num_chars)``.
    """

    def __init__(self, num_chars, context=CONTEXT, width=128, heads=4, layers=2):
        super().__init__()
        self.tokens = nn.Embedding(num_chars, width)
        self.positions = nn.Embedding(context, width)
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        # `enable_nested_tensor` only matters for texts of different lengths.
        self.blocks = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.head = nn.Linear(width, num_chars)
        # Added to the scores of attention, it hides the characters that come later.
        mask = torch.full((context, context), float("-inf")).triu(1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, chars):
        length = chars.size(1)
        places = torch.arange(length, device=chars.device)
        x = self.tokens(chars) + self.positions(places)
        x = self.blocks(x, mask=self.mask[:length, :length], is_causal=True)
        return self.head(x)


class Text:
    """A text as numbers, which are the places of its characters in ``chars``."""

    def __init__(self, path):
        text = Path(path).read_text(encoding="utf-8")
        self.chars = sorted(set(text))
        numbers = {char: number for number, char in enumerate(self.chars)}
        data = torch.tensor([numbers[char] for char in text])
        # The last tenth is only for tests.
        end = len(data) * 9 // 10
        self.train, self.test = data[:end], data[end:]

    def decode(self, numbers):
        return "".join(self.chars[number] for number in numbers)


def windows(data, starts):
    """Pieces of ``CONTEXT`` characters from the given places on, and for each character the next one."""
    places = starts.unsqueeze(1) + torch.arange(CONTEXT + 1)
    pieces = data[places]
    return pieces[:, :-1], pieces[:, 1:]


def random_batch(data):
    return windows(data, torch.randint(len(data) - CONTEXT, (BATCH_SIZE,)))


def loss_of(model, chars, targets):
    return F.cross_entropy(model(chars).flatten(0, 1), targets.flatten())


def train_step(model, optimizer, chars, targets):
    """Changes the parameters a little, so that the loss for these pieces gets smaller. Returns the loss."""
    optimizer.zero_grad()
    loss = loss_of(model, chars, targets)
    loss.backward()
    optimizer.step()
    return loss.detach()


def train(model, optimizer, data, steps, device):
    """Trains with random pieces of the text. Returns the mean of the losses."""
    model.train()
    # The sum stays on the device, because a GPU has to finish its work before a number can be read.
    total = torch.zeros((), device=device)
    for _ in range(steps):
        chars, targets = random_batch(data)
        total += train_step(model, optimizer, chars.to(device), targets.to(device))
    return total.item() / steps


@torch.no_grad()
def test(model, data, device):
    """The mean loss for a text that the model has not seen, in pieces that follow each other."""
    model.eval()
    starts = torch.arange(0, len(data) - CONTEXT, CONTEXT)
    total = torch.zeros((), device=device)
    for part in starts.split(256):
        chars, targets = windows(data, part)
        total += loss_of(model, chars.to(device), targets.to(device)) * len(part)
    return total.item() / len(starts)


@torch.no_grad()
def generate(model, start, length, device):
    """Continues a text by ``length`` characters, each drawn with the probability that the model gives it."""
    model.eval()
    chars = start.unsqueeze(0)
    for _ in range(length):
        scores = model(chars[:, -CONTEXT:].to(device))[:, -1]
        # On the CPU, the same seed gives the same text whatever the device of the model is.
        probabilities = scores.softmax(1).cpu()
        chars = torch.cat([chars, torch.multinomial(probabilities, 1)], 1)
    return chars[0, len(start) :].tolist()


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", default="cpu", help="where to compute: cpu, mps or cuda")
    parser.add_argument("--steps", type=int, default=2000, help="how many batches to train with")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the random numbers")
    parser.add_argument("--length", type=int, default=500, help="how many characters to write at the end")
    parser.add_argument("--data", type=Path, default="data/tinyshakespeare.txt", help="the text to learn from")
    parser.add_argument("--load", type=Path, help="start with the parameters in this file")
    parser.add_argument("--save", type=Path, help="save the parameters at the end")
    options = parser.parse_args()
    device = torch.device(options.device)
    torch.manual_seed(options.seed)

    text = Text(options.data)
    model = GPT(len(text.chars))
    if options.load:
        model.load_state_dict(torch.load(options.load, map_location=device))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    done = 0
    while done < options.steps:
        steps = min(250, options.steps - done)
        loss = train(model, optimizer, text.train, steps, device)
        done += steps
        print(f"step {done}: loss {loss:.4f}, held-out text {test(model, text.test, device):.4f}")
    if options.save:
        torch.save(model.state_dict(), options.save)
    print(text.decode(generate(model, torch.zeros(1, dtype=torch.int64), options.length, device)))


if __name__ == "__main__":
    main()
