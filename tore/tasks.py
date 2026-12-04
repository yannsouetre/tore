"""State-tracking tasks for the Tore protocol.

Copyright (c) 2026 Yann Souetre. MIT License.

zN          : running sum modulo N (cyclic group, easy).
s5          : composition of permutations of S5 (120 elements, non-abelian, hard).
text:<path>  : character-level language modelling on a plain text file.
bytes:<path> : byte-level language modelling on any file (for large corpora such as enwik8).

In the first two tasks the input x_t is drawn at random and the target y_t is the
running product g_t o ... o g_1. Targets are never fed back as inputs, so the
answer at step t requires carrying a state across the whole sequence.
"""
import itertools

import torch

PERMS = list(itertools.permutations(range(5)))
IDX = {p: i for i, p in enumerate(PERMS)}
VOCAB = len(PERMS)  # 120
IDENTITY = IDX[tuple(range(5))]
# TABLE[p, g] = id of (g o p): apply p, then g.
TABLE = torch.tensor(
    [[IDX[tuple(g[p[i]] for i in range(5))] for g in PERMS] for p in PERMS]
)


def s5_batch(bsz: int, T: int, device="cpu", generator=None, split=None):
    x = torch.randint(0, VOCAB, (bsz, T), generator=generator)
    y = torch.empty_like(x)
    state = torch.full((bsz,), IDENTITY)
    for t in range(T):
        state = TABLE[state, x[:, t]]
        y[:, t] = state
    return x.to(device), y.to(device)


def cyclic_batch(m: int, bsz: int, T: int, device="cpu", generator=None, split=None):
    """Running sum modulo m. Vocabulary of m ids."""
    x = torch.randint(0, m, (bsz, T), generator=generator)
    return x.to(device), (x.cumsum(1) % m).to(device)


class TextTask:
    """Next-character prediction on a text file. First 90% for training, last 10% for validation."""

    def __init__(self, path: str, as_bytes: bool = False):
        if as_bytes:
            data = torch.frombuffer(bytearray(open(path, "rb").read()), dtype=torch.uint8).long()
            self.vocab = 256
        else:
            text = open(path, encoding="utf-8").read()
            chars = sorted(set(text))
            self.vocab = len(chars)
            stoi = {c: i for i, c in enumerate(chars)}
            data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        n = int(0.9 * len(data))
        self.splits = {"train": data[:n], "val": data[n:]}

    def batch(self, bsz: int, T: int, device="cpu", generator=None, split="train"):
        d = self.splits[split or "train"]
        ix = torch.randint(0, len(d) - T - 1, (bsz,), generator=generator).tolist()
        x = torch.stack([d[i:i + T] for i in ix])
        y = torch.stack([d[i + 1:i + T + 1] for i in ix])
        return x.to(device), y.to(device)


def make_task(name: str):
    """Returns (vocabulary size, batch function(bsz, T, device, generator))."""
    if name == "s5":
        return VOCAB, s5_batch
    if name.startswith("z"):
        m = int(name[1:])
        return m, lambda bsz, T, device="cpu", generator=None, split=None: cyclic_batch(m, bsz, T, device, generator)
    if name.startswith("text:"):
        task = TextTask(name[5:])
        return task.vocab, task.batch
    if name.startswith("bytes:"):
        task = TextTask(name[6:], as_bytes=True)
        return task.vocab, task.batch
    raise ValueError(name)
