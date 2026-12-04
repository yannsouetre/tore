"""State-tracking tasks for the Tore protocol.

Copyright (c) 2026 Yann Souetre. MIT License.

zN : running sum modulo N (cyclic group, easy).
s5 : composition of permutations of S5 (120 elements, non-abelian, hard).

In both tasks the input x_t is drawn at random and the target y_t is the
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


def s5_batch(bsz: int, T: int, device="cpu", generator=None):
    x = torch.randint(0, VOCAB, (bsz, T), generator=generator)
    y = torch.empty_like(x)
    state = torch.full((bsz,), IDENTITY)
    for t in range(T):
        state = TABLE[state, x[:, t]]
        y[:, t] = state
    return x.to(device), y.to(device)


def cyclic_batch(m: int, bsz: int, T: int, device="cpu", generator=None):
    """Running sum modulo m. Vocabulary of m ids."""
    x = torch.randint(0, m, (bsz, T), generator=generator)
    return x.to(device), (x.cumsum(1) % m).to(device)


def make_task(name: str):
    """Returns (vocabulary size, batch function(bsz, T, device, generator))."""
    if name == "s5":
        return VOCAB, s5_batch
    if name.startswith("z"):
        m = int(name[1:])
        return m, lambda bsz, T, device="cpu", generator=None: cyclic_batch(m, bsz, T, device, generator)
    raise ValueError(name)
