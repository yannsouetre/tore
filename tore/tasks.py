"""Taches de suivi d'etat pour le protocole Tore.

Copyright (c) 2026 Yann Souetre.

Tache 1 : composition de permutations de S5 (120 elements).
Entree  x_t = une permutation tiree au hasard.
Cible   y_t = produit cumule g_t o ... o g_1 (meme vocabulaire de 120 ids).
Sans brouillon, la reponse exige de porter un etat a travers toute la sequence.
"""
import itertools

import torch

PERMS = list(itertools.permutations(range(5)))
IDX = {p: i for i, p in enumerate(PERMS)}
VOCAB = len(PERMS)  # 120
IDENTITY = IDX[tuple(range(5))]
# TABLE[p, g] = id de (g o p) : on applique p, puis g.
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
    """Somme cumulee modulo m (groupe cyclique, facile). Vocabulaire de m ids."""
    x = torch.randint(0, m, (bsz, T), generator=generator)
    return x.to(device), (x.cumsum(1) % m).to(device)


def make_task(name: str):
    """Renvoie (taille du vocabulaire, fonction batch(bsz, T, device, generator))."""
    if name == "s5":
        return VOCAB, s5_batch
    if name.startswith("z"):
        m = int(name[1:])
        return m, lambda bsz, T, device="cpu", generator=None: cyclic_batch(m, bsz, T, device, generator)
    raise ValueError(name)
