"""Tore : transformer a plasma latent persistant (prototype de recherche).

Copyright (c) 2026 Yann Souetre.

Idee : un GPT classique (voie tokens) auquel on greffe une boucle recurrente
(le "tore") qui entretient un etat latent W (le "plasma") d'un bloc de tokens
au suivant, sans passer par le vocabulaire. Voir SPEC.md.

Causalite : les tokens du bloc b lisent W_b, construit uniquement a partir
des blocs < b. La voie tokens s'entraine donc en parallele ; seule la
recurrence du plasma est sequentielle (T / block pas).
"""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ToreConfig:
    vocab_size: int = 128
    d_model: int = 256
    n_head: int = 4
    n_low: int = 3            # etage bas (avant injection dans le tore)
    n_high: int = 3           # etage haut (lit le plasma)
    k_slots: int = 16         # taille du plasma (memoire vive)
    n_laps: int = 2           # tours silencieux du tore par bloc
    block: int = 8            # tokens par bloc = cadence de mise a jour de W
    window: Optional[int] = 64  # fenetre d'attention locale ; None = contexte entier
    horizon: int = 16         # horizon (tokens futurs) de la perte J
    lambda_j: float = 0.0     # poids de la perte de lisibilite J (0 = coupee)
    use_plasma: bool = True   # False = GPT de reference
    reset_plasma: bool = False  # True = ablation "inertielle" (W reparte de w0 a chaque bloc)


def causal_mask(T: int, window: Optional[int], device) -> torch.Tensor:
    """Masque booleen (T, T) : True = la position i peut lire la position j."""
    i = torch.arange(T, device=device)
    m = i[None, :] <= i[:, None]
    if window:
        m = m & ((i[:, None] - i[None, :]) < window)
    return m


def rope(x: torch.Tensor) -> torch.Tensor:
    """Positions rotatives (RoPE) sur (B, h, T, hd). Relatives, donc sans longueur maximale."""
    T, hd = x.shape[-2], x.shape[-1]
    half = hd // 2
    freqs = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=x.dtype) / half))
    ang = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * freqs[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class SelfAttention(nn.Module):
    def __init__(self, d: int, h: int, rotary: bool = False):
        super().__init__()
        assert (d // h) % 2 == 0, "la dimension par tete doit etre paire (RoPE)"
        self.h = h
        self.rotary = rotary
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        if self.rotary:
            q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class CrossAttention(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.h = h
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d)

    def forward(self, x, mem):
        B, T, C = x.shape
        S = mem.shape[1]
        q = self.q(x).view(B, T, self.h, C // self.h).transpose(1, 2)
        k, v = self.kv(mem).view(B, S, 2, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        return self.out(F.gelu(self.fc(x)))


class TokenBlock(nn.Module):
    """Bloc GPT pre-norm. Avec cross=True, lit aussi le plasma (etage haut)."""

    def __init__(self, cfg: ToreConfig, cross: bool = False):
        super().__init__()
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.attn = SelfAttention(d, cfg.n_head, rotary=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d)
        if cross:
            self.ln_x = nn.LayerNorm(d)
            self.ln_m = nn.LayerNorm(d)
            self.cross = CrossAttention(d, cfg.n_head)
        else:
            self.cross = None

    def forward(self, x, mask, w_seq=None):
        x = x + self.attn(self.ln1(x), mask)
        if self.cross is not None and w_seq is not None:
            # w_seq : (B, nb, K, d). Chaque bloc de tokens lit le plasma de SON bloc.
            B, T, C = x.shape
            nb, K = w_seq.shape[1], w_seq.shape[2]
            xb = self.ln_x(x).reshape(B * nb, T // nb, C)
            mem = self.ln_m(w_seq).reshape(B * nb, K, C)
            x = x + self.cross(xb, mem).reshape(B, T, C)
        return x + self.mlp(self.ln2(x))


class PlasmaCore(nn.Module):
    """Le tore : un bloc a poids partages, itere n_laps fois par bloc de tokens.

    W <- norm((1 - g) * W + g * h)   avec h = candidat, g = porte de confinement.
    """

    def __init__(self, cfg: ToreConfig):
        super().__init__()
        d = cfg.d_model
        self.n_laps = cfg.n_laps
        self.ln_tok = nn.LayerNorm(d)
        self.ln1 = nn.LayerNorm(d)
        self.read = CrossAttention(d, cfg.n_head)   # chauffage : lit les tokens
        self.ln2 = nn.LayerNorm(d)
        self.mix = SelfAttention(d, cfg.n_head)     # echanges entre slots
        self.ln3 = nn.LayerNorm(d)
        self.mlp = MLP(d)
        self.gate = nn.Linear(2 * d, d)             # confinement
        self.ln_out = nn.LayerNorm(d)
        nn.init.constant_(self.gate.bias, -1.0)     # biais vers la retention

    def forward(self, W, tokens):
        tokens = self.ln_tok(tokens)
        for _ in range(self.n_laps):
            h = W + self.read(self.ln1(W), tokens)
            h = h + self.mix(self.ln2(h))
            h = h + self.mlp(self.ln3(h))
            g = torch.sigmoid(self.gate(torch.cat([W, h], dim=-1)))
            W = self.ln_out((1 - g) * W + g * h)
        return W


class Tore(nn.Module):
    def __init__(self, cfg: ToreConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok = nn.Embedding(cfg.vocab_size, d)
        self.low = nn.ModuleList([TokenBlock(cfg) for _ in range(cfg.n_low)])
        self.high = nn.ModuleList(
            [TokenBlock(cfg, cross=cfg.use_plasma) for _ in range(cfg.n_high)]
        )
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight
        nn.init.normal_(self.tok.weight, std=0.02)
        if cfg.use_plasma:
            self.w0 = nn.Parameter(torch.randn(1, cfg.k_slots, d) * 0.02)
            self.core = PlasmaCore(cfg)
            self.ln_j = nn.LayerNorm(d)

    # --- plasma -----------------------------------------------------------
    def run_plasma(self, x_low, W=None, tbptt: Optional[int] = None):
        """Deroule la recurrence. Renvoie (w_seq, W_final).

        w_seq[:, b] = plasma lisible par le bloc b (ne depend que des blocs < b).
        """
        cfg = self.cfg
        B, T, d = x_low.shape
        nb = T // cfg.block
        xs = x_low.reshape(B, nb, cfg.block, d)
        w0 = self.w0.expand(B, -1, -1)
        if W is None:
            W = w0
        states = []
        for b in range(nb):
            states.append(W)
            base = w0 if cfg.reset_plasma else W
            W = self.core(base, xs[:, b])
            if tbptt and (b + 1) % tbptt == 0:
                W = W.detach()
        return torch.stack(states, dim=1), W

    def j_lens(self, w_seq):
        """Sonde J : lecture du plasma dans l'espace du vocabulaire. (B, nb, V)."""
        return self.head(self.ln_j(w_seq)).amax(dim=2)

    def j_loss(self, w_seq, idx):
        """Lisibilite : W_b doit annoncer les tokens des `horizon` prochains pas."""
        cfg = self.cfg
        nb = w_seq.shape[1]
        if nb < 2:
            return w_seq.new_zeros(())
        logits = self.j_lens(w_seq)
        tgt = torch.zeros_like(logits)
        for b in range(1, nb):
            fut = idx[:, b * cfg.block : b * cfg.block + cfg.horizon]
            tgt[:, b].scatter_(1, fut, 1.0)
        return F.binary_cross_entropy_with_logits(logits[:, 1:], tgt[:, 1:])

    # --- passe avant ------------------------------------------------------
    def forward(self, idx, targets=None, W=None, tbptt: Optional[int] = None):
        cfg = self.cfg
        B, T = idx.shape
        assert T % cfg.block == 0, "T doit etre un multiple de cfg.block"
        x = self.tok(idx)   # positions : RoPE dans l'attention des tokens
        mask = causal_mask(T, cfg.window, idx.device)
        for blk in self.low:
            x = blk(x, mask)
        w_seq, W_out = None, None
        if cfg.use_plasma:
            w_seq, W_out = self.run_plasma(x, W, tbptt)
        for blk in self.high:
            x = blk(x, mask, w_seq)
        logits = self.head(self.ln_f(x))
        out = {"W": W_out, "w_seq": w_seq}
        if targets is not None:
            out["loss_lm"] = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
            out["loss"] = out["loss_lm"]
            if cfg.use_plasma and cfg.lambda_j > 0:
                out["loss_j"] = self.j_loss(w_seq, idx)
                out["loss"] = out["loss"] + cfg.lambda_j * out["loss_j"]
        return logits, out


# Les quatre configurations du protocole (voir SPEC.md, section 6).
def variants(extra_ref_layers: int = 1, **kw):
    """Les references GPT recoivent `extra_ref_layers` couches de plus par etage,
    pour compenser les parametres du tore (appariement grossier, favorable aux references)."""
    ref = dict(kw)
    ref["n_low"] = kw.get("n_low", ToreConfig.n_low) + extra_ref_layers
    ref["n_high"] = kw.get("n_high", ToreConfig.n_high) + extra_ref_layers
    return {
        "tore": ToreConfig(**kw),
        "inertiel": ToreConfig(reset_plasma=True, **kw),              # ablation decisive
        "gpt_fenetre": ToreConfig(use_plasma=False, **ref),           # plancher
        "gpt_complet": ToreConfig(use_plasma=False, **{**ref, "window": None}),  # reference
    }
