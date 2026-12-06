"""Tore: a transformer with a persistent latent plasma (research prototype).

Copyright (c) 2026 Yann Souetre. MIT License.

A standard GPT (the token path) is extended with a recurrent loop (the "torus")
that sustains a latent state W (the "plasma") from one block of tokens to the
next, without going through the vocabulary. See docs/SPEC.md.

Causality: tokens of block b read W_b, which is built only from blocks < b.
The token path therefore trains in parallel; only the plasma recurrence is
sequential (T / block steps).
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
    n_low: int = 3            # low stage (before injection into the torus)
    n_high: int = 3           # high stage (reads the plasma)
    k_slots: int = 16         # plasma size (working memory)
    n_laps: int = 2           # silent laps of the torus per block
    block: int = 8            # tokens per block = update rate of W
    window: Optional[int] = 64  # local attention window; None = full context
    horizon: int = 16         # horizon (future tokens) of the J loss
    lambda_j: float = 0.0     # weight of the J readability loss (0 = off)
    use_plasma: bool = True   # False = GPT baseline
    reset_plasma: bool = False  # True = "inertial" ablation (W restarts from w0 every block)
    out_norm: bool = True     # LayerNorm on the plasma after the gate
    gate_bias: float = -1.0   # initial bias of the confinement gate (negative = retention)
    core: str = "torus"       # "torus" = Tore v0 loop; "slots" = Tore v1; "gru" = classic recurrent memory (control)
    slot_id: bool = False     # v1 only: a fixed learned identity per slot, to stop slots from collapsing together
    read_top: int = 0         # 0 = every token reads all slots; n = each high layer reads only n slots per token
    hard_gate: bool = False   # v1 only: the gate of a slot is exactly 0 or 1 (straight-through gradient)


def causal_mask(T: int, window: Optional[int], device) -> torch.Tensor:
    """Boolean mask (T, T): True = position i may read position j."""
    i = torch.arange(T, device=device)
    m = i[None, :] <= i[:, None]
    if window:
        m = m & ((i[:, None] - i[None, :]) < window)
    return m


def rope(x: torch.Tensor) -> torch.Tensor:
    """Rotary positions (RoPE) on (B, h, T, hd). Relative, so no maximum length."""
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
        assert (d // h) % 2 == 0, "head dimension must be even (RoPE)"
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
    """Reading of the plasma by the tokens. With top > 0 the reading is a bottleneck: each token reads only
    `top` slots, the same for all heads (sparse forward pass, gradient of the dense attention)."""

    def __init__(self, d: int, h: int, top: int = 0):
        super().__init__()
        self.h = h
        self.top = top
        self.record, self.counts = False, None        # counts[k]: how many times slot k was read
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d)

    def forward(self, x, mem):
        B, T, C = x.shape
        S = mem.shape[1]
        q = self.q(x).view(B, T, self.h, C // self.h).transpose(1, 2)
        k, v = self.kv(mem).view(B, S, 2, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        if not self.top:
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            score = (q @ k.transpose(-1, -2)).mean(1, keepdim=True) * (C // self.h) ** -0.5     # (B, 1, T, S)
            soft = score.softmax(-1)
            keep = torch.zeros_like(soft).scatter_(-1, soft.topk(self.top, dim=-1).indices, 1.0)
            hard = soft * keep
            hard = hard / hard.sum(-1, keepdim=True)
            if self.record:
                c = keep.detach().sum((0, 1, 2)).cpu()
                self.counts = c if self.counts is None else self.counts + c
            y = (hard.detach() + soft - soft.detach()) @ v
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        return self.out(F.gelu(self.fc(x)))


class TokenBlock(nn.Module):
    """Pre-norm GPT block. With cross=True it also reads the plasma (high stage)."""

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
            self.cross = CrossAttention(d, cfg.n_head, cfg.read_top)
        else:
            self.cross = None

    def forward(self, x, mask, w_seq=None):
        x = x + self.attn(self.ln1(x), mask)
        if self.cross is not None and w_seq is not None:
            # w_seq: (B, nb, K, d). Each block of tokens reads the plasma of ITS block.
            B, T, C = x.shape
            nb, K = w_seq.shape[1], w_seq.shape[2]
            xb = self.ln_x(x).reshape(B * nb, T // nb, C)
            mem = self.ln_m(w_seq).reshape(B * nb, K, C)
            x = x + self.cross(xb, mem).reshape(B, T, C)
        return x + self.mlp(self.ln2(x))


class PlasmaCore(nn.Module):
    """The torus: one weight-shared block, iterated n_laps times per block of tokens.

    W <- norm((1 - g) * W + g * h)   with h = candidate, g = confinement gate.
    """

    def __init__(self, cfg: ToreConfig):
        super().__init__()
        d = cfg.d_model
        self.n_laps = cfg.n_laps
        self.ln_tok = nn.LayerNorm(d)
        self.ln1 = nn.LayerNorm(d)
        self.read = CrossAttention(d, cfg.n_head)   # heating: reads the tokens
        self.ln2 = nn.LayerNorm(d)
        self.mix = SelfAttention(d, cfg.n_head)     # exchange between slots
        self.ln3 = nn.LayerNorm(d)
        self.mlp = MLP(d)
        self.gate = nn.Linear(2 * d, d)             # confinement
        self.ln_out = nn.LayerNorm(d) if cfg.out_norm else nn.Identity()
        nn.init.constant_(self.gate.bias, cfg.gate_bias)
        self.record, self.trace = False, []         # gate openings, for analysis

    def forward(self, W, tokens):
        tokens = self.ln_tok(tokens)
        for _ in range(self.n_laps):
            h = W + self.read(self.ln1(W), tokens)
            h = h + self.mix(self.ln2(h))
            h = h + self.mlp(self.ln3(h))
            g = torch.sigmoid(self.gate(torch.cat([W, h], dim=-1)))
            if self.record:
                self.trace.append(g.detach().mean(-1))
            W = self.ln_out((1 - g) * W + g * h)
        return W


class SlotCore(nn.Module):
    """Tore v1: slots compete for the tokens of a block, and a slot is rewritten only when its gate opens.

    a[k, t] = softmax over the slots (plus a null slot) of q(W_k) . k(x_t)   competition for the input
    u_k     = sum_t a[k, t] v(x_t) / sum_t a[k, t]                         what slot k won
    g_k     = sigmoid(gate([W_k, u_k]) + c * mass_k)                       ONE number per slot
    W_k     = (1 - g_k) W_k + g_k * norm(cand([W_k, u_k]))                 closed gate = state kept exactly

    Differences from v0: tokens are shared out among slots instead of every slot reading everything;
    the gate is all-or-none per slot instead of per dimension; nothing touches a slot whose gate is closed.
    """

    def __init__(self, cfg: ToreConfig):
        super().__init__()
        d = cfg.d_model
        self.n_laps = cfg.n_laps
        self.scale = d ** -0.5
        self.ln_tok = nn.LayerNorm(d)
        self.ln_mix = nn.LayerNorm(d)
        self.mix = SelfAttention(d, cfg.n_head)      # slots see each other before competing
        self.ln_w = nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.null = nn.Parameter(torch.randn(1, 1, d) * 0.02)   # where tokens go when no slot wants them
        self.cand = nn.Sequential(nn.Linear(2 * d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ln_c = nn.LayerNorm(d)
        self.gate = nn.Linear(2 * d, 1)
        self.mass = nn.Parameter(torch.ones(()))
        self.slot_id = nn.Parameter(torch.randn(1, cfg.k_slots, d) * 0.5) if cfg.slot_id else None
        self.hard = cfg.hard_gate
        nn.init.constant_(self.gate.bias, cfg.gate_bias - 1.0)
        self.record, self.trace = False, []

    def forward(self, W, tokens):
        x = self.ln_tok(tokens)
        kx, vx = self.k(x), self.v(x)
        null = self.null.expand(W.shape[0], -1, -1)
        for _ in range(self.n_laps):
            ctx = W + self.mix(self.ln_mix(W))
            if self.slot_id is not None:
                ctx = ctx + self.slot_id            # identity is not stored in the state, so a write cannot erase it
            qs = self.q(self.ln_w(torch.cat([ctx, null], dim=1)))
            a = torch.softmax(qs @ kx.transpose(1, 2) * self.scale, dim=1)[:, :-1]   # (B, K, tokens)
            mass = a.sum(-1, keepdim=True)
            u = (a @ vx) / (mass + 1e-6)
            z = torch.cat([ctx, u], dim=-1)
            g = torch.sigmoid(self.gate(z) + self.mass * mass)
            if self.hard:                                   # a slot is either kept exactly or rewritten entirely
                g = (g > 0.5).to(g.dtype) + g - g.detach()
            if self.record:
                self.trace.append(g.detach().squeeze(-1))
            W = (1 - g) * W + g * self.ln_c(self.cand(z))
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
        if cfg.use_plasma and cfg.core == "gru":
            # Control: a plain GRU reads every token; its state at the end of a block (2d numbers,
            # shown as two slots) is the memory read by the next block. No slots, laps or gate of ours.
            self.gru = nn.GRU(d, 2 * d, batch_first=True)
            self.ln_j = nn.LayerNorm(d)
        elif cfg.use_plasma:
            self.w0 = nn.Parameter(torch.randn(1, cfg.k_slots, d) * 0.02)
            self.core = SlotCore(cfg) if cfg.core == "slots" else PlasmaCore(cfg)
            self.ln_j = nn.LayerNorm(d)

    # --- plasma -----------------------------------------------------------
    def run_plasma(self, x_low, W=None, tbptt: Optional[int] = None, hook=None):
        """Unrolls the recurrence. Returns (w_seq, W_final).

        w_seq[:, b] = state readable by block b (depends only on blocks < b).
        hook(b, state) -> state, if given, can read or replace the state just before block b reads it.
        """
        cfg = self.cfg
        B, T, d = x_low.shape
        nb = T // cfg.block
        xs = x_low.reshape(B, nb, cfg.block, d)
        if cfg.core == "gru":
            if hook is None:
                ends = self.gru(x_low)[0][:, cfg.block - 1::cfg.block]            # state after each block
                mem = torch.cat([torch.zeros_like(ends[:, :1]), ends[:, :-1]], dim=1)  # block b reads blocks < b
                return mem.reshape(B, nb, 2, d), ends[:, -1]
            h, states = x_low.new_zeros(B, 2, d), []
            for b in range(nb):
                h = hook(b, h)
                states.append(h)
                h = self.gru(xs[:, b], h.reshape(1, B, 2 * d).contiguous())[1].reshape(B, 2, d)
            return torch.stack(states, dim=1), h
        w0 = self.w0.expand(B, -1, -1)
        if W is None:
            W = w0
        states = []
        for b in range(nb):
            if hook is not None:
                W = hook(b, W)
            states.append(W)
            base = w0 if cfg.reset_plasma else W
            W = self.core(base, xs[:, b])
            if tbptt and (b + 1) % tbptt == 0:
                W = W.detach()
        return torch.stack(states, dim=1), W

    def j_lens(self, w_seq):
        """J probe: reads the plasma in vocabulary space. (B, nb, V)."""
        return self.head(self.ln_j(w_seq)).amax(dim=2)

    def j_loss(self, w_seq, idx):
        """Readability: W_b must announce the tokens of the next `horizon` steps."""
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

    # --- forward pass -----------------------------------------------------
    def forward(self, idx, targets=None, W=None, tbptt: Optional[int] = None, embeds=None, hook=None):
        cfg = self.cfg
        B, T = idx.shape
        assert T % cfg.block == 0, "T must be a multiple of cfg.block"
        x = self.tok(idx) if embeds is None else embeds   # positions: RoPE inside the token attention
        mask = causal_mask(T, cfg.window, idx.device)
        for blk in self.low:
            x = blk(x, mask)
        w_seq, W_out = None, None
        if cfg.use_plasma:
            w_seq, W_out = self.run_plasma(x, W, tbptt, hook)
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


# The four configurations of the protocol (docs/SPEC.md, section 6).
def variants(extra_ref_layers: int = 1, **kw):
    """The GPT baselines get `extra_ref_layers` more layers per stage, to offset the
    parameters of the torus (coarse matching, in favour of the baselines)."""
    ref = dict(kw)
    ref["n_low"] = kw.get("n_low", ToreConfig.n_low) + extra_ref_layers
    ref["n_high"] = kw.get("n_high", ToreConfig.n_high) + extra_ref_layers
    return {
        "tore": ToreConfig(**kw),
        "inertial": ToreConfig(reset_plasma=True, **kw),              # decisive ablation
        "tore_v1": ToreConfig(core="slots", **kw),                    # competitive slots, all-or-none gate
        "tore_v1b": ToreConfig(core="slots", slot_id=True, **kw),     # v1 + slot identities
        "tore_v1c": ToreConfig(core="slots", slot_id=True, read_top=1, **kw),    # v1b + each high layer reads ONE slot per token
        "tore_v1c2": ToreConfig(core="slots", slot_id=True, read_top=2, **kw),   # the same with two slots per token
        "tore_v1d": ToreConfig(core="slots", slot_id=True, read_top=1, hard_gate=True, **kw),   # v1c + gates exactly 0 or 1
        "tore_v1b_inertial": ToreConfig(core="slots", slot_id=True, reset_plasma=True, **kw),   # v1b without persistence
        "tore_v1b_full": ToreConfig(core="slots", slot_id=True, **{**kw, "window": None}),      # v1b with full attention
        "gru": ToreConfig(core="gru", **kw),                          # control: classic recurrent memory
        "gru_full": ToreConfig(core="gru", **{**kw, "window": None}),  # control: GRU memory with full attention
        "gpt_windowed": ToreConfig(use_plasma=False, **ref),          # floor
        "gpt_full": ToreConfig(use_plasma=False, **{**ref, "window": None}),  # baseline
    }
