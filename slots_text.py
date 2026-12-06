"""What does the plasma do on text? Gate dynamics, timescales and causal role of the slots.

Copyright (c) 2026 Yann Souetre. MIT License.

Example: python slots_text.py runs/enwik8/bytes_tore_v1b_s2 --T 1024
Reads <stem>.json and <stem>.pt (a run of train.py with --save); writes <stem>_slots.json.

Measures, on held-out text:
  all_or_none      share of gate openings that are nearly shut (< 0.1) or nearly open (> 0.9)
  write_rate       per slot, how often its gate opens more than halfway
  half_life        per slot, how many bytes its content survives before half of it is overwritten
  triggers         per slot, which kinds of text make its gate open (newline, link, tag, heading, ...)
  causal effect    loss added when a slot (or the whole plasma) is replaced by that of another text
                   or reset to its initial value, by distance after the edit
"""
import argparse
import json
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from tore.model import Tore
from tore.tasks import make_task
from train import build

PATTERNS = {"newline": b"\n", "[[": b"[[", "]]": b"]]", "<": b"<", ">": b">", "{{": b"{{", "==": b"==",
            "'''": b"'''", "http": b"http", "&": b"&", "|": b"|"}


def block_features(x, block):
    """(sequences, blocks, features): does this block of bytes contain each kind of text?"""
    n, T = x.shape
    names = list(PATTERNS) + ["digit", "capital"]
    out = torch.zeros(n, T // block, len(names), dtype=torch.bool)
    for i in range(n):
        for b in range(T // block):
            chunk = bytes(x[i, b * block:(b + 1) * block].tolist())
            for j, pat in enumerate(PATTERNS.values()):
                out[i, b, j] = pat in chunk
            out[i, b, len(PATTERNS)] = any(48 <= c <= 57 for c in chunk)
            out[i, b, len(PATTERNS) + 1] = any(65 <= c <= 90 for c in chunk)
    return out, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    meta = json.load(open(a.stem + ".json"))
    args = SimpleNamespace(**meta["args"])
    vocab, batch_fn = make_task(args.task)
    model = Tore(build(args, vocab)).to(device).eval()
    model.load_state_dict(torch.load(a.stem + ".pt", map_location=device))
    cfg = model.cfg
    assert cfg.use_plasma and cfg.core in ("torus", "slots"), "this analysis needs a model with slots"
    B, K, laps = cfg.block, cfg.k_slots, cfg.n_laps
    nb = a.T // B
    b0 = nb // 4                                             # edits happen here, after a warm-up
    x, y = batch_fn(a.n, a.T, generator=torch.Generator().manual_seed(a.seed), split="val")
    chunk = 16
    r4 = lambda v: round(float(v), 4)

    @torch.no_grad()
    def losses(hook=None, record=False):
        """Loss in bits at every position (n, T); with record=True also the gate openings (n, nb, K)."""
        out, gates = [], []
        for i in range(0, a.n, chunk):
            model.core.record, model.core.trace = record, []
            logits = model(x[i:i + chunk].to(device), hook=hook)[0]
            out.append((F.cross_entropy(logits.transpose(1, 2), y[i:i + chunk].to(device), reduction="none") / math.log(2)).cpu())
            if record:
                tr = torch.stack([t.cpu() for t in model.core.trace])          # (nb * laps, chunk, K)
                gates.append(tr.reshape(nb, laps, tr.shape[1], K).amax(1).permute(1, 0, 2))
        model.core.record = False
        return (torch.cat(out), torch.cat(gates)) if record else torch.cat(out)

    base, G = losses(record=True)
    res = {"stem": a.stem, "T": a.T, "block": B, "slots": K, "loss_bits": r4(base.mean())}

    # --- gate dynamics
    res["all_or_none"] = r4(1 - ((G > 0.1) & (G < 0.9)).float().mean())
    res["mean_gate"] = r4(G.mean())
    res["write_rate"] = [r4(v) for v in (G > 0.5).float().mean((0, 1)).tolist()]
    keep = torch.cumprod(1 - G[:, b0:], dim=1)               # share of a slot's content still there
    half = (keep >= 0.5).sum(1).float() * B                  # bytes survived (cut off at the end of the text)
    res["half_life_bytes"] = [r4(v) for v in half.median(0).values.tolist()]
    res["half_life_limit_bytes"] = (nb - b0) * B
    res["slots_holding_over_128_bytes"] = int((half.median(0).values >= 128).sum())

    # --- what makes each gate open
    feats, names = block_features(x, B)
    assoc = torch.zeros(K, len(names))
    for j in range(len(names)):
        m = feats[:, :, j]
        if m.any() and (~m).any():
            assoc[:, j] = G[m].mean(0) - G[~m].mean(0)
    res["trigger_names"] = names
    res["triggers"] = [[r4(v) for v in row] for row in assoc.tolist()]
    res["top_trigger"] = [names[int(row.abs().argmax())] + ("+" if row[int(row.abs().argmax())] > 0 else "-") for row in assoc]

    # --- causal role: edit the plasma at block b0 and watch the loss afterwards
    horizons = {"0-3 blocks": (0, 4), "4-15 blocks": (4, 16), "16+ blocks": (16, nb - b0)}
    def effect(hook):
        d = (losses(hook) - base).reshape(a.n, nb, B).mean((0, 2))
        return {name: r4(d[b0 + lo:b0 + hi].mean()) for name, (lo, hi) in horizons.items() if hi > lo}
    w0 = model.w0.detach()
    def edit(kind, k=None):
        def hook(b, W):
            if b != b0:
                return W
            W = W.clone()
            donor = W.roll(1, dims=0) if kind == "transplant" else w0.expand_as(W)
            if k is None:
                return donor.clone()
            W[:, k] = donor[:, k]
            return W
        return hook
    res["whole_plasma_transplant"] = effect(edit("transplant"))
    res["whole_plasma_reset"] = effect(edit("reset"))
    res["slot_transplant"] = [effect(edit("transplant", k)) for k in range(K)]
    first = list(horizons)[0]
    res["slots_that_matter"] = int(sum(e[first] > 0.002 for e in res["slot_transplant"]))

    json.dump(res, open(a.stem + "_slots.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("stem", "loss_bits", "all_or_none", "mean_gate", "half_life_bytes",
                                          "slots_holding_over_128_bytes", "top_trigger", "whole_plasma_transplant",
                                          "whole_plasma_reset", "slots_that_matter")}))


if __name__ == "__main__":
    main()
