"""Confinement time: how long does the plasma keep what it holds, and can we read it?

Copyright (c) 2026 Yann Souetre. MIT License.

Example: python probe.py runs/long/z5_tore_s1 --T 256
Reads <stem>.json (arguments) and <stem>.pt (weights); writes <stem>_probe.json.

For every block b of 8 tokens it measures:
  model        accuracy of the model's own output on the tokens of block b
  probe_state  a linear probe on W_b decoding the true running state at the start of
               block b (is the state readable in the plasma?)
  probe_first  a linear probe on W_b decoding the very first token of the sequence
               (how long does one fact written into the plasma stay readable?)
  gate         mean opening of the confinement gate while writing block b
  update       relative change of the plasma, |W_{b+1} - W_b| / |W_b|

Survival = (accuracy - chance) / (1 - chance). A confinement time tau is the number
of tokens after which survival falls below 0.5. Probes are ridge classifiers fitted
on half of the sequences and scored on the other half, one probe per block.
"""
import argparse
import json
from types import SimpleNamespace

import torch

from tore.model import Tore
from tore.tasks import make_task
from train import build


def ridge_acc(X, Y, n_classes, lam=1.0):
    """Held-out accuracy of a ridge classifier (first half fits, second half scores)."""
    h = len(X) // 2
    mu = X[:h].mean(0)
    Xc = X - mu
    Yo = torch.nn.functional.one_hot(Y, n_classes).float()
    beta = torch.linalg.solve(Xc[:h].T @ Xc[:h] + lam * torch.eye(X.shape[1]),
                              Xc[:h].T @ (Yo[:h] - Yo[:h].mean(0)))
    return ((Xc @ beta).argmax(-1)[h:] == Y[h:]).float().mean().item()


def tau(surv, block, level=0.5, offset=0):
    """Tokens until survival first falls below `level` (linear interpolation). None = never."""
    for b in range(1, len(surv)):
        if surv[b] < level <= surv[b - 1]:
            frac = (surv[b - 1] - level) / (surv[b - 1] - surv[b])
            return round((b - 1 + frac + offset) * block, 1)
    return None


def leak(surv, lo, hi):
    """Mean share of survival lost per block between blocks lo and hi."""
    hi = min(hi, len(surv) - 1)
    if hi <= lo or surv[lo] <= 0.05:
        return None
    return round(1 - (max(surv[hi], 1e-3) / surv[lo]) ** (1 / (hi - lo)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=4321)
    a = ap.parse_args()

    meta = json.load(open(a.stem + ".json"))
    args = SimpleNamespace(**meta["args"])
    vocab, batch_fn = make_task(args.task)
    model = Tore(build(args, vocab)).eval()
    model.load_state_dict(torch.load(a.stem + ".pt", map_location="cpu"))
    B = model.cfg.block
    nb = a.T // B
    nb_train = max(meta["train_T"]) // B
    chance = 1 / vocab

    gates = []
    hook = model.core.gate.register_forward_hook(lambda m, i, o: gates.append(torch.sigmoid(o).mean().item()))
    g = torch.Generator().manual_seed(a.seed)
    x, y = batch_fn(a.n, a.T, generator=g)
    with torch.no_grad():
        parts = [model(x[i:i + 512]) for i in range(0, a.n, 512)]
    hook.remove()
    logits = torch.cat([p[0] for p in parts])
    W = torch.cat([p[1]["w_seq"] for p in parts])          # (n, nb, K, d): plasma read by block b
    feats = W.reshape(a.n, nb, -1)

    model_acc = (logits.argmax(-1) == y).float().reshape(a.n, nb, B).mean((0, 2)).tolist()
    # block 0 reads the constant w0, so probes start at block 1
    p_state = [None] + [ridge_acc(feats[:, b], y[:, b * B - 1], vocab) for b in range(1, nb)]
    p_first = [None] + [ridge_acc(feats[:, b], x[:, 0], vocab) for b in range(1, nb)]
    laps, calls = model.cfg.n_laps, len(parts)
    per_call = [sum(gates[c * nb * laps + k] for c in range(calls)) / calls for k in range(nb * laps)]
    gate = [sum(per_call[b * laps:(b + 1) * laps]) / laps for b in range(nb)]
    upd = ((W[:, 2:] - W[:, 1:-1]).norm(dim=(-2, -1)) / W[:, 1:-1].norm(dim=(-2, -1))).mean(0).tolist()

    surv = lambda acc: [max(0.0, (v - chance) / (1 - chance)) for v in acc]
    s_model, s_first = surv(model_acc), surv(p_first[1:])
    r4 = lambda v: [None if q is None else round(q, 4) for q in v]
    res = {
        "stem": a.stem, "T": a.T, "block": B, "train_blocks": nb_train, "chance": chance,
        "model": r4(model_acc), "probe_state": r4(p_state), "probe_first": r4(p_first),
        "gate": r4(gate), "update": r4(upd),
        "tau_output_tokens": tau(s_model, B, offset=0.5),
        "tau_fact_tokens": tau(s_first, B, offset=1),
        "leak_per_block_in_training_range": leak(s_model, 2, nb_train - 1),
        "leak_per_block_beyond": leak(s_model, nb_train - 1, 2 * nb_train - 1),
        "state_probe_mean": round(sum(p_state[1:]) / (nb - 1), 4),
    }
    json.dump(res, open(a.stem + "_probe.json", "w"), indent=1)
    show = lambda v: " ".join("  -- " if q is None else f"{q:5.2f}" for q in v[:: max(1, nb // 16)])
    for k in ("model", "probe_state", "probe_first", "gate", "update"):
        print(f"{k:12s}", show(res[k]))
    print({k: res[k] for k in ("tau_output_tokens", "tau_fact_tokens", "leak_per_block_in_training_range",
                               "leak_per_block_beyond", "state_probe_mean")})


if __name__ == "__main__":
    main()
