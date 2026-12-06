"""Roles of the persistent state on text: horizon, bytes served, what it knows, and targeted edits.

Copyright (c) 2026 Yann Souetre. MIT License.

Example: python slots_roles.py runs/enwik8/bytes_tore_v1b_s2 --T 1024
Reads <stem>.json and <stem>.pt (a run of train.py with --save); writes <stem>_roles.json.
Works for the slot models (tore, tore_v1, tore_v1b) and for the GRU control (whole state only).

Measures, on held-out text:
  foreign_state    loss added, block by block, after the state is replaced by that of another text
  by class         which kinds of bytes lose most when the whole state, or one slot, is replaced
  probes           can "a template {{ is open" or "a link [[ is open" be read from the state, and from which slot
  targeted edit    give a text where nothing is open the slot of a text where a template (or link) is open:
                   does the model start predicting the closing byte, and at what cost for the other bytes?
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

OPEN = {"template": (123, 125), "link": (91, 93)}            # {{ }} and [[ ]]
CLASSES = ["letter", "digit", "space", "newline", "tag <>", "bracket []", "brace {}", "pipe or equals", "quote",
           "ampersand or semicolon", "other punctuation", "non-ASCII"]


def byte_class(y):
    isin = lambda vals: torch.isin(y, torch.tensor(vals))
    c = torch.full_like(y, 10)
    c[((y >= 65) & (y <= 90)) | ((y >= 97) & (y <= 122))] = 0
    c[(y >= 48) & (y <= 57)] = 1
    c[y == 32] = 2
    c[y == 10] = 3
    for j, vals in ((4, [60, 62]), (5, [91, 93]), (6, [123, 125]), (7, [124, 61]), (8, [39, 34]), (9, [38, 59])):
        c[isin(vals)] = j
    c[y >= 128] = 11
    return c


def open_states(x, block):
    """(sequences, blocks, 2): at the start of each block, is a template or a link open? Counted from the
    start of the sequence, so something opened before the sequence began is missed."""
    n, T = x.shape
    pairs = [((o, o), (c, c)) for o, c in OPEN.values()]
    out = torch.zeros(n, T // block, len(pairs), dtype=torch.bool)
    for i in range(n):
        row, depth = x[i].tolist(), [0] * len(pairs)
        for t in range(T):
            if t % block == 0:
                for j in range(len(pairs)):
                    out[i, t // block, j] = depth[j] > 0
            if t:
                seen = (row[t - 1], row[t])
                for j, (op, cl) in enumerate(pairs):
                    depth[j] = depth[j] + 1 if seen == op else max(0, depth[j] - 1) if seen == cl else depth[j]
    return out


def auc(score, label):
    """Area under the ROC curve: 0.5 is chance, 1 is perfect."""
    ranks = torch.empty_like(score)
    ranks[score.argsort()] = torch.arange(1, len(score) + 1, dtype=score.dtype)
    pos = int(label.sum())
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos)))


def probe(Xtr, ytr, Xte, yte):
    """Ridge probe trained on half of the sequences, scored by AUC on the other half."""
    Xtr, Xte = Xtr.double(), Xte.double()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    t = ytr.double() * 2 - 1
    w = torch.linalg.solve(Xtr.T @ Xtr + len(Xtr) * torch.eye(Xtr.shape[1], dtype=torch.double), Xtr.T @ (t - t.mean()))
    return round(auc(Xte @ w, yte), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=778)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    meta = json.load(open(a.stem + ".json"))
    args = SimpleNamespace(**meta["args"])
    vocab, batch_fn = make_task(args.task)
    model = Tore(build(args, vocab)).to(device).eval()
    model.load_state_dict(torch.load(a.stem + ".pt", map_location=device))
    cfg = model.cfg
    assert cfg.use_plasma, "this analysis needs a model with a persistent state"
    slots = cfg.core != "gru"                                # the GRU state has no slots: whole-state measures only
    B, n, chunk = cfg.block, a.n, 16
    x, y = batch_fn(n, a.T, generator=torch.Generator().manual_seed(a.seed), split="val")
    x, y = x.cpu(), y.cpu()
    closers = torch.tensor([c for _, c in OPEN.values()])
    r4 = lambda v: round(float(v), 4)

    @torch.no_grad()
    def run(edit=None, keep=False):
        """Loss in bits (n, T) and probability given to each closing byte (n, T, 2).
        edit = (block, donor states (n, units, d), unit or None): at that block every sequence gets the donor state,
        or only one unit of it. keep=True also returns the state read by every block (n, blocks, units, d)."""
        out_l, out_p, out_s = [], [], []
        for i in range(0, n, chunk):
            rec = []
            def hook(b, W):
                if keep:
                    rec.append(W.cpu())
                if edit is not None and b == edit[0]:
                    donor = edit[1][i:i + chunk].to(W.device, W.dtype)
                    if edit[2] is None:
                        return donor
                    W = W.clone()
                    W[:, edit[2]] = donor[:, edit[2]]
                return W
            lp = F.log_softmax(model(x[i:i + chunk].to(device), hook=hook)[0].float(), -1).cpu()
            out_l.append(-lp.gather(-1, y[i:i + chunk, :, None])[..., 0] / math.log(2))
            out_p.append(lp[..., closers].exp())
            if keep:
                out_s.append(torch.stack(rec, 1))
        return torch.cat(out_l), torch.cat(out_p), (torch.cat(out_s) if keep else None)

    base_l, base_p, S = run(keep=True)
    nb, U, d = S.shape[1:]
    b0 = nb // 4
    init = (model.w0.detach().cpu() if slots else torch.zeros(1, U, d)).expand(n, U, d)
    other = S[torch.arange(n).roll(1), b0]                   # the state of another text at block b0
    res = {"stem": a.stem, "variant": meta["variant"], "T": a.T, "block": B, "units": U, "sequences": n,
           "loss_bits": r4(base_l.mean()), "edit_block": b0}

    # --- how long does a foreign state hurt?
    def curve(l):
        c = (l - base_l).reshape(n, nb, B).mean((0, 2))[b0:]
        return {"by_block": [r4(v) for v in c[:16]], "blocks_16_plus": r4(c[16:].mean()),
                "blocks_to_half": int((c < c[0] / 2).nonzero()[0]) if (c < c[0] / 2).any() else None}
    foreign = run((b0, other, None))[0]
    res["foreign_state"] = curve(foreign)
    res["reset_state"] = curve(run((b0, init, None))[0])

    # --- which bytes lose most? (next 4 blocks after the edit)
    win = slice(b0 * B, (b0 + 4) * B)
    cls = byte_class(y)[:, win]
    def by_class(l):
        dl = (l - base_l)[:, win]
        return [r4(dl[cls == j].mean()) if (cls == j).any() else None for j in range(len(CLASSES))]
    res["classes"] = CLASSES
    res["class_share"] = [r4((cls == j).float().mean()) for j in range(len(CLASSES))]
    res["class_base_loss"] = [r4(base_l[:, win][cls == j].mean()) if (cls == j).any() else None for j in range(len(CLASSES))]
    res["foreign_state_by_class"] = by_class(foreign)
    if slots:
        per_slot = [run((b0, other, k))[0] for k in range(U)]
        res["slot_by_class"] = [by_class(l) for l in per_slot]
        res["slot_loss_added"] = [r4((l - base_l)[:, win].mean()) for l in per_slot]

    # --- what does the state know, and what does a targeted edit do?
    lab, half, w0 = open_states(x, B), n // 2, 4            # blocks before w0 are left out (warm-up)
    res["open"] = {}
    for j, name in enumerate(OPEN):
        e = {"share_open": r4(lab[:, w0:, j].float().mean())}
        res["open"][name] = e
        ytr, yte = lab[:half, w0:, j].reshape(-1), lab[half:, w0:, j].reshape(-1)
        if min(int(ytr.sum()), int((~ytr).sum()), int(yte.sum()), int((~yte).sum())) >= 20:
            e["auc_whole_state"] = probe(S[:half, w0:].reshape(len(ytr), -1), ytr, S[half:, w0:].reshape(len(yte), -1), yte)
            if slots:
                e["auc_by_slot"] = [probe(S[:half, w0:, k].reshape(len(ytr), -1), ytr,
                                          S[half:, w0:, k].reshape(len(yte), -1), yte) for k in range(U)]
        ok = [b for b in range(w0, nb - 2) if int((~lab[:, b, j]).sum()) >= 8]
        b = max(ok, key=lambda b: int(lab[:, b, j].sum()), default=None)
        if b is None or int(lab[:, b, j].sum()) < 8:
            continue
        pos, neg = lab[:, b, j].nonzero()[:, 0], (~lab[:, b, j]).nonzero()[:, 0]
        src_open, src_closed = torch.arange(n), torch.arange(n)
        src_open[neg] = pos[torch.arange(len(neg)) % len(pos)]       # recipients get the state of a text where it is open
        src_closed[neg] = neg.roll(1)                                # control: the state of another text where it is not
        span = slice(b * B, (b + 2) * B)
        def measure(src, unit):
            l, p, _ = run((b, S[src, b], unit))
            return {"closer_prob_change": round(float((p[neg][:, span, j] - base_p[neg][:, span, j]).mean()), 5),
                    "loss_added": r4((l[neg][:, span] - base_l[neg][:, span]).mean())}
        ed = {"block": b, "recipients": len(neg), "donors": len(pos),
              "closer_prob_when_closed": round(float(base_p[neg][:, span, j].mean()), 5),
              "closer_prob_when_open": round(float(base_p[pos][:, span, j].mean()), 5),
              "whole_from_open": measure(src_open, None), "whole_from_closed": measure(src_closed, None)}
        if slots:
            ed["slot_from_open"] = [measure(src_open, k) for k in range(U)]
            if "auc_by_slot" in e:
                k = max(range(U), key=lambda k: e["auc_by_slot"][k])
                ed["best_probe_slot"] = k
                ed["best_probe_slot_from_closed"] = measure(src_closed, k)
        e["edit"] = ed

    json.dump(res, open(a.stem + "_roles.json", "w"), indent=1)
    print(json.dumps({"stem": a.stem, "loss_bits": res["loss_bits"], "foreign_state": res["foreign_state"],
                      "open": {k: {q: v[q] for q in ("share_open", "auc_whole_state") if q in v} for k, v in res["open"].items()}}))


if __name__ == "__main__":
    main()
