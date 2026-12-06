"""Roles of the persistent state on text: horizon, bytes served, what it knows, and targeted edits.

Copyright (c) 2026 Yann Souetre. MIT License.

Example: python slots_roles.py runs/enwik8/bytes_tore_v1b_s2
Reads <stem>.json and <stem>.pt (a run of train.py with --save); writes <stem>_roles.json (format 2).
Works for the slot models (tore, tore_v1, tore_v1b) and for the GRU control (no slots: whole-state measures only).

The model reads sequences of --T bytes; everything is measured in the second half, so that what is open at a
given point has been looked for at least T/2 bytes back.

Measures, on held-out text:
  foreign_state    loss added, block by block, after the state is replaced by that of another text
  by class         which kinds of bytes lose most when the whole state, or one slot, is replaced
  states           three things the text can be in at the start of a block:
                     template      a template {{ ... }} is open
                     template_far  a template has been open for at least FAR bytes, beyond what stacked local
                                   attention can see: only a memory can know it
                     link          a link [[ ... ]] is open
  probes           can each be read from the state (AUC of a linear probe), from the whole state and from each slot
  edits            a text where nothing is open receives, from a text where it is open: the whole state; the state
                   moved along one direction only (the difference between the mean open state and the mean closed
                   state); or one slot. Measured: the probability the model then gives
                   to the bytes typical of the open state (signature), and the loss added on all bytes (collateral).
                   Control: the same edit with a donor where nothing is open; the loss it adds is the damage done by
                   the edit itself, whatever it carries.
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

FAR = 96                                                     # bytes; stacked local attention reaches (16 - 1) x 6 = 90
STATES = {"template": dict(pair=(123, 125), signature=[125, 124], far=0),          # {{ }}; signature } and |
          "template_far": dict(pair=(123, 125), signature=[125, 124], far=FAR),
          "link": dict(pair=(91, 93), signature=[93], far=0)}                      # [[ ]]; signature ]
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
    """For each state, two (sequences, blocks) masks at the start of each block: open (for at least `far` bytes)
    and closed (nothing of that kind open). Counted from the start of the sequence."""
    n, T = x.shape
    opened = {k: torch.zeros(n, T // block, dtype=torch.bool) for k in STATES}
    closed = {k: torch.zeros(n, T // block, dtype=torch.bool) for k in STATES}
    for i in range(n):
        row = x[i].tolist()
        depth = {k: 0 for k in STATES}
        since = {k: 0 for k in STATES}
        for t in range(T):
            if t % block == 0:
                for k, s in STATES.items():
                    opened[k][i, t // block] = depth[k] > 0 and t - since[k] >= s["far"]
                    closed[k][i, t // block] = depth[k] == 0
            if t:
                for k, s in STATES.items():
                    if row[t - 1] == row[t] == s["pair"][0]:
                        if depth[k] == 0:
                            since[k] = t - 1
                        depth[k] += 1
                    elif row[t - 1] == row[t] == s["pair"][1]:
                        depth[k] = max(0, depth[k] - 1)
    return opened, closed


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
    t = ytr.double() * 2 - 1
    Z = (Xtr - mu) / sd
    w = torch.linalg.solve(Z.T @ Z + len(Z) * torch.eye(Z.shape[1], dtype=torch.double), Z.T @ (t - t.mean()))
    return round(auc(((Xte - mu) / sd) @ w, yte), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=779)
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
    slots = cfg.core != "gru"
    B, n, chunk = cfg.block, a.n, 16
    g = torch.Generator().manual_seed(a.seed)
    x, y = batch_fn(n, a.T, generator=g, split="val")
    x, y = x.cpu(), y.cpu()
    nb = a.T // B
    w0 = nb // 2                                             # first block of the half that is analysed
    names = list(STATES)
    r4 = lambda v: round(float(v), 4)
    r5 = lambda v: round(float(v), 5)

    @torch.no_grad()
    def run(edit=None, keep=False):
        """Loss in bits (n, T) and probability given to each state's signature bytes (n, T, states).
        edit = (block, fn): fn(i, W) returns the state that the sequences i, i+1, ... read at that block.
        keep=True also returns the state read by every block from w0 on (n, nb - w0, units, d)."""
        out_l, out_p, out_s = [], [], []
        for i in range(0, n, chunk):
            rec = []
            def hook(b, W):
                if keep and b >= w0:
                    rec.append(W.cpu())
                return edit[1](i, W) if edit is not None and b == edit[0] else W
            lp = F.log_softmax(model(x[i:i + chunk].to(device), hook=hook)[0].float(), -1).cpu()
            out_l.append(-lp.gather(-1, y[i:i + chunk, :, None])[..., 0] / math.log(2))
            out_p.append(torch.stack([lp[..., STATES[k]["signature"]].exp().sum(-1) for k in names], -1))
            if keep:
                out_s.append(torch.stack(rec, 1))
        return torch.cat(out_l), torch.cat(out_p), (torch.cat(out_s) if keep else None)

    def transplant(donor, unit=None):
        """Every sequence gets its row of `donor` (n, units, d): the whole state, or one unit of it."""
        def fn(i, W):
            dn = donor[i:i + chunk].to(W.device, W.dtype)
            if unit is None:
                return dn
            W = W.clone()
            W[:, unit] = dn[:, unit]
            return W
        return fn

    def along(donor, v):
        """Replace only the component of the state along the direction v by that of the donor."""
        def fn(i, W):
            vv = v.to(W.device, W.dtype)
            cur = W.flatten(1)
            step = ((donor[i:i + chunk].to(W.device, W.dtype).flatten(1) - cur) @ vv) / (vv @ vv)
            return (cur + step[:, None] * vv).reshape(W.shape)
        return fn

    readers = [blk.cross for blk in model.high if blk.cross is not None and blk.cross.top]
    for c in readers:
        c.record, c.counts = True, None
    base_l, base_p, S = run(keep=True)
    for c in readers:
        c.record = False
    U, d = S.shape[2:]
    init = (model.w0.detach().cpu() if slots else torch.zeros(1, U, d)).expand(n, U, d)
    other = S[torch.arange(n).roll(1), 0]                    # the state of another text at block w0
    res = {"format": 2, "stem": a.stem, "variant": meta["variant"], "T": a.T, "block": B, "units": U, "sequences": n,
           "loss_bits": r4(base_l[:, w0 * B:].mean()), "edit_block": w0, "far_bytes": FAR}

    if readers:                                              # bottleneck models: share of the reads that go to each slot
        res["read_share"] = [[r4(v) for v in (c.counts / c.counts.sum()).tolist()] for c in readers]

    # --- how long does a foreign state hurt?
    def curve(l):
        c = (l - base_l).reshape(n, nb, B).mean((0, 2))[w0:]
        return {"by_block": [r4(v) for v in c[:16]], "blocks_0_3": r4(c[:4].mean()), "blocks_4_15": r4(c[4:16].mean()),
                "blocks_16_plus": r4(c[16:].mean()),
                "blocks_to_half": int((c < c[0] / 2).nonzero()[0]) if (c < c[0] / 2).any() else None}
    foreign = run((w0, transplant(other)))[0]
    res["foreign_state"] = curve(foreign)
    res["reset_state"] = curve(run((w0, transplant(init)))[0])

    # --- which bytes lose most? (4 blocks after the edit)
    win = slice(w0 * B, (w0 + 4) * B)
    cls = byte_class(y)[:, win]
    def by_class(l):
        dl = (l - base_l)[:, win]
        return [r4(dl[cls == j].mean()) if (cls == j).any() else None for j in range(len(CLASSES))]
    res["classes"] = CLASSES
    res["class_share"] = [r4((cls == j).float().mean()) for j in range(len(CLASSES))]
    res["class_base_loss"] = [r4(base_l[:, win][cls == j].mean()) if (cls == j).any() else None for j in range(len(CLASSES))]
    res["foreign_state_by_class"] = by_class(foreign)
    if slots:
        per_slot = [run((w0, transplant(other, k)))[0] for k in range(U)]
        res["slot_by_class"] = [by_class(l) for l in per_slot]
        res["slot_loss_added"] = [r4((l - base_l)[:, win].mean()) for l in per_slot]

    # --- what does the state know, and what do targeted edits do?
    opened, closed = open_states(x, B)
    half, be = n // 2, w0 + (nb - w0) // 2                   # probes: train on the first half of the sequences; edits at block be
    span = slice(be * B, (be + 2) * B)
    res["states"] = {}
    for j, name in enumerate(names):
        pos = opened[name][:, w0:nb - 2].nonzero()           # (sequence, block - w0) where it is open
        neg = closed[name][:, w0:nb - 2].nonzero()
        e = {"share_open": r5(opened[name][:, w0:].float().mean()), "open_cases": len(pos)}
        res["states"][name] = e
        if len(pos) < 16 or len(neg) < 16:
            continue
        neg = neg[torch.randperm(len(neg), generator=g)[:6000]]
        e["signature_prob_when_open"] = r5(torch.stack([base_p[i, (b + w0) * B:(b + w0 + 2) * B, j].mean()
                                                        for i, b in pos[:2000].tolist()]).mean())
        direction = None
        tr_p, te_p, tr_n, te_n = pos[pos[:, 0] < half], pos[pos[:, 0] >= half], neg[neg[:, 0] < half], neg[neg[:, 0] >= half]
        if min(len(tr_p), len(te_p), len(tr_n), len(te_n)) >= 10:
            tr, te = torch.cat([tr_p, tr_n]), torch.cat([te_p, te_n])
            ytr = torch.arange(len(tr)) < len(tr_p)
            yte = torch.arange(len(te)) < len(te_p)
            feats = lambda idx, k=None: (S[idx[:, 0], idx[:, 1]] if k is None else S[idx[:, 0], idx[:, 1], k]).reshape(len(idx), -1)
            Xtr = feats(tr)
            e["auc_whole_state"] = probe(Xtr, ytr, feats(te), yte)
            direction = Xtr[ytr].mean(0) - Xtr[~ytr].mean(0)          # the reading direction of a probe is not a writing direction
            if slots:
                e["auc_by_slot"] = [probe(feats(tr, k), ytr, feats(te, k), yte) for k in range(U)]
        rec = closed[name][:, be].nonzero()[:, 0]            # recipients: nothing open at block be
        if len(rec) < 8:
            continue
        def donors(cases):                                   # every recipient gets the state of one case; the others keep theirs
            dn = S[:, be - w0].clone()
            pick = cases[torch.arange(len(rec)) % len(cases)]
            dn[rec] = S[pick[:, 0], pick[:, 1]]
            return dn
        d_open, d_closed = donors(pos), donors(neg)
        def measure(fn):
            l, p, _ = run((be, fn))
            return {"signature_prob_change": r5((p[rec][:, span, j] - base_p[rec][:, span, j]).mean()),
                    "loss_added": r4((l[rec][:, span] - base_l[rec][:, span]).mean())}
        ed = {"block": be, "recipients": len(rec), "signature_prob_when_closed": r5(base_p[rec][:, span, j].mean()),
              "whole_from_open": measure(transplant(d_open)), "whole_from_closed": measure(transplant(d_closed))}
        if direction is not None:
            ed["direction_from_open"] = measure(along(d_open, direction))
            ed["direction_from_closed"] = measure(along(d_closed, direction))
        if slots:
            ed["slot_from_open"] = [measure(transplant(d_open, k)) for k in range(U)]
            if "auc_by_slot" in e:
                k = max(range(U), key=lambda k: e["auc_by_slot"][k])
                ed["best_probe_slot"] = k
                ed["best_probe_slot_from_closed"] = measure(transplant(d_closed, k))
        e["edit"] = ed

    json.dump(res, open(a.stem + "_roles.json", "w"), indent=1)
    print(json.dumps({"stem": a.stem, "loss_bits": res["loss_bits"],
                      "foreign_state": {k: v for k, v in res["foreign_state"].items() if k != "by_block"},
                      "states": {k: {q: v[q] for q in ("open_cases", "auc_whole_state") if q in v}
                                 for k, v in res["states"].items()}}))


if __name__ == "__main__":
    main()
