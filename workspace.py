"""Working-memory battery: does the persistent state of a model behave like a workspace?

Copyright (c) 2026 Yann Souetre. MIT License.

Example: python workspace.py --variant tore_v1 --seed 0 --out runs/workspace
Writes <out>/bind_<variant>_s<seed>.json (all measurements), .csv (training log) and .pt (weights).

The task. Key-value pairs are shown among filler ("key 3 holds value 11"), together with pairs on
distractor keys that are never asked about. After a delay of pure filler, queries ask for the value
of a key ("same") or for that value plus one ("next"). Attention is local and the delay is longer
than its reach, so the answer can only come from the persistent state.

The battery (criteria listed in docs/ROADMAP.md):
  behaviour     accuracy by load, by delay, by order of presentation
  broadcast     "next" queries on keys that were only ever trained with "same" queries
  readout       linear probes from the state to the value held for each key
  structure     the same probes on single slots: is each item in one place, and addressed by what?
  selectivity   are distractor values kept in the state?
  causal role   move one key's content from another sequence into the state: does the answer follow?
  maintenance   inject a whole state at the start of a long delay: does it still drive the answers?
  ignition      fade one value in and out at the input: is storage gradual or all-or-none?
  gate          how far the gate opens on useful pairs, distractor pairs and filler
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from tore.model import Tore, variants

NK, NV, NF = 8, 16, 16                       # keys, values, filler tokens
KEY0, DKEY0, VAL0, FIL0 = 0, NK, 2 * NK, 2 * NK + NV
QRY0 = FIL0 + NF                             # two query-type tokens: "same", "next"
VOCAB = QRY0 + 2
BLOCK, P, Q = 8, 32, 32                      # block size, presentation length, query length
NQ = Q // 2
HELD = NK // 2                               # keys >= HELD are never trained with "next" queries


def gen(n, D=32, m=(1, 6), nd=(0, 3), g=None, held_out=False):
    """Returns tokens x, targets y (-100 where nothing is asked) and a description of each sequence."""
    T = P + D + Q
    rnd = lambda *s: torch.rand(*s, generator=g)
    ri = lambda hi, *s: torch.randint(0, hi, s, generator=g)
    m_i = ri(m[1] - m[0] + 1, n) + m[0]
    nd_i = ri(nd[1] - nd[0] + 1, n) + nd[0]
    present = rnd(n, NK).argsort(1).argsort(1) < m_i[:, None]
    dpresent = rnd(n, NK).argsort(1).argsort(1) < nd_i[:, None]
    val, dval = ri(NV, n, NK), ri(NV, n, NK)
    slot = rnd(n, 2 * NK).argsort(1)                         # one pair position per key and per distractor key
    x = ri(NF, n, T) + FIL0
    ar = torch.arange(NK)
    for pres, ids, vals, sl in ((present, KEY0 + ar, val, slot[:, :NK]), (dpresent, DKEY0 + ar, dval, slot[:, NK:])):
        pos = 2 * sl
        x.scatter_(1, pos, torch.where(pres, ids.expand(n, -1), x.gather(1, pos)))
        x.scatter_(1, pos + 1, torch.where(pres, VAL0 + vals, x.gather(1, pos + 1)))
    order = torch.where(present, slot[:, :NK], torch.full_like(slot[:, :NK], 99)).argsort(1).argsort(1)
    qkey = torch.multinomial(present.float(), NQ, replacement=True, generator=g)
    qtype = torch.where(qkey >= HELD, torch.full((n, NQ), int(held_out)), ri(2, n, NQ))
    qpos = P + D + 2 * torch.arange(NQ) + 1                  # the answer is read where the key token is
    x[:, qpos - 1] = QRY0 + qtype
    x[:, qpos] = KEY0 + qkey
    y = torch.full((n, T), -100)
    y[:, qpos] = VAL0 + (val.gather(1, qkey) + qtype) % NV
    return x, y, dict(present=present, val=val, dpresent=dpresent, dval=dval, slot=slot, order=order,
                      qkey=qkey, qtype=qtype, qpos=qpos, m=m_i, D=D)


def with_values(x, y, meta, new_val):
    """The same sequence with other values for the keys (for swap experiments)."""
    x2, y2 = x.clone(), y.clone()
    pos = 2 * meta["slot"][:, :NK] + 1
    x2.scatter_(1, pos, torch.where(meta["present"], VAL0 + new_val, x2.gather(1, pos)))
    y2[:, meta["qpos"]] = VAL0 + (new_val.gather(1, meta["qkey"]) + meta["qtype"]) % NV
    return x2, y2


@torch.no_grad()
def run(model, x, device, hook=None, embeds=None, bs=512):
    """Logits at the query positions are all we need; hook(b, state, rows) may edit the state."""
    out = []
    for i in range(0, len(x), bs):
        rows = slice(i, i + bs)
        h = None if hook is None else (lambda b, W, rows=rows: hook(b, W, rows))
        e = None if embeds is None else embeds[rows].to(device)
        out.append(model(x[rows].to(device), hook=h, embeds=e)[0].cpu())
    return torch.cat(out)


def score(logits, y, meta, sel=None):
    """Share of queries answered right (optionally only the queries selected by `sel`)."""
    qp = meta["qpos"]
    ok = logits[:, qp].argmax(-1) == y[:, qp]
    return (ok if sel is None else ok[sel]).float().mean().item()


def state_at(model, x, device, block):
    """The state that block `block` reads, for every sequence: (n, slots, d). None without a state."""
    got = []
    def hook(b, W, rows):
        if b == block:
            got.append(W.detach().cpu())
        return W
    run(model, x, device, hook=hook)
    return torch.cat(got) if got else None


def ridge(X, Y, C, lam=10.0):
    mu = X.mean(0)
    Xc = X - mu
    Yo = F.one_hot(Y, C).float()
    beta = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(X.shape[1]), Xc.T @ (Yo - Yo.mean(0)))
    return mu, beta


def probe_acc(X, Y, C):
    """Held-out accuracy of a ridge classifier (first half fits, second half scores) and its weights."""
    h = len(X) // 2
    if h < 20:
        return float("nan"), None
    mu, beta = ridge(X[:h], Y[:h], C)
    return (((X[h:] - mu) @ beta).argmax(-1) == Y[h:]).float().mean().item(), beta


def battery(model, device, n, seed):
    g = torch.Generator().manual_seed(10_000 + seed)
    r4 = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 4)
    res = {"chance": 1 / NV}
    has_state = model.cfg.use_plasma
    slots = has_state and model.cfg.core in ("torus", "slots")

    # --- behaviour
    x, y, me = gen(n, g=g)
    res["accuracy"] = r4(score(run(model, x, device), y, me))
    res["by_delay"] = {}
    for D in (32, 64, 128, 256):
        xd, yd, md = gen(n // 2, D=D, g=g)
        res["by_delay"][str(D)] = r4(score(run(model, xd, device), yd, md))
    res["by_load"] = {}
    for m in range(1, NK + 1):
        xl, yl, ml = gen(n // 4, m=(m, m), g=g)
        res["by_load"][str(m)] = r4(score(run(model, xl, device), yl, ml))
    xo, yo, mo = gen(n, m=(NK, NK), g=g)                       # overload: which items are lost?
    okq = run(model, xo, device)[:, mo["qpos"]].argmax(-1) == yo[:, mo["qpos"]]
    rank = mo["order"].gather(1, mo["qkey"])
    res["by_order_at_full_load"] = [r4(okq[rank == j].float().mean().item()) for j in range(NK)]
    xh, yh, mh = gen(n, g=g, held_out=True)                    # broadcast: unseen (key, query type) pairs
    lh = run(model, xh, device)
    res["broadcast_held_out"] = r4(score(lh, yh, mh, sel=mh["qkey"] >= HELD))
    res["broadcast_trained"] = r4(score(lh, yh, mh, sel=mh["qkey"] < HELD))
    if not has_state:
        return res

    # --- readout and structure, on the state the first query block reads
    bq = (P + 32) // BLOCK
    S = state_at(model, x, device, bq)                         # (n, slots, d)
    flat = S.reshape(n, -1)
    n_slots = S.shape[1]
    full, betas, per_slot = [], [], torch.full((n_slots, NK), float("nan"))
    for k in range(NK):
        rows = me["present"][:, k]
        a, beta = probe_acc(flat[rows], me["val"][rows, k], NV)
        full.append(a)
        betas.append(beta)
        for s in range(n_slots):
            per_slot[s, k] = probe_acc(S[rows, s], me["val"][rows, k], NV)[0]
    res["readout"] = r4(sum(full) / NK)
    dis = [probe_acc(flat[me["dpresent"][:, k]], me["dval"][me["dpresent"][:, k], k], NV)[0] for k in range(NK)]
    res["readout_distractors"] = r4(sum(dis) / NK)
    res["selectivity"] = r4((res["readout"] - res["readout_distractors"]) / (res["readout"] - 1 / NV)) if res["readout"] - 1 / NV > 0.05 else None
    by_order = torch.full((n_slots, 4), float("nan"))          # value of the j-th item shown, per slot
    for j in range(4):
        rows = me["m"] > j
        kj = (me["order"] == j).float().argmax(1)
        vj = me["val"].gather(1, kj[:, None])[:, 0]
        for s in range(n_slots):
            by_order[s, j] = probe_acc(S[rows, s], vj[rows], NV)[0]
    res["slot_by_key"] = [[r4(v) for v in row] for row in per_slot.tolist()]
    res["slot_by_order"] = [[r4(v) for v in row] for row in by_order.tolist()]
    # share of the readable content that sits in the single best slot (1 = one item, one slot)
    readable = res["readout"] - 1 / NV > 0.05                  # ratios mean nothing if nothing is readable
    res["localisation_by_key"] = r4(((per_slot.max(0).values - 1 / NV) / (torch.tensor(full) - 1 / NV).clamp(min=1e-6)).mean()) if readable else None
    res["localisation_by_order"] = r4((by_order.max(0).values.mean() - 1 / NV) / (res["readout"] - 1 / NV)) if readable else None

    # --- causal role: move the content of one key from another sequence into the state
    shift = torch.randint(1, NV, (n, NK), generator=g)
    xb, yb = with_values(x, y, me, (me["val"] + shift) % NV)
    Sb = state_at(model, xb, device, bq)
    kstar = me["qkey"][:, 0]
    target = me["qkey"] == kstar[:, None]
    basis = [torch.linalg.qr(b)[0] if b is not None else None for b in betas]
    def swap_subspace(b, W, rows):
        if b != bq:
            return W
        sa, sb = S[rows].reshape(-1, flat.shape[1]), Sb[rows].reshape(-1, flat.shape[1])
        out = sa.clone()
        for k in range(NK):
            pick = kstar[rows] == k
            if basis[k] is not None and pick.any():
                out[pick] += ((sb[pick] - sa[pick]) @ basis[k]) @ basis[k].T
        return out.reshape(W.shape).to(W.device)
    def report(logits):
        qp = me["qpos"]
        pred = logits[:, qp].argmax(-1)
        return {"target_follows_donor": r4((pred == yb[:, qp])[target].float().mean().item()),
                "target_keeps_own": r4((pred == y[:, qp])[target].float().mean().item()),
                "others_unchanged": r4((pred == y[:, qp])[~target].float().mean().item())}
    res["swap_subspace"] = report(run(model, x, device, hook=swap_subspace))
    res["swap_whole_state"] = r4(score(run(model, x, device, hook=lambda b, W, rows: Sb[rows].to(W.device) if b == bq else W), yb, me))
    if slots:
        best = per_slot.nan_to_num(0).argmax(0)                # best slot for each key
        def swap_slot(b, W, rows):
            if b != bq:
                return W
            out = S[rows].clone()
            idx = torch.arange(out.shape[0])
            s_idx = best[kstar[rows]]
            out[idx, s_idx] = Sb[rows][idx, s_idx]
            return out.to(W.device)
        res["swap_best_slot"] = report(run(model, x, device, hook=swap_slot))

    # --- maintenance: a state injected at the start of a long delay, never refreshed
    res["injection_survival"] = {}
    for D in (32, 128, 256):
        xi, yi, mi = gen(n // 2, D=D, g=g)
        xj, yj = with_values(xi, yi, mi, (mi["val"] + torch.randint(1, NV, (n // 2, NK), generator=g)) % NV)
        b0 = P // BLOCK
        Sj = state_at(model, xj, device, b0)
        li = run(model, xi, device, hook=lambda b, W, rows: Sj[rows].to(W.device) if b == b0 else W)
        res["injection_survival"][str(D)] = {"follows_injected": r4(score(li, yj, mi)), "keeps_own": r4(score(li, yi, mi))}

    # --- ignition: fade one value in at the input
    with torch.no_grad():
        E = model.tok(x.to(device)).cpu()
        Ef = model.tok((torch.randint(0, NF, (n,), generator=g) + FIL0).to(device)).cpu()
    rows_i = torch.arange(n)
    vpos = 2 * me["slot"][rows_i, kstar] + 1
    curve, mid = [], []
    for alpha in [i / 10 for i in range(11)]:
        Ea = E.clone()
        Ea[rows_i, vpos] = alpha * E[rows_i, vpos] + (1 - alpha) * Ef
        lg = run(model, x, device, embeds=Ea)[:, me["qpos"]]
        p = lg.softmax(-1).gather(2, y[:, me["qpos"]][..., None])[..., 0]
        p_trial = (p * target).sum(1) / target.sum(1)
        ok = (lg.argmax(-1) == y[:, me["qpos"]])[target].float().mean().item()
        curve.append(r4(ok))
        mid.append(((p_trial > 0.2) & (p_trial < 0.8)).float().mean().item())
    res["ignition_curve"] = curve
    lo, hi = curve[0], curve[-1]
    cross = lambda f: next((i / 10 for i, v in enumerate(curve) if v >= lo + f * (hi - lo)), 1.0)
    res["ignition_width"] = r4(cross(0.9) - cross(0.1))        # share of the input range the transition takes
    half = min(range(11), key=lambda i: abs(curve[i] - (lo + hi) / 2))
    res["ignition_all_or_none"] = r4(1 - mid[half])            # 1 = trials are either stored or not

    # --- gate: how far it opens on useful pairs, distractor pairs and filler
    if slots:
        core = model.core
        core.record, core.trace = True, []
        nsub = min(n, 512)
        run(model, x[:nsub], device)
        core.record = False
        laps = model.cfg.n_laps
        nb = x.shape[1] // BLOCK
        tr = torch.stack([t.cpu() for t in core.trace]).reshape(nb, laps, nsub, -1)
        peak = tr.amax(dim=(1, 3)).T                            # (sequences, blocks): widest slot opening
        blk = lambda pres, sl: torch.zeros(nsub, P // BLOCK).scatter_add_(1, sl // 4, pres.float()) > 0
        useful = blk(me["present"][:nsub], me["slot"][:nsub, :NK])
        distract = blk(me["dpresent"][:nsub], me["slot"][:nsub, NK:]) & ~useful
        pres_part, delay_part = peak[:, :P // BLOCK], peak[:, P // BLOCK:(P + 32) // BLOCK]
        res["gate"] = {"useful_pairs": r4(pres_part[useful].mean().item()),
                       "distractor_pairs_only": r4(pres_part[distract].mean().item()) if distract.any() else None,
                       "filler_only": r4(torch.cat([pres_part[~useful & ~distract], delay_part.flatten()]).mean().item())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="tore_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bsz", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--k_slots", type=int, default=8)
    ap.add_argument("--n_laps", type=int, default=0, help="0 = 2 for Tore v0, 1 for Tore v1")
    ap.add_argument("--n_eval", type=int, default=8192)
    ap.add_argument("--out", default="runs/workspace")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    laps = a.n_laps or (1 if a.variant.startswith("tore_v1") else 2)
    cfg = variants(vocab_size=VOCAB, d_model=a.d_model, n_head=4, n_low=2, n_high=2, k_slots=a.k_slots,
                   n_laps=laps, block=BLOCK, window=BLOCK)[a.variant]
    model = Tore(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / a.steps))
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"bind_{a.variant}_s{a.seed}")
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    with open(stem + ".csv", "w") as log:
        log.write("step,loss,accuracy,seconds\n")
        for step in range(a.steps):
            for grp in opt.param_groups:
                grp["lr"] = a.lr * sched(step)
            x, y, _ = gen(a.bsz, D=32 if step % 2 else 64, g=g)
            loss = model(x.to(device), y.to(device))[1]["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (step + 1) % 200 == 0 or step == 0:
                xe, ye, me = gen(512, g=torch.Generator().manual_seed(1))
                model.eval()
                acc = score(run(model, xe, device), ye, me)
                model.train()
                log.write(f"{step + 1},{loss.item():.4f},{acc:.4f},{time.time() - t0:.0f}\n")
                log.flush()
    model.eval()
    res = {"task": "bind", "variant": a.variant, "seed": a.seed, "steps": a.steps, "device": device,
           "params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - t0),
           "args": vars(a), "config": vars(cfg)}
    res.update(battery(model, device, a.n_eval, a.seed))
    torch.save(model.state_dict(), stem + ".pt")
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1)
    keys = ("accuracy", "by_delay", "broadcast_held_out", "readout", "selectivity", "localisation_by_key",
            "swap_subspace", "injection_survival", "ignition_width", "ignition_all_or_none", "gate")
    print(json.dumps({"run": os.path.basename(stem), "seconds": res["seconds"], **{k: res[k] for k in keys if k in res}}))


if __name__ == "__main__":
    main()
