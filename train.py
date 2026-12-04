"""Training and evaluation by sequence length.

Copyright (c) 2026 Yann Souetre. MIT License.

Example: python train.py --task z5 --variant tore --steps 6000
Outputs: <out>/<task>_<variant>_s<seed>.csv (log), .json (summary), .pt (weights, with --save).
"""
import argparse
import json
import math
import os
import random
import time

import torch

from tore.model import Tore, variants
from tore.tasks import make_task


def evaluate(model, batch_fn, T, n_batches=8, bsz=64, seed=1234):
    """Accuracy per quarter of the sequence and per block, on data fixed by the seed."""
    g = torch.Generator().manual_seed(seed + T)
    acc = torch.zeros(T)
    model.eval()
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = batch_fn(bsz, T, generator=g)
            logits, _ = model(x)
            acc += (logits.argmax(-1) == y).float().mean(0)
    model.train()
    acc /= n_batches
    q = [c.mean().item() for c in acc.chunk(4)]
    blocks = acc.reshape(-1, model.cfg.block).mean(1).tolist()
    return {"quarters": [round(v, 4) for v in q], "last_quarter": round(q[-1], 4),
            "blocks": [round(v, 4) for v in blocks]}


def build(a, vocab):
    return variants(vocab_size=vocab, d_model=a.d_model, n_head=a.n_head, n_low=a.n_low,
                    n_high=a.n_high, k_slots=a.k_slots, n_laps=a.n_laps, block=a.block,
                    window=a.window)[a.variant]


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="z5")
    ap.add_argument("--variant", default="tore")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bsz", type=int, default=64)
    ap.add_argument("--T", type=int, nargs="+", default=[64],
                    help="training length; several values = one drawn at random per step")
    ap.add_argument("--eval_T", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tbptt", type=int, default=0)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_low", type=int, default=2)
    ap.add_argument("--n_high", type=int, default=2)
    ap.add_argument("--k_slots", type=int, default=8)
    ap.add_argument("--n_laps", type=int, default=2)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--save", action="store_true", help="save the weights (.pt)")
    return ap


def main():
    a = parser().parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    vocab, batch_fn = make_task(a.task)
    cfg = build(a, vocab)
    model = Tore(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * s / a.steps))

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"{a.task}_{a.variant}_s{a.seed}")
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    with open(stem + ".csv", "w") as log:
        log.write("step,loss,acc_last_quarter,seconds\n")
        for step in range(a.steps):
            for grp in opt.param_groups:
                grp["lr"] = a.lr * sched(step)
            T = a.T[0] if len(a.T) == 1 else rng.choice(a.T)
            x, y = batch_fn(a.bsz, T, generator=g)
            _, out = model(x, y, tbptt=a.tbptt or None)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (step + 1) % a.log_every == 0 or step == 0:
                acc = evaluate(model, batch_fn, max(a.T), n_batches=1)["last_quarter"]
                log.write(f"{step + 1},{out['loss'].item():.4f},{acc},{time.time() - t0:.0f}\n")
                log.flush()

    res = {"task": a.task, "variant": a.variant, "seed": a.seed, "params": n_params,
           "steps": a.steps, "train_T": a.T, "seconds": round(time.time() - t0),
           "chance": round(1 / vocab, 4), "args": vars(a), "config": vars(cfg),
           "eval": {str(T): evaluate(model, batch_fn, T) for T in a.eval_T}}
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1)
    if a.save:
        torch.save(model.state_dict(), stem + ".pt")
    print(json.dumps({"variant": a.variant, "seed": a.seed, "seconds": res["seconds"],
                      "eval": {T: e["quarters"] for T, e in res["eval"].items()}}))


if __name__ == "__main__":
    main()
