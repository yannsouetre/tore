"""Training and evaluation by sequence length.

Copyright (c) 2026 Yann Souetre. MIT License.

Examples:
  python train.py --task z5 --variant tore --steps 6000 --save
  python train.py --task text:data/tinyshakespeare.txt --variant tore --T 128 --window 16
Outputs: <out>/<task>_<variant>[_<name>]_s<seed>.csv (log), .json (summary), .pt (weights, with --save).
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from tore.model import Tore, variants
from tore.tasks import make_task


def evaluate(model, batch_fn, T, n_batches=8, bsz=64, seed=1234, device="cpu"):
    """Accuracy and loss by position, on validation data fixed by the seed."""
    g = torch.Generator().manual_seed(seed + T)
    acc, loss = torch.zeros(T), torch.zeros(T)
    model.eval()
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = batch_fn(bsz, T, device=device, generator=g, split="val")
            logits, _ = model(x)
            acc += (logits.argmax(-1) == y).float().mean(0).cpu()
            loss += F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(0).cpu()
    model.train()
    acc /= n_batches
    loss /= n_batches
    r = lambda v: round(v, 4)
    return {"quarters": [r(c.mean().item()) for c in acc.chunk(4)],
            "last_quarter": r(acc.chunk(4)[-1].mean().item()),
            "blocks": [r(v) for v in acc.reshape(-1, model.cfg.block).mean(1).tolist()],
            "loss": r(loss.mean().item()),
            "loss_quarters": [r(c.mean().item()) for c in loss.chunk(4)]}


def build(a, vocab):
    """Model configuration from the command-line arguments (or from a saved run)."""
    g = lambda k, d: getattr(a, k, d)
    return variants(vocab_size=vocab, d_model=a.d_model, n_head=a.n_head, n_low=a.n_low,
                    n_high=a.n_high, k_slots=a.k_slots, n_laps=a.n_laps, block=a.block,
                    window=a.window, out_norm=g("out_norm", True), gate_bias=g("gate_bias", -1.0),
                    lambda_j=g("lambda_j", 0.0))[a.variant]


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="z5")
    ap.add_argument("--variant", default="tore")
    ap.add_argument("--name", default="", help="label added to the output file names")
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
    ap.add_argument("--no_out_norm", dest="out_norm", action="store_false")
    ap.add_argument("--gate_bias", type=float, default=-1.0)
    ap.add_argument("--lambda_j", type=float, default=0.0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--save", action="store_true", help="save the weights (.pt)")
    ap.add_argument("--device", default="auto")
    return ap


def main():
    a = parser().parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    vocab, batch_fn = make_task(a.task)
    cfg = build(a, vocab)
    model = Tore(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * s / a.steps))

    os.makedirs(a.out, exist_ok=True)
    slug = a.task.split(":")[0]
    stem = os.path.join(a.out, f"{slug}_{a.variant}{'_' + a.name if a.name else ''}_s{a.seed}")
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    best = {"val_loss": float("inf"), "step": 0}
    with open(stem + ".csv", "w") as log:
        log.write("step,loss,val_loss,acc_last_quarter,seconds\n")
        for step in range(a.steps):
            for grp in opt.param_groups:
                grp["lr"] = a.lr * sched(step)
            T = a.T[0] if len(a.T) == 1 else rng.choice(a.T)
            x, y = batch_fn(a.bsz, T, device=device, generator=g, split="train")
            _, out = model(x, y, tbptt=a.tbptt or None)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (step + 1) % a.log_every == 0 or step == 0:
                e = evaluate(model, batch_fn, max(a.T), n_batches=2, device=device)
                if e["loss"] < best["val_loss"]:
                    best = {"val_loss": e["loss"], "step": step + 1}
                log.write(f"{step + 1},{out['loss'].item():.4f},{e['loss']},{e['last_quarter']},{time.time() - t0:.0f}\n")
                log.flush()

    res = {"task": a.task, "variant": a.variant, "name": a.name, "seed": a.seed, "params": n_params,
           "steps": a.steps, "train_T": a.T, "seconds": round(time.time() - t0), "device": device,
           "chance": round(1 / vocab, 4), "best_during_training": best, "args": vars(a), "config": vars(cfg),
           "eval": {str(T): evaluate(model, batch_fn, T, device=device) for T in a.eval_T}}
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1)
    if a.save:
        torch.save(model.state_dict(), stem + ".pt")
    print(json.dumps({"run": os.path.basename(stem), "seconds": res["seconds"],
                      "acc": {T: e["quarters"] for T, e in res["eval"].items()},
                      "loss": {T: e["loss"] for T, e in res["eval"].items()}}))


if __name__ == "__main__":
    main()
