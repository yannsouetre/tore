"""Smoke tests: shapes, causality, gradient, ablations. Run: python test_smoke.py

Copyright (c) 2026 Yann Souetre. MIT License.
"""
import torch

from tore.model import Tore, variants
from tore.tasks import VOCAB, s5_batch

torch.manual_seed(0)
KW = dict(vocab_size=VOCAB, d_model=64, n_head=4, n_low=2, n_high=2,
          k_slots=8, block=8, window=16, lambda_j=0.1)
# Reach of stacked local attention = (window - 1) * number of layers (baselines: 6 layers).
REACH = (KW["window"] - 1) * (KW["n_low"] + KW["n_high"] + 2)

for name, cfg in variants(**KW).items():
    model = Tore(cfg).eval()
    x, y = s5_batch(4, 64)
    logits, out = model(x, y)
    assert logits.shape == (4, 64, VOCAB), name
    assert torch.isfinite(out["loss"]), name

    # Causality: changing token t must not change any logit before t.
    t = 37
    x2 = x.clone()
    x2[:, t] = (x2[:, t] + 1) % VOCAB
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    leak = (l1[:, :t] - l2[:, :t]).abs().max().item()
    assert leak < 1e-4, f"{name}: causal leak {leak}"

    # The gradient reaches the plasma.
    model.train()
    _, out = model(x, y, tbptt=4)
    out["loss"].backward()
    n = sum(p.numel() for p in model.parameters())
    if cfg.use_plasma and cfg.core == "torus":
        assert model.w0.grad is not None and model.w0.grad.abs().sum() > 0, name
        assert model.core.gate.weight.grad.abs().sum() > 0, name
    print(f"ok  {name:12s} params={n/1e3:.0f}k  loss={out['loss'].item():.3f}  leak={leak:.1e}")

# Does the plasma carry information beyond the reach of local attention?
far = REACH + 4
x, _ = s5_batch(2, 192)
x2 = x.clone()
x2[:, 0] = (x2[:, 0] + 1) % VOCAB
res = {}
for name in ("tore", "tore_v1", "tore_v1b", "gru", "inertial", "gpt_windowed"):
    m = Tore(variants(**KW)[name]).eval()
    with torch.no_grad():
        res[name] = (m(x)[0][:, far:] - m(x2)[0][:, far:]).abs().max().item()
print("long range (effect of token 0 beyond position %d):" % far, {k: f"{v:.1e}" for k, v in res.items()})
assert res["tore"] > 0, "the plasma carries nothing"
assert res["gru"] > 0, "the GRU memory carries nothing"
assert res["tore_v1"] > 0, "the v1 plasma carries nothing"
assert res["gpt_windowed"] == 0, "the windowed baseline sees too far"
assert res["inertial"] == 0, "the inertial ablation keeps memory"
print("all tests pass")
