"""Tests de fumee : formes, causalite, gradient, ablations. Lancer : python test_smoke.py"""
import torch

from tore.model import Tore, variants
from tore.tasks import VOCAB, s5_batch

torch.manual_seed(0)
KW = dict(vocab_size=VOCAB, d_model=64, n_head=4, n_low=2, n_high=2,
          k_slots=8, block=8, window=16, lambda_j=0.1)
REACH = (KW["window"] - 1) * (KW["n_low"] + KW["n_high"] + 2)  # portee de l'attention locale empilee

for name, cfg in variants(**KW).items():
    model = Tore(cfg).eval()
    x, y = s5_batch(4, 64)
    logits, out = model(x, y)
    assert logits.shape == (4, 64, VOCAB), name
    assert torch.isfinite(out["loss"]), name

    # Causalite : modifier le token t ne doit changer aucun logit avant t.
    t = 37
    x2 = x.clone()
    x2[:, t] = (x2[:, t] + 1) % VOCAB
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    leak = (l1[:, :t] - l2[:, :t]).abs().max().item()
    assert leak < 1e-4, f"{name}: fuite causale {leak}"

    # Le gradient atteint bien le plasma.
    model.train()
    _, out = model(x, y, tbptt=4)
    out["loss"].backward()
    n = sum(p.numel() for p in model.parameters())
    if cfg.use_plasma:
        assert model.w0.grad is not None and model.w0.grad.abs().sum() > 0, name
        assert model.core.gate.weight.grad.abs().sum() > 0, name
    print(f"ok  {name:12s} params={n/1e3:.0f}k  loss={out['loss'].item():.3f}  fuite={leak:.1e}")

# Le plasma porte-t-il de l'information au-dela de la portee de l'attention locale ?
# Portee empilee = (window - 1) * nb de couches (references : 6 couches, soit 90) : on regarde au-dela.
far = REACH + 4
x, _ = s5_batch(2, 192)
x2 = x.clone()
x2[:, 0] = (x2[:, 0] + 1) % VOCAB
res = {}
for name in ("tore", "inertiel", "gpt_fenetre"):
    m = Tore(variants(**KW)[name]).eval()
    with torch.no_grad():
        res[name] = (m(x)[0][:, far:] - m(x2)[0][:, far:]).abs().max().item()
print("portee longue (effet du token 0 au-dela de %d) :" % far, {k: f"{v:.1e}" for k, v in res.items()})
assert res["tore"] > 0, "le plasma ne transporte rien"
assert res["gpt_fenetre"] == 0, "la reference fenetree voit trop loin"
assert res["inertiel"] == 0, "l'ablation inertielle garde de la memoire"
print("tous les tests passent")
