# Tore: technical specification

A transformer with a persistent latent plasma. Research prototype.
Copyright (c) 2026 Yann Souetre. Text under CC BY 4.0, code under MIT.

This file is the technical reference. The intuitive presentation is in the [README](../README.md), the measurements in [RESULTS.md](RESULTS.md) and the next steps in [ROADMAP.md](ROADMAP.md).

## 1. Where the idea comes from

Starting intuition (Yann Souetre): the reasoning that emerges inside a network before any output resembles the plasma of a fusion reactor, and the real prize would be to *sustain* that plasma.

What the analysis established:

- A current GPT is inertial fusion, not a tokamak. Each token is a brief shot: one feed-forward computation, after which the state is frozen. Nothing is sustained.
- The brain, which is recurrent, is the real tokamak. Dehaene's global neuronal workspace theory even calls conscious access an "ignition".
- A GPT already has a memory, but it is write-once: a computed state is never revised. What it lacks is a rewritable working memory.
- In AI the reactor wall is language. Moving thought away from words costs readability. The target is a plasma that is confined but still readable (a "transparent wall").
- The J-space (Anthropic, July 2026, Claude Opus 4.6): words that are present internally without appearing in the output. It sits in a mid-depth band of the residual stream.

## 2. Architecture

Two paths.

**Token path (standard GPT).** Embedding, rotary positions (RoPE) inside the token attention, a low stage of N layers, a high stage of N layers, linear + softmax.

**Torus (the addition).** A plasma `W` of K slots of dimension d, updated once per block of `block` tokens by a weight-shared core that is iterated `n_laps` times:

```
h = W + CrossAttn(W, tokens of the block)   # heating: reads the output of the low stage
h = h + SelfAttn(h)                         # exchange between slots
h = h + MLP(h)
g = sigmoid(Linear([W, h]))                 # confinement gate, initial bias -1
W = LayerNorm((1 - g) * W + g * h)
```

**Couplings.**

- Injection: the output of the low stage feeds the torus (mid-depth, where the J-space sits).
- Extraction: every layer of the high stage has a cross-attention over `W`.
- J-lens probe: `head(LayerNorm(W))`, max over slots. It reads the plasma in vocabulary space with the same matrix as the output.
- Divertor and long-term memory: cold slots purged to a key-value store. **Not implemented, out of scope for v0.**

**Causality.** The tokens of block b read `W_b`, which is built only from blocks < b. The token path stays parallel during training; only the plasma recurrence is sequential (T / block steps).

## 2b. Tore v1 (5 December 2026)

Built for the restated objective (structure of the state), after a GRU control beat v0 on language.

```
ctx = W + SelfAttn(W)                                  # slots see each other
a[k, t] = softmax over slots (plus a null slot) of q(ctx_k) . k(x_t)     # slots compete for each token
u_k = sum_t a[k, t] v(x_t) / sum_t a[k, t]             # what slot k won
g_k = sigmoid(Linear([ctx_k, u_k]) + c * mass_k)       # ONE number per slot
W_k = (1 - g_k) W_k + g_k * LayerNorm(MLP([ctx_k, u_k]))
```

Differences from v0: tokens are shared out among slots instead of every slot reading everything; the gate is a single number per slot, so storage in a slot is all-or-none; a slot whose gate is closed is kept exactly, with no normalisation applied to it. Code: `SlotCore` in `tore/model.py`, variant `tore_v1`. No results yet.

## 3. Tokamak correspondence

| Tokamak | Tore | Code |
|---|---|---|
| Plasma | `W`, K slots | `Tore.w0`, `run_plasma` |
| Magnetic field | Gate + normalisation | `PlasmaCore.gate`, `ln_out` |
| Heating | Cross-attention over the tokens | `PlasmaCore.read` |
| Blanket | Cross-attention of the high stage | `TokenBlock.cross` |
| Diagnostics | J-lens probe | `Tore.j_lens`, `j_loss` |
| Divertor | Purge to long-term memory | planned |
| Confinement time | τ | `probe.py` |

## 4. Design decisions and their reasons

1. **Rewritable working memory.** The heart of the idea.
2. **Mid-depth coupling.** Consistent with where the J-space is found.
3. **Silent laps** (`n_laps`). The model computes without emitting a token.
4. **Bounded local attention** (`window`). Without it the model ignores the plasma, because attention over the whole context is enough. Note that the real reach of stacked local attention is `(window - 1) × number of layers`: test sequences must exceed it, otherwise the windowed baseline cheats.
5. **Per-block update** (`block = 8`) and truncated backpropagation (`tbptt`). A compromise that keeps training affordable.
6. **Imposed readability** (`lambda_j`). An auxiliary loss: `W_b` must announce the tokens of the next `horizon` steps (multi-label target). A J-space by construction.

## 5. Known limits

- **The J loss is meaningless on tasks with random inputs** (zN, S5): future tokens are unpredictable there. On those tasks `lambda_j = 0` and readability is measured with a linear probe that decodes the current state from `W`. The J loss must be tested on a task with predictable structure (written-out addition, text).
- **Collapse risk.** The model can learn to ignore `W`. The inertial ablation detects it.
- **Cost.** Training is slower than a GPT of the same size (about 1.3× per step in the tiny CPU runs; not measured at scale).
- **Novelty is not established.** The building blocks exist (section 8). The claimed contribution is the assembly: the J-space as a training objective, the divertor, and τ as a metric.

## 6. Test protocol

Target hardware: a free Colab GPU. About 10 M parameters: d=256, 3+3 layers, K=16, n_laps=2, block=8, window=64. The runs reported so far are much smaller (about 300 k parameters, CPU).

**Four variants** (`variants()` in `model.py`). Current matching is coarse: both GPT baselines get one extra layer per stage, which roughly equalises parameters (309 k against 299 k in the tiny runs) and gives them, if anything, more compute than `tore`. Exact matching in FLOPs is still to do.

| Name | Description | Role |
|---|---|---|
| `tore` | Full architecture | Candidate |
| `inertial` | `W` restarts from `w0` at every block | Decisive ablation |
| `gpt_windowed` | No plasma, local attention | Floor |
| `gpt_full` | No plasma, full context | Baseline |

**Tasks.**

0. Running sum modulo N (`zN`): easy, cyclic group. Checks that the plasma is used.
1. Composition of permutations of S5 (`s5`): implemented, not trained yet.
2. Long addition without scratchpad: planned.
3. Variable tracking: planned.

Training on short sequences, testing on long ones (beyond the reach of local attention).

**Metrics.**

- Accuracy as a function of position and of sequence length.
- Confinement time τ: the number of tokens after which survival, `(accuracy - chance) / (1 - chance)`, falls below 0.5. Two versions: τ output, on the model's own answers, and τ fact, on a linear probe that reads the first token of the sequence back from `W`.
- Leak per block: the share of output survival lost per block of tokens.
- State probe: a linear probe that tries to read the true state from `W`. In the first models it stays at chance: the plasma works but is opaque (see RESULTS.md).
- Readability: accuracy of the J probe on future tokens, with and without `lambda_j`.

**Refutation criteria.**

- If `inertial` does as well as `tore`, the plasma is useless.
- If `tore` does not beat `gpt_full` at equal compute on long state tracking, the idea brings nothing in practice.

## 7. Lawson analogy (speculative)

A criterion for thought: richness of the state (K × d) × duration of coherence (τ). Hypothesis to test: there is a threshold beyond which state-tracking performance takes off.

## 2c. Tore v1c: a bottleneck on reading (last attempt, 6 December 2026)

Tore v1b with one change in the high stage (`read_top` in `ToreConfig`). In each cross-attention on the plasma, the scores of the heads are averaged, and each token keeps only its `read_top` best slots (1 for `tore_v1c`, 2 for `tore_v1c2`), the same for all heads; the weights are renormalised over the slots kept. The forward pass uses this sparse reading; the gradient is that of the dense attention (straight-through). `CrossAttention.record` counts how often each slot is read. `hard_gate` (variant `tore_v1d`) forces the write gate of a slot to exactly 0 or 1 in the same way; on a toy model its plasma died, and it was not run on text.

Result (7 December 2026): on enwik8 Tore v1c lost the lead of Tore v1b over the GRU control and its slots were no more separable. The project ended there.

## 8. Related work (2026)

- J-space, Anthropic, July 2026: https://technologyreview.com/2026/07/09/1140293/anthropic-found-a-hidden-space-where-claude-puzzles-over-concepts
- Looped transformers under the Jacobian lens (Sept. 2026): the workspace survives recurrence, its interfaces change. https://arxiv.org/pdf/2609.01924
- Causal Latent Workspaces for Looped Transformers (Oct. 2026): https://arxiv.org/pdf/2610.22796
- Latent Recurrent Transformer, Microsoft (May 2026): https://www.alphaxiv.org/abs/2605.26797
- Maglev, fixed-size recurrent memory (Aug. 2026): https://www.alphaxiv.org/abs/2608.02870.md
- State Stream Transformer V2 (April 2026): https://arxiv.org/html/2605.00206
- Recurrent Transformer (April 2026): https://arxiv.org/html/2604.21215
- Persistent fast-slow latent recurrence, better out-of-distribution generalisation (April 2026): https://www.alphaxiv.org/abs/2604.01577.md
- Limits of feed-forward transformers for state tracking (April 2026): https://arxiv.org/html/2604.17121v3
- Are latent reasoning models easily interpretable? Latent reasoning is often unnecessary there (April 2026): https://arxiv.org/html/2604.04902v1
- Recurrent Independent Mechanisms, Goyal et al. (2019): recurrent modules that compete for the input through attention with a null input; modules that lose keep their state unchanged. Tore v1 is close to this. https://arxiv.org/abs/1909.10893
- Recurrent Entity Networks, Henaff et al. (2017): memory slots with a fixed learned key each and a gated update. The slot identities of Tore v1b play the role of those keys. https://arxiv.org/abs/1612.03969
- Visualizing and Understanding Recurrent Networks, Karpathy et al. (2015): LSTM cells on text that track quotes, brackets and line length. The reference for interpretable units in a gated memory. https://arxiv.org/abs/1506.02078
- Internal planning, Anthropic (March 2025): https://www.anthropic.com/research/tracing-thoughts-language-model

Read first before going further: the two looped-transformer papers and Maglev, to position Tore.
