# Roadmap and working notes

Copyright (c) 2026 Yann Souetre. CC BY 4.0. Read this file and [SPEC.md](SPEC.md) before resuming work.

## Where things stand (4 December 2026)

Done:

- Model v0 with rotary positions, four variants matched in parameters (`tore/model.py`).
- Tasks: running sum modulo N and composition of permutations of S5 (`tore/tasks.py`).
- Training with evaluation by position and by length (`train.py`), confinement probes (`probe.py`), smoke tests.
- Main experiment on `z5`: three seeds for `tore` and `gpt_full`, one long run for each of the two controls.
- A run on mixed training lengths, one seed.
- A first language test on small models (Shakespeare, character level), one seed.
- A resumable experiment runner (`experiments.py`) and a Colab notebook for the heavier suites.
- Confinement time measured on three Tore models.
- README, presentation page, diagram, results file, licenses (MIT for code, CC BY 4.0 for text and figures).

All numbers are in [RESULTS.md](RESULTS.md).

## What we know

1. **The plasma is used.** Tore beats chance where the inertial ablation and the windowed GPT cannot.
2. **Tore holds the state further than a full-context GPT of comparable size** on this task, including beyond the training length.
3. **Confinement time is about 95 to 105 tokens.** It is set by a base leak of roughly 5% of the remaining advantage per block of 8 tokens. A 5% loss per block halves the advantage in about 13 blocks, which is the τ we measure.
4. **Beyond the training length the leak is two to four times faster.** Training on mixed lengths (32 to 128 tokens) removes part of that extra leak, not the base leak.
5. **The gate is not the cause.** It stays mostly closed (about 0.15 to 0.17) and steady at every position.
6. **The plasma is opaque.** The first token of the sequence can be read back from the plasma with a linear probe for dozens of tokens. The running sum cannot be read by any probe we tried (linear, or a small MLP on one seed), even where the model's answer is right. We do not know the code the model uses.

7. **On language there is no gain so far.** On character-level Shakespeare with tiny models, Tore is slightly ahead of its inertial ablation but behind a windowed GPT with two more layers. The test was uninformative about the plasma: full context did not beat a short window there, so there was no long-range benefit to capture. Local-attention models, Tore included, stay stable at four times the training length, where the full-context GPT breaks down.

8. **The base leak is mostly under-training.** One change at a time against the reference model (one seed each, GPU): three times the training budget takes τ from 89 to 162 tokens and the leak inside the training length from 5.3% to 0.2% per block. A wider model (τ 106) or 16 slots (τ 104) help. Removing the normalisation of the plasma hurts (τ 74). The number of laps and the initial gate hardly matter. Run-to-run noise is about ten tokens of τ (same seed: 96 on CPU, 89 on GPU).
9. **Shakespeare is too small for models of several million parameters.** They overfit within about 600 steps. The interrupted run showed Tore and its ablation level at their best point; the GPT baselines were not trained.

## What we do not know

- Whether any of this holds on a harder task, on language, or at a useful scale.
- How much the spread between seeds matters (three seeds at most).
- Whether the comparison survives exact matching in compute and a tuned GPT baseline.
- Whether Tore keeps its lead over the full-context GPT when both get three times the training budget.

## Next steps, in order

1. **Fair comparison at three times the budget** (`experiments.py budget`, prepared, to run on Colab). Tore and the full-context GPT at 18,000 steps, two seeds each, plus Tore with the three helpful changes combined (long budget, width 128, 16 slots).
2. **Language where long context can matter** (`experiments.py language_large`, prepared, to run on Colab). A few million parameters on enwik8 (100 MB of Wikipedia, so no overfitting), sequences of 512 bytes, attention window of 16, blocks of 16 and one lap to keep the run short. The measure of success is the share of the gap between the windowed GPT and the full-context GPT that Tore recovers. If the full-context GPT does not beat the windowed one, the setting is again uninformative and must be changed (longer training, a corpus with longer-range structure such as stories with recurring names).
2b. **Make the plasma readable** (lower priority for now, by decision of 4 December). Add a readout loss that asks a linear layer to recover the true state from `W`.
3. **More seeds** for the mixed-length run and for the two controls.
4. **Harder task:** S5, where the state cannot be obtained by counting.
5. **Exact matching in compute** (FLOPs) and a tuned GPT baseline.
6. **Long addition without scratchpad**, to test the original J loss on predictable tokens.
7. **Colab notebook** for the 10 M parameter protocol of the specification.
8. **Divertor and long-term memory.** Not started.
9. **Find the code.** Understand how the plasma stores the sum (interpretability work).

## Decisions pending

- When to make the repository public, and whether to enable GitHub Pages for `index.html`.
- Whether to archive a release on Zenodo for a citable DOI.

## Working rules

- Header "Copyright (c) 2026 Yann Souetre" in every file. Code under MIT, text and figures under CC BY 4.0.
- Everything in the repository is in English.
- Update this file at the end of every session.
- Do not oversell: say what is not tested and what already exists elsewhere.
- Nothing is made public without explicit agreement.

## Practical notes

- A 6,000-step run takes about half an hour on one CPU core. Run each process with `OMP_NUM_THREADS=1` when several run side by side, otherwise they slow each other down several times over.
- The Colab notebook keeps `runs/` on Google Drive (folder `tore_runs`) when Drive is connected, so an interrupted session can be resumed.
- On a T4, a 6,000-step z5 run takes about 11 minutes; the plasma loop, not the GPU, is the bottleneck.
- This sandbox has two CPU cores and long runs are slow here. Heavier suites go to the Colab notebook, which packs the results into `results.zip`.
- `python tools/make_results.py` rebuilds `docs/RESULTS.md`, `assets/results.svg` and `index.html` from `runs/`. `python tools/make_diagram.py` rebuilds the architecture diagram.
- `index.html` is generated from `tools/page_template.html`: edit the template, not the page.
