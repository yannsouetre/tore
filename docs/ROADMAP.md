# Roadmap and working notes

Copyright (c) 2026 Yann Souetre. CC BY 4.0. Read this file, [SPEC.md](SPEC.md) and [`CLAUDE.md`](../CLAUDE.md) before resuming work.

## Where things stand (5 December 2026)

Done: model v0 with four variants and a GRU control, three tasks (running sum, S5, text or bytes), training with evaluation by position and by length, confinement probes, a resumable experiment runner, a Colab notebook that keeps results on Google Drive, README, presentation page, results file, licenses. All numbers are in [RESULTS.md](RESULTS.md).

## What we know

1. **The plasma is used.** Tore beats chance where its inertial ablation and the windowed GPT cannot.
2. **On the running sum, the gain is entirely beyond the training length.** With enough training (18,000 steps) a full-context GPT is as good as Tore inside the training length (0.99 to 1.00) and falls to chance just beyond it, where Tore stays at 0.95 (tokens 65 to 96) and 0.72 (tokens 97 to 128). Two seeds each.
3. **This is what recurrence is known to buy.** A plain recurrent network also tracks a running sum beyond its training length. Result 2 confirms the mechanism; it is not new science.
4. **The leak was mostly under-training.** Three times the budget takes the leak inside the training length from about 5% to about 0.2% per block. With width 128 and 16 slots on top, τ reaches 217 tokens and the model is right 81% of the time at three times the training length (one seed).
5. **Normalising the plasma matters; laps and the initial gate hardly do.** Mixed training lengths help Tore and not the GPT.
6. **Run-to-run noise is large.** Same seed and settings: τ = 162 and 118 on two GPU runs. Only large differences mean something.
7. **The plasma is opaque.** The first token can be read back from it for dozens of tokens; the running sum cannot be read by a linear probe or a small MLP. Opacity is not a priority for now (decision of 4 December).
8. **On language there is a small gain.** enwik8, 6.4 to 6.8 M parameters, sequences of 512 bytes, window of 16, one seed: full context 1.61 bits per byte, Tore 1.75, windowed GPT 1.77, inertial 1.77. Tore recovers about 11% of the gap between windowed and full attention. The lead appears after the first quarter of the sequence. At twice the training length Tore is the best of the four.
9. **Shakespeare is useless for this question.** Full attention does not beat a short window there with small models, and models of several million parameters overfit within about 600 steps.

## Candid assessment (to be updated every session)

Rule of the project: say as soon as it looks pointless. As of 5 December 2026:

- The project is not pointless, but nothing so far is a discovery. The toy result is known science (point 3). The only result that could matter is the gain on language, and it is small (11% of the gap), on one seed, at small scale.
- Similar architectures were published in 2026 (see SPEC.md, section 8). Tore has not been compared with any of them.
- The value so far is a clean, honest small study and a working test bench.

**Stop or pivot if:**

- the lead over the windowed GPT on enwik8 disappears with three seeds (then it was noise);
- a windowed GPT with a plain GRU memory does as well as Tore (then the tokamak design adds nothing over a 2014 mechanism);
- with a larger plasma and more training the recovered share of the gap stays under about 25% (then the plasma is a weak memory compared with attention).

**Continue if** Tore keeps its lead across seeds, beats the GRU control, and the recovered share grows with plasma size or training.

## Next steps, in order

1. **The decisive language runs** (`experiments.py decisive`, prepared, Colab, about four hours): seeds 1 and 2 for Tore and the windowed GPT, the GRU control on three seeds, full context on a second seed, and Tore with 64 slots.
2. Depending on the outcome: stop, or scale the plasma (more slots, original blocks of 8 with 2 laps, longer training) and measure the recovered share of the gap.
3. If it continues: compare with one published recurrent-memory transformer, exact matching in compute, the S5 task, the readability loss, the divertor.

## Decisions pending

- When to make the repository public, and whether to enable GitHub Pages for `index.html`.
- Whether to archive a release on Zenodo for a citable DOI.

## Practical notes

See [`CLAUDE.md`](../CLAUDE.md) for the working rules, the Colab procedure and the pitfalls met so far.
