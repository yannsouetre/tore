# Roadmap and working notes

Copyright (c) 2026 Yann Souetre. CC BY 4.0. Read this file, [SPEC.md](SPEC.md) and [`CLAUDE.md`](../CLAUDE.md) before resuming work.

## Where things stand (5 December 2026)

Done: model v0 with four variants and a GRU control, three tasks (running sum, S5, text or bytes), training with evaluation by position and by length, confinement probes, a resumable experiment runner, a Colab notebook that keeps results on Google Drive, README, presentation page, results file, licenses. All numbers are in [RESULTS.md](RESULTS.md).

## Working-memory battery: what it showed (5 December 2026, three seeds, 8,000 steps)

- Tore v0 never learns the task (chance on three seeds). It is abandoned for objective 2.
- Tore v1: accuracy 1.00, 0.89 and 0.63. GRU control: 0.86, 0.63 and 0.07. Full-context GPT: 1.00, falling to 0.77 after a delay of 256 tokens.
- Best Tore v1 seed: a perfect one-key-one-slot store (the slot-by-key readout is a permutation matrix), all values readable, single-slot and subspace swaps at 1.00 with all other answers intact, 8 items held although trained on at most 6, no loss after 256 tokens, gate 0.58 on useful pairs, 0.19 on distractors, 0.09 on filler.
- Accuracy tracks slot separation: in the 0.89 seed three keys share two slots; in the 0.63 seed all slots hold the same thing and the model keeps about one item (slot collapse).
- At matched accuracy (Tore v1 0.89, GRU 0.86): editing one item moves the answer 75% of the time for Tore v1 (others intact 84%), 15% for the GRU (others intact 70%). The GRU's code is entangled.
- Not distinctive, found in the GRU too: maintenance over 256 tokens without refresh, selectivity against distractors (about 1.0 for both), sharp input threshold (width 0.1 to 0.3 for both).
- Broadcast to unseen pairs of key and query type failed for every model (Tore v1 0.32, GRU 0.10, full-context GPT 0.26).

## Objectives (restated on 5 December 2026)

The aim is not a performance gain as such.

1. Performance must not degrade significantly against a classic GPT, and ideally improves.
2. An emergent structure must be identified in the J-space of the torus, with a typology or an interest compared with the J-space of classic GPTs.

The underlying question: can a J-space emerge and be maintained with a structure in which a rudimentary form of consciousness could emerge? No experiment here can answer the question about consciousness. What can be measured is whether the plasma has the functional properties of a global workspace.

## Workspace criteria (proposed by Claude, to be refined)

Adapted from the test suite of the Jacobian-lens studies (Anthropic, July 2026; looped transformers, arXiv 2609.01924), keeping what is feasible on small models. The tests that need a chat model (verbal report, introspection, summoning by instruction) are out of reach at this scale.

| Criterion | Question | How to measure it here |
|---|---|---|
| Readout | Is content readable in the plasma? | Lens or probe from the plasma to the vocabulary, including to tokens several steps ahead |
| Maintenance | Does content survive without being refreshed? | Write or inject a content, feed neutral input, count the blocks it stays readable and causally active |
| Causal role | Does editing the plasma change behaviour in a specific way? | Swap or ablate a direction, measure the change in the output |
| Selectivity | Is content present only when the task needs it? | Compare readability when the same input is relevant or irrelevant |
| Ignition | Is entry into the plasma sharp, all or nothing? | Vary the strength of an input, look for a threshold and two regimes |
| Capacity and competition | How many items fit, and do they compete? | Load several items, measure how many survive and which ones are evicted |
| Broadcast | Is the content available to many downstream computations? | Share of high-stage attention heads and of output tokens affected by one edit |

The same tests run on the residual stream of the GPT baselines give the comparison asked for in objective 2. The published result to compare with: in looped transformers the workspace is recomputed at every pass and injected content does not survive one recurrence without refresh. A workspace that is maintained would be a different type.

Known blind spot of the Jacobian lens: it does not see content that is held but is not driving the next token. That is exactly the content a persistent plasma is supposed to hold, so the instrument must be adapted (lens towards later tokens).

## What we know

1. **The plasma is used.** Tore beats chance where its inertial ablation and the windowed GPT cannot.
2. **On the running sum, the gain is entirely beyond the training length.** With enough training (18,000 steps) a full-context GPT is as good as Tore inside the training length (0.99 to 1.00) and falls to chance just beyond it, where Tore stays at 0.95 (tokens 65 to 96) and 0.72 (tokens 97 to 128). Two seeds each.
3. **This is what recurrence is known to buy.** A plain recurrent network also tracks a running sum beyond its training length. Result 2 confirms the mechanism; it is not new science.
4. **The leak was mostly under-training.** Three times the budget takes the leak inside the training length from about 5% to about 0.2% per block. With width 128 and 16 slots on top, τ reaches 217 tokens and the model is right 81% of the time at three times the training length (one seed).
5. **Normalising the plasma matters; laps and the initial gate hardly do.** Mixed training lengths help Tore and not the GPT.
6. **Run-to-run noise is large.** Same seed and settings: τ = 162 and 118 on two GPU runs. Only large differences mean something.
7. **The plasma is opaque.** The first token can be read back from it for dozens of tokens; the running sum cannot be read by a linear probe or a small MLP. Opacity is not a priority for now (decision of 4 December).
8. **On language Tore has a small, real lead over the windowed GPT, and a GRU memory beats it.** enwik8, 6.4 to 6.8 M parameters, sequences of 512 bytes, window of 16, three seeds: windowed GPT 1.764 bits per byte, Tore 1.752, GRU control 1.737, full context 1.67 (two seeds, 1.61 and 1.73). Tore beats the windowed GPT on every seed (0.012 bits on average) and loses to the GRU control on every seed (0.015 bits). Tore recovers about 13% of the gap to full attention, the GRU about 28%. 64 slots instead of 16 change nothing.
9. **Shakespeare is useless for this question.** Full attention does not beat a short window there with small models, and models of several million parameters overfit within about 600 steps.

## Candid assessment (to be updated every session)

Rule of the project: say as soon as it looks pointless. As of 5 December 2026, after the decisive runs:

- **As a way to get better performance, Tore v0 is refuted.** A windowed GPT with a plain GRU memory does better on language, on three seeds out of three. A larger plasma does not help. The toy result was known science. Nothing here is a discovery.
- **The stop criteria set earlier gave: 1 not met** (the lead over the windowed GPT is real), **2 met** (the GRU does better), **3 met** (more slots do not raise the recovered share).
- The objectives were restated the same day: performance is no longer the aim, the structure of the state is. Under that aim the GRU result is a reference to beat or to learn from, not a reason to stop. But the argument "it works better" is gone, and any structural claim must be shown against the GRU control too.
- The remaining opening is narrow and specific: published looped transformers recompute their workspace at every pass. A workspace that is maintained, with content that can be read, edited, and that survives without refresh, has not been shown. The working-memory battery measures exactly that, on small models and a synthetic task.
- **After the battery: continue.** Tore v1 shows a structure the GRU control lacks: items localised in single slots, and edits to one slot that change one answer and leave the others intact. This is the first result of the project that the control does not reproduce.
- What tempers it: only one seed in three gives the clean store; maintenance, selectivity and the sharp threshold are not distinctive; broadcast failed everywhere; the task is synthetic; a store with one item per slot is what slot-based memories (slot attention, memory networks) are designed to produce, so this is a clean reproduction of a known kind of structure inside a language model, not a new one. Nothing here bears on consciousness.

**Stop if** slot identities do not make the clean store reliable across seeds, or if on language Tore v1 is clearly worse than the windowed GPT with a GRU memory and shows no slot structure.

**Continue if** the clean store becomes reliable, and something of it survives on text.

## Next steps, in order

1. **Make the clean store reliable** (`experiments.py workspace2`, prepared, Colab): Tore v1b adds a fixed learned identity per slot so that slots cannot collapse together; five seeds, plus two more seeds of Tore v1 and of the GRU. Tore v1b is untested beyond the smoke tests.
2. **Tore v1 on language** (`experiments.py v1_language`, prepared, Colab): enwik8, same setting as the earlier runs, to compare with the windowed GPT (1.764), Tore v0 (1.752) and the GRU control (1.737).
3. If both hold: more keys than slots (competition and eviction), the lens adapted to the plasma, then objective 1 with full attention.

## Decisions pending

- When to make the repository public, and whether to enable GitHub Pages for `index.html`.
- Whether to archive a release on Zenodo for a citable DOI.

## Practical notes

See [`CLAUDE.md`](../CLAUDE.md) for the working rules, the Colab procedure and the pitfalls met so far.
