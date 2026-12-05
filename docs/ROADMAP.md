# Roadmap and working notes

Copyright (c) 2026 Yann Souetre. CC BY 4.0. Read this file, [SPEC.md](SPEC.md) and [`CLAUDE.md`](../CLAUDE.md) before resuming work.

## Where things stand (5 December 2026)

Done: model v0 with four variants and a GRU control, three tasks (running sum, S5, text or bytes), training with evaluation by position and by length, confinement probes, a resumable experiment runner, a Colab notebook that keeps results on Google Drive, README, presentation page, results file, licenses. All numbers are in [RESULTS.md](RESULTS.md).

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
- Honest odds: the battery will very likely show maintenance and causal use for every model with a state, the GRU included, because the task requires it. The interesting outcomes are narrower: a slot structure in which each item sits in one place and can be edited alone, and all-or-none storage. If the GRU control shows the same properties as Tore v1, the tokamak design has no distinctive structure either, and the project should stop or be reduced to a write-up.

**Stop if**, on the working-memory battery, Tore v1 shows nothing the GRU control does not also show (same readout, same causal editing, same ignition profile), or if Tore v1 fails the task where the GRU succeeds.

**Continue if** Tore v1 shows a structure the GRU lacks: items localised in single slots, single-slot edits that change one answer and leave the others intact, a gate that opens on useful content and stays shut on filler and distractors.

## Next steps, in order

1. **The working-memory battery** (`experiments.py workspace`, prepared, Colab, about three hours): Tore v1, Tore v0, the GRU control and a full-context GPT, three seeds each.

   Pilot on CPU (one seed, 1,600 steps instead of 8,000, small evaluation sample; files in `runs/workspace_pilot/`). Tore v1 learns the task (accuracy 0.98) and shows: no loss across delays up to 256 tokens (0.97, trained on 32 and 64); an injected state still drives 88% of the answers after 256 tokens without refresh; distractor values unreadable (selectivity 1.0); gate opening 0.43 on useful pairs, 0.16 on distractors, 0.07 on filler; a sharp input threshold (accuracy 0.17 at 70% input strength, 0.79 at 80%); slots addressed by key rather than by order, each key in one or two preferred slots; single-slot edits that change the target answer 40% of the time and leave 91% of the other answers intact; 0.64 on unseen pairs of key and query type (chance 0.06). The GRU control was still at chance after 1,600 steps. None of this is established before the full runs: one seed, short training, and part of it is built in (a closed gate keeps a slot exactly) rather than emergent.
2. Read the battery against the stop and continue criteria above.
3. If it continues: adapt the Jacobian lens to the plasma, objective 1 (full attention plus plasma, with part of the context hidden at random in training), then language.

## Decisions pending

- When to make the repository public, and whether to enable GitHub Pages for `index.html`.
- Whether to archive a release on Zenodo for a citable DOI.

## Practical notes

See [`CLAUDE.md`](../CLAUDE.md) for the working rules, the Colab procedure and the pitfalls met so far.
