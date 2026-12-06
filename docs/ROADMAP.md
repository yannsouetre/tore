# Roadmap and working notes

Copyright (c) 2026 Yann Souetre. CC BY 4.0. Read this file, [SPEC.md](SPEC.md) and [`CLAUDE.md`](../CLAUDE.md) before resuming work.

## Where things stand (6 December 2026)

Done: model v0, v1 and v1b with their ablations and a GRU control, tasks (running sum, S5, text or bytes, working memory), training with evaluation by position and by length, confinement probes, the working-memory battery, an analysis of the slots on text (`slots_text.py`, written, tested only on a toy model), a resumable experiment runner, a Colab notebook that keeps results on Google Drive, README, presentation page, results file, licenses. All numbers are in [RESULTS.md](RESULTS.md).

Prepared for Colab: `experiments.py v1b_language` (eleven runs on enwik8, see "Next steps").

## Fifth session: slot identities (6 December 2026)

Working-memory battery, five seeds each for Tore v1b, Tore v1 and the GRU control:

- Accuracy by seed. Tore v1b: 1.00, 0.06, 1.00, 1.00, 1.00. Tore v1: 1.00, 0.63, 0.89, 1.00, 1.00. GRU: 0.07, 0.86, 0.63, 0.59, 0.54.
- The four good Tore v1b runs pass 0.9 accuracy within 1,200 to 1,600 steps (Tore v1: 1,400 to 3,400). Single-slot swap: the answer follows the donor at 1.00, 0.82, 0.93, 0.96 and the others stay at 1.00, 0.99, 0.97, 1.00. Injected state after 256 tokens: 0.94 in all four. Eight items: 1.00, 1.00, 0.87, 1.00.
- The failed Tore v1b run (seed 1) stays at chance for 8,000 steps; its gate is 0.45 on useful pairs, distractors and filler alike. Not a slot collapse: a run that never starts.
- Broadcast to unseen pairs of key and query type: 0.84 and 0.96 in two Tore v1b runs (seeds 3 and 4), 0.03 and 0.08 in the two others. In seed 3 the gate also opens on distractor pairs (0.86): that run stores everything and sorts at readout. Tore v1 reaches 0.65 in one run. Not understood.
- The GRU never passes 0.86.

enwik8, same setting as before, two seeds each, bits per byte at 512 and 1,024 bytes:

- Tore v1b 1.713 (1.714, 1.712) and 1.693. Tore v1 1.793 (1.795, 1.790) and 1.783.
- For reference: full context 1.670 (1.614, 1.726) and 1.986; GRU control 1.737 and 1.720; Tore v0 1.752 and 1.736; windowed GPT 1.764 and 1.753.
- Share of the gap between windowed and full-context GPT recovered at 512 bytes, against the mean of the two full-context runs: Tore v1b 0.55, GRU 0.28, Tore v0 0.13, Tore v1 below zero.
- These enwik8 models were not saved, so nothing is known about their slots.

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
9. **With slot identities the clean store is the usual outcome**: four runs out of five for Tore v1b, three out of five for Tore v1, none for the GRU control. The remaining failure of Tore v1b is a run that never starts learning.
10. **On language Tore v1b is ahead of the GRU control, on two seeds**: 1.713 against 1.737 bits per byte, with the worst Tore v1b seed 0.019 bits better than the best GRU seed. Without the identities the same model is the worst of all (1.793). At twice the training length Tore v1b is the best model tested (1.693).
11. **The full-context baseline is poorly known**: its two seeds are 0.11 bits apart (1.614 and 1.726), against less than 0.01 for every other model. Any share of the gap recovered must be quoted with that caveat.
12. **Shakespeare is useless for this question.** Full attention does not beat a short window there with small models, and models of several million parameters overfit within about 600 steps.

## Candid assessment (to be updated every session)

Rule of the project: say as soon as it looks pointless. As of 6 December 2026:

- **Both conditions written on 5 December for continuing are met.** The clean store went from one run in three to four in five, and on language Tore v1b is ahead of the GRU control instead of behind it. This is the first session where the news is good on both objectives. Verdict: continue, and this is no longer a courtesy verdict.
- **What the language result is worth today: a lead, not a finding.** Two seeds. No ablation showing that it comes from persistence. 0.025 bits per byte on a 7 M parameter model. Full attention is still better at the training length on average. And we do not understand our own result: the same model without slot identities is worse than a GPT with no memory at all.
- **Objective 2 is untested on language.** All the structure seen so far (one item per slot, single-slot edits, maintenance) is on a synthetic task with 320,000 parameters. Whether the slots do anything identifiable on text is the main open question, and the first one the next runs address.
- **The mechanism is not new.** Tore v1 is close to Recurrent Independent Mechanisms (Goyal et al., 2019: modules compete for the input against a null input, losers keep their state). The slot identities of Tore v1b play the role of the fixed keys of Recurrent Entity Networks (Henaff et al., 2017). Tore v1b is roughly those two ideas combined inside a GPT. If something here is new, it is not the memory but what is measured on it: maintenance without refresh and slot-level causal editing, compared with the recomputed workspace reported for looped transformers. That comparison has not been made on the same task.
- **Tore v0, the original design, is dead**: refuted on language, unable to learn the working-memory task. What survives of the first idea is the persistent state read by a GPT; the loop itself was replaced.
- Earlier verdicts, for the record: v0 refuted as a performance idea (5 December); toy-task result is known science about recurrence.
- Nothing here bears on consciousness. What can be said is functional: a state that is maintained, that can be read and edited item by item, in four small models out of five.

**The lead on language is withdrawn if**, with five seeds, the ranges of Tore v1b and of the GRU control overlap, or if Tore v1b with its plasma reset at every block does as well as Tore v1b (then the gain is extra capacity, not memory).

**Objective 1 is not met yet if** Tore v1b on top of full attention is not at least as good as the full-context GPT at the training length. It is met in a weak sense if it is as good there and better beyond.

**Objective 2 fails on language if** the slots show no differences in timescale or in what opens their gate, and if replacing one slot changes the predictions no differently from replacing another.

**Stop if** the lead is withdrawn and objective 2 fails on language. What would remain is a reproduction of slot memories on a synthetic task.

## Next steps, in order

1. **`experiments.py v1b_language`** (prepared, Colab, eleven runs of about half an hour, two at a time), ordered by usefulness:
   - Tore v1b, seeds 2, 3 and 4, saved, each followed by `slots_text.py`: gate openings (all-or-none or not), half-life of each slot, what kind of text opens each gate, loss added when the whole plasma or one slot is replaced by that of another text, by distance.
   - Tore v1b with its plasma reset at every block (`tore_v1b_inertial`), two seeds: is the gain due to persistence?
   - Tore v1b on top of full attention (`tore_v1b_full`), two seeds, against the full-context GPT (seeds 2 and 3 added, four in total) and a GRU on top of full attention (`gru_full`, one seed).
   - Tore v1 saved, one seed: why do identities matter so much?
2. Depending on 1: the same battery of edits on text with content one can name (which slot holds the current article title, the open tag, the language), and the lens adapted to the plasma.
3. The failed seed of Tore v1b: a warm-up of the gate or of the slot competition, and more seeds.

## Bolder directions (proposed on 6 December, to question the initial leads)

None is started. Each questions something the project took for granted.

1. **Drop the short window as a premise.** Tore was built on a token path that sees 16 tokens, to force everything through the plasma. Real models see everything. The honest test of objective 1 is the plasma on top of full attention; it is in the next suite. If it adds nothing there, the plasma is a substitute for attention, not a complement, and the project says so.
2. **Close the loop (Tore v2).** Today the plasma is written from below and read from above; it never changes what the low stage perceives. In workspace theories the defining feature is re-entry: what is held changes what is processed next. Feeding the plasma back into the low stage costs the parallel pass over the low stage (blocks must be processed in order) and is the largest change to the architecture since the start.
3. **Computation in the plasma, not only storage.** Every test so far asks the plasma to hold. A workspace is supposed to work on what it holds. Test: a task whose answer requires combining two stored items during a delay with no input, and extra laps of the loop during that delay. If the plasma can only store, it is a memory and should be called one.
4. **Scale.** 7 M parameters and 512 bytes say little. One run at 30 to 50 M parameters and 2,048 bytes on a larger GPU would show whether the lead grows, holds or vanishes. Costs GPU hours.
5. **Compare with the published recomputed workspace on the same task.** A looped transformer on the working-memory battery, measured with the same injection test. This is the one comparison that could turn "maintained workspace" from a description into a result.

## Decisions pending

- When to make the repository public, and whether to enable GitHub Pages for `index.html`.
- Whether to archive a release on Zenodo for a citable DOI.

## Practical notes

See [`CLAUDE.md`](../CLAUDE.md) for the working rules, the Colab procedure and the pitfalls met so far.
