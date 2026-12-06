# Roadmap and working notes

Copyright (c) 2026 Yann Souetre. CC BY 4.0. Read this file, [SPEC.md](SPEC.md) and [`CLAUDE.md`](../CLAUDE.md) before resuming work.

## Where things stand (6 December 2026)

Done: model v0, v1 and v1b with their ablations and a GRU control, tasks (running sum, S5, text or bytes, working memory), training with evaluation by position and by length, confinement probes, the working-memory battery, an analysis of the slots on text (`slots_text.py`, written, tested only on a toy model), a resumable experiment runner, a Colab notebook that keeps results on Google Drive, README, presentation page, results file, licenses. All numbers are in [RESULTS.md](RESULTS.md).

Prepared for Colab: `experiments.py slot_roles` (see "Next steps").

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

## Sixth session: the lead on language, taken apart (6 December 2026, evening)

Suite `v1b_language`, eleven runs on enwik8, same setting as before. Bits per byte at 512 and 1,024 bytes.

- **Tore v1b, five seeds**: 1.7139, 1.7115, 1.7093, 1.7102, 1.7083 (mean 1.711; 1.690 at 1,024). GRU control, three seeds: 1.733 to 1.740. Ranges do not overlap.
- **Tore v1b with its plasma reset at every block, two seeds**: 1.7728 and 1.7725 (1.760 at 1,024). Worse than the windowed GPT (1.764). The gain of Tore v1b is persistence.
- **Full-context GPT, four seeds**: 1.6135, 1.7256, 1.6271, 1.6222 (mean 1.647; 1.966 at 1,024). Seed 1 is an outlier; the three others are within 0.014.
- **Tore v1b on top of full attention, two seeds**: 1.7328 and 1.6692 (mean 1.701; 2.051 at 1,024). Worse than the full-context GPT. **GRU on top of full attention, one seed**: 1.610 (1.982 at 1,024).
- Share of the gap between windowed and full-context GPT recovered at 512 bytes, against the mean of the four full-context runs: Tore v1b 0.46, GRU 0.23, Tore v0 0.10.
- **Tore v1 (no identities), third seed, saved**: 1.791. Its gates open once, at the first block (mean gate 0.011); replacing the whole plasma adds 0.0005 to 0.0015 bits. The plasma is unused.
- **Slots of Tore v1b on text** (`slots_text.py`, seeds 2, 3, 4, 64 sequences of 1,024 bytes):
  - foreign plasma: +0.217, +0.215, +0.207 bits over the next 4 blocks; +0.045 to +0.049 over blocks 4 to 15; +0.003 to +0.005 beyond. Reset to the initial value: +0.111 to +0.121 over the next 4 blocks;
  - one slot per model is written in 40 to 47% of the blocks; 4 to 8 slots are written in less than 1% of the blocks; 10, 8 and 8 slots keep content more than 128 bytes; longest median half-lives 400 and 336 bytes (in seed 4 one slot is never written);
  - 9, 13 and 11 slots of 16 add more than 0.002 bits when replaced alone; the largest single-slot effect is 0.16, 0.11 and 0.17 of the whole-plasma effect; the single-slot effects sum to about 0.13, against 0.21 for the whole;
  - rank correlation between a slot's half-life and how much of its effect remains at blocks 4 to 15: 0.50, 0.70, 0.77 by seed, 0.71 pooled (33 slots);
  - gates tied to markup (difference in mean gate above 0.3 between blocks with and without the pattern): 3, 4 and 5 slots per model, on `<`, `>`, `{{`, `==`, `'''`, `http`;
  - share of gate openings below 0.1 or above 0.9: 0.62 to 0.63.
- Timing: with `--jobs 2` each enwik8 run took about 60 minutes instead of 28. No gain from running two at a time on a T4.

## Seventh session, first attempt (6 December 2026, night): controls only

Google Drive was not connected in that Colab session (every older file in `results.zip` carries the date of the archive), so the saved Tore v1b models were not found and only the two models trained in the session were analysed, with the first version of `slots_roles.py` (1,024 bytes, edit on links only, donors at one block).

- New seeds on enwik8: GRU control 1.7328 (four seeds now, mean 1.736), Tore v0 1.7483 (four seeds, mean 1.751).
- **GRU control**: a foreign state adds 0.186 bits over the next 4 blocks, 0.032 over blocks 4 to 15, 0.0025 beyond; half of the first-block effect is gone after 3 blocks. Reset: 0.141 on the first block. Bytes hurt most by a foreign state: `|` and `=` (+1.38 bits), newline (+1.11), quotes (+0.87); letters +0.11. Probe "a link is open": AUC 0.998. Whole-state edit at one block (195 recipients, 61 donors): the probability of `]` goes from 0.0088 to +0.0108 with an open donor (22% of the way to 0.0575) and +0.0007 with a closed donor; loss added 0.28 and 0.22 bits.
- **Tore v0**: a foreign plasma adds 0.128 over the next 4 blocks, 0.022 over blocks 4 to 15. **All sixteen slots are identical in effect**: each adds 0.0001 when replaced alone; probe AUC by slot 0.9771 to 0.9777 (link) and 0.9923 to 0.9932 (template). Whole-state link edit: 9% of the way with an open donor, 1% with a closed one.
- Templates open at a block start are rare when counted over 1,024 bytes (1.1% of block starts), too few for an edit at one block.
- Two weaknesses of that first version, fixed in the second: a link opened 20 bytes ago is inside the reach of stacked local attention (90 bytes), so the token path can know it without the plasma; and the edit along the probe's own direction does nothing (a reading direction is not a writing direction).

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
11. **The full-context baseline is noisy**: four seeds give 1.614, 1.726, 1.627 and 1.622, against a spread below 0.01 for every windowed model. Models with full attention need more seeds than the others.
12. **The lead of Tore v1b over the GRU control holds on five seeds and comes from persistence** (the reset ablation loses all of it).
13. **The plasma does not complement attention inside its reach.** On top of full attention Tore v1b is worse than the full-context GPT; a GRU there is slightly better (one seed). What the plasma does is replace attention where attention does not reach.
14. **Without slot identities the plasma dies on text**: gates never reopen after the first block.
15. **On text the slots of Tore v1b differ by timescale and by what opens their gate, consistently over three seeds.** What they hold is unknown.
16. **In Tore v0 the slots are copies of one another on text.** Slots that differ are specific to the competitive version (v1b).
17. **The GRU control carries text-specific context over a similar distance, can be read by a probe, and can be edited whole.** Maintenance, reading and whole-state editing on text are not specific to Tore. Only slot-level structure can be.
18. **Shakespeare is useless for this question.** Full attention does not beat a short window there with small models, and models of several million parameters overfit within about 600 steps.

## Candid assessment (to be updated every session)

Rule of the project: say as soon as it looks pointless. As of 6 December 2026, evening, against the three criteria written that morning:

- **The lead on language is not withdrawn; it is confirmed.** Five seeds against three with no overlap, and the reset ablation shows the gain is memory and not extra capacity. At this scale this is a solid result.
- **Objective 1 is not met.** On top of full attention the plasma does not help and seems to hurt. With a short window Tore v1b remains 0.064 bits behind a classic GPT at the training length. The only sense in which performance "does not degrade" is beyond the training length, where full attention breaks down and Tore does not. Said plainly: the plasma is a cheaper substitute for attention over what attention cannot reach, not an addition to a GPT that sees everything.
- **Objective 2 does not fail on language, and is not established either.** The slots are not interchangeable: they differ by timescale and by trigger, most matter, the picture repeats over three seeds. But these are descriptions of when slots are written, not of what they hold; nothing was edited with a predicted, specific effect; and the GRU control has not been put through the same analysis. Structure of this kind (cells tracking brackets and quotes) has been known in gated memories on text since 2015.
- **Size of the contribution, honestly.** A known kind of memory (close to Recurrent Independent Mechanisms and Recurrent Entity Networks), in a known role (carrying context beyond a window), measured carefully on a 7 M parameter model. That is a clean small-scale study, not a discovery. The part that could still be distinctive is the aim of the project: a state that is maintained and can be read and edited slot by slot, on real text, where a GRU cannot. The next suite tests exactly that.
- **Update after the controls (6 December, night): the bar is now precise.** The GRU already does three of the things that looked interesting: it keeps text-specific context for a few hundred bytes, a probe reads from it whether a link is open, and transplanting its whole state moves the prediction in the right direction. What a GRU cannot have by construction is separate slots; what it could still match is an edit along one direction. So the only result that would be specific to Tore v1b is: one slot carries a named state, editing that slot alone moves the prediction, and it does so with less damage than the best one-direction edit in the GRU. Tore v0 fails this by construction of what it learned (its slots are copies).
- **The project is not pointless, and its ceiling is now visible.** If the targeted edits work on text and the GRU cannot match them, there is a specific, defensible result about the structure of a maintained state. If they do not, what remains is the performance lead at small scale.
- Earlier verdicts, for the record: Tore v0 refuted on language and unable to learn the working-memory task; toy-task result is known science about recurrence.
- Nothing here bears on consciousness. What can be said is functional.

**Objective 2 is established on text if** the state can be read (a probe tells whether a template or a link is open), the reading is concentrated in few slots, and giving a text the best such slot from a text where the template is open raises the probability of the closing bracket clearly more than the same slot from a text where it is not, at a small cost for the other bytes.

**It is not distinctive if** in Tore v1b the whole plasma is needed and no single slot carries the effect, or if a one-direction edit in the GRU moves the prediction as far as the best slot edit in Tore v1b for no more damage (damage is the loss added by the same edit with a donor where nothing is open).

**Stop pursuing objective 2 on this architecture if** the targeted edits show nothing specific. The performance lead would remain, and the honest summary would be: a slot memory that beats a GRU at small scale.

## Next steps, in order

1. **`experiments.py slot_roles`, second attempt** (prepared, Colab; about 1 h 45 if Google Drive is connected, 3 h 30 otherwise): `slots_roles.py` format 2 on the three saved Tore v1b models first, then a GRU control, a Tore v0 and a Tore v1. Sequences of 2,048 bytes, analysis in the second half. States: template open, template open for at least 96 bytes (beyond the reach of local attention), link open. Probes from the whole state and from each slot. Edits with donors taken from any block: whole state, one direction (difference of class means), each slot, each with a closed-donor control. A model whose results exist but whose saved weights are not found is trained again under the name `saved`. Tested here on toy models only (Tore v1b and GRU on a synthetic marked-up text): there one slot carries 70 to 80% of the whole-state effect, and the one-direction edit works in both models.
2. **Objective 1 is set aside (decision of 6 December evening): the project concentrates on objective 2.** For the record: in the present setting it cannot be met: a GPT that sees the whole sequence leaves nothing for a memory to add. The setting where it could be met is documents much longer than the attention span, at a larger scale (for instance a window of 256 to 512 bytes on sequences of 2,048 or more, 30 M parameters or more), with full-attention baselines trained stably first. That costs GPU hours on a larger machine, and may show nothing.
3. The failed seed of Tore v1b on the working-memory task, and why Tore v1b hurts on top of full attention.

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
