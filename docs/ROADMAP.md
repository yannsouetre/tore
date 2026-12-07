# Roadmap and working notes

Copyright (c) 2026 Yann Souetre. CC BY 4.0. Read this file, [SPEC.md](SPEC.md) and [`CLAUDE.md`](../CLAUDE.md) before resuming work.

## Where things stand (7 December 2026): the project is closed

The last run failed by the criteria written before it. It had been decided that the project would stop after it and that the repository would then become public. No experiment is prepared and none is planned. Everything below is kept as the record of what was done, in order. All numbers are in [RESULTS.md](RESULTS.md).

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

## Seventh session, second attempt (6 December 2026, late): targeted edits on text

Google Drive connected; `slots_roles.py` format 2 on Tore v1b seeds 2, 3, 4, a GRU and a Tore v0 trained again and saved (same seed 3, same scores as before: 1.7328 and 1.7483), and Tore v1 seed 2. 256 sequences of 2,048 bytes, second half analysed. "Way" is the change in probability of the signature bytes as a share of the distance between closed and open texts; "damage" is the loss added by the same edit with a closed donor.

- **Foreign state** (loss added over blocks 0 to 3, 4 to 15, 16 and more): Tore v1b 0.205 to 0.215, 0.050 to 0.057, 0.005 to 0.007; GRU 0.197, 0.041, 0.002; Tore v0 0.132, 0.028, 0.001; Tore v1 0.0015 (dead plasma).
- **Template open for at least 96 bytes** (90 cases, the same for every model; 252 recipients):
  - probe AUC: Tore v1b 0.998 to 0.999 from the whole state and 0.999 to 1.000 from the best slot; GRU 1.000; Tore v0 0.999;
  - whole state: way 0.35, 0.40, 0.40 in Tore v1b (damage 0.27 to 0.28); GRU 0.51 (0.26); Tore v0 0.31 (0.17);
  - one direction: 0.19, 0.21, 0.24 in Tore v1b (damage 0.006 to 0.007); GRU 0.40 (0.015); Tore v0 0.24 (0.008);
  - best single slot: 0.13, 0.09, 0.16 in Tore v1b (slots 6, 0, 1: the fast slot of each model); the next slot 0.02 to 0.03; all sixteen slots one by one sum to 0.17, 0.13, 0.19;
  - the slot with the best probe (slots 11, 7, 15) has no effect when transplanted alone (-0.002, 0.005, -0.001).
- **Template open** (any duration, 201 cases): whole 0.21, 0.26, 0.28; direction 0.13, 0.13, 0.19; best slot 0.11, 0.05, 0.14, here also the best-probe slot, with damage 0.06, 0.02, 0.06. GRU: whole 0.29, direction 0.23 (damage 0.009).
- **Link open**: Tore v1b whole 0.09 to 0.13, direction 0.10, best slot 0.07, 0.02, 0.08. GRU whole 0.17, direction 0.14.
- **Roles of the slots by class of byte**: the two slots with the largest effect put 23 to 30% of it on letters and spaces (whole plasma: 55 to 58%); most other slots that matter put 72 to 97% there. Pairwise correlation between the class profiles of the slots that matter: about zero on average (from -0.76 to 0.93).
- Tore v0: every slot alone does nothing (0.001). Tore v1: nothing can be read or edited.

## Last run (night of 6 to 7 December 2026): a bottleneck on reading

Suite `last_attempt`: Tore v1c (each high layer reads one slot per token), seeds 0 and 1, and Tore v1c2 (two slots), seed 0, each with `slots_text.py` and `slots_roles.py`.

- **Bits per byte at 512 and 1,024 bytes**: Tore v1c 1.7348 and 1.7320 (mean 1.733; 1.717 at 1,024); Tore v1c2 1.7227 (1.702). References: Tore v1b 1.711, GRU control 1.736 (1.733 to 1.740), windowed GPT 1.764. Tore v1c is 0.023 bits behind Tore v1b and overlaps the GRU.
- **Foreign state** over blocks 0 to 3: 0.151 and 0.157 (Tore v1c), 0.175 (v1c2), against 0.205 to 0.215 for Tore v1b and 0.197 for the GRU.
- **Template open for at least 96 bytes**: whole state 0.31, 0.31 (v1c) and 0.25 (v1c2); one direction 0.24, 0.26 and 0.15; best single slot 0.12, 0.08 and 0.08; the best-read slot (AUC 0.999 to 1.000) alone: 0.00, 0.00, 0.03. GRU for reference: whole 0.51, one direction 0.40.
- **Additivity**: single-slot effects on the loss sum to 79% and 78% of the whole-plasma effect in Tore v1c (v1c2: 64%; Tore v1b: 63 to 65%).
- **Reads**: the most-read slot takes 32 to 43% of the reads in each layer of Tore v1c, the second 13 to 30%; the effective number of slots read is 6 to 8.5 of 16 (v1c2: about 10).
- **Timescales**: 2 slots of 16 keep content more than 128 bytes (v1c2: 5; Tore v1b: 8 to 10); longest median half-life 144 and 160 bytes (Tore v1b: 336 to 400). Gate openings near 0 or 1: 33% and 38% (Tore v1b: 62 to 63%).
- **Against the criteria**: success needed a best slot at 0.40; partial needed 0.25. Neither. Failure.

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
18. **On text the plasma of Tore v1b is distributed, not one item per slot.** Single-slot effects add up to about half of the whole; the slot that reads a state best does not carry it causally; the fast slot carries the largest single share.
19. **The GRU state is as readable and more editable.** One direction of the GRU state moves a named prediction 40% of the way for 0.015 bits of damage; no single slot of Tore v1b does better than 16%, and its own best direction 24%.
20. **Slots of Tore v1b fall into two kinds on text, in all three models**: fast ones serving punctuation and markup, slower ones serving the words.
21. **A bottleneck on reading does not make the code local.** Reading one slot per token costs 0.023 bits, shortens the memory, and leaves the best single slot where it was.
22. **Shakespeare is useless for this question.** Full attention does not beat a short window there with small models, and models of several million parameters overfit within about 600 steps.

## Candid assessment (to be updated every session)

Rule of the project: say as soon as it looks pointless.

**Final verdict, 7 December 2026.** The last attempt failed: forcing each token to read one slot cost the lead over the GRU and did not make the slots separable. The assessment written on 6 December, below, stands unchanged, and the project is closed. In one sentence: at this scale a persistent state attached to a GPT works as a memory, a competitive slot memory is a slightly better memory than a GRU beyond a short window, and nothing measured shows it to be more than a memory.

As of 6 December 2026, late, after the test that was to decide objective 2 on text:

- **Objective 2, in the strong sense, is not met on text.** The criterion written before the test said the structure would not be distinctive if a one-direction edit in the GRU did as well as the best slot edit in Tore v1b for no more damage. It does better: 40% of the way against 9 to 16%, for less damage. The GRU state is as readable as the plasma and easier to edit.
- **What exists is a structure one can describe.** The plasma of Tore v1b comes divided into slots with different timescales and two kinds of roles (punctuation and markup; words), the same in three models. A GRU state has no such built-in division. But that division buys nothing measurable: not better reading, not cleaner editing. The clean one-item-per-slot store of the synthetic task does not appear on text; there the code is spread over slots.
- **The workspace criteria proposed on 5 December do not discriminate.** Maintenance without refresh, readout and causal editing are all met by a GRU from 2014 on text, as well as by Tore. Either they are too weak to mark anything special, or nothing special is there at this scale. Both readings say the same thing about the project: it has not shown a state that differs in kind from a classic recurrent memory.
- **What stands**: (1) on a synthetic working-memory task, Tore v1b builds a one-item-per-slot store, editable slot by slot, in four runs out of five, where the GRU never learns the task; (2) on enwik8 with a short window, Tore v1b beats the GRU by 0.026 bits per byte on five seeds, through persistence; (3) the descriptive typology of slots on text. All at 0.3 to 7 M parameters, with a mechanism close to published ones.
- **What fell**: Tore v0 (refuted); the plasma as a complement to full attention (objective 1); the plasma as a more legible or more controllable workspace than a GRU on text (objective 2, strong sense).
- **Verdict.** The project is not pointless as a small, honest study: it has two positive results and several clean negative ones. As a route to its underlying question it has reached its ceiling with this architecture: more runs of Tore v1b will not change the picture. Continuing only makes sense with a different question or a real change of architecture, and the prior that a GRU will again do as well should be taken as high.
- Nothing here bears on consciousness.

## The last run as it was planned (decision of 6 December 2026)

The last architectural attempt was chosen, and the project stops after it.

**`experiments.py last_attempt`** (prepared, Colab, about two hours). On text the plasma of Tore v1b spreads its information over many slots because nothing forces it to be local. Tore v1c adds a bottleneck on reading: in each layer of the high stage a token reads **one slot only**, the same for all heads (sparse forward pass, gradient of the dense attention). Two seeds of `tore_v1c`, one seed of `tore_v1c2` (two slots per token), each saved and put through `slots_text.py` and `slots_roles.py` (which now also records how often each slot is read).

Written before the run:

- **Success**: for the state "template open for at least 96 bytes", the best single slot of Tore v1c moves the prediction at least as far as one direction of the GRU state did (0.40 of the way, 0.015 bits of damage), in both seeds, and the model is not worse than the GRU control (1.736 bits per byte).
- **Partial**: the best slot does clearly better than in Tore v1b (0.25 or more, against 0.09 to 0.16) and the slots taken one by one add up to most of the whole-plasma effect. Then locality can be forced, at a price to be stated.
- **Failure**: anything else. The project stops either way after this run; in case of failure the conclusion written on 6 December stands unchanged.

On toy models (synthetic marked-up text, 320 k parameters) Tore v1c trains normally and is edited slot by slot about as well as the toy Tore v1b, which was already local; the toy does not predict the outcome on text. A variant with gates forced to exactly 0 or 1 (`tore_v1d`) lost its plasma on the toy (gates never open) and is not in the run.

## After Tore: the new target (6 December 2026)

The target changes. Taking into account the known variants of GPT architectures, which innovative and bold addition or circuit deserves a test, still with the aim of making something emerge and be maintained? Not for a performance gain, but without a large loss either (the value of an emergence may exceed a loss of performance).

What Tore taught, to carry over: (1) a persistent state is banal, a GRU has it; (2) maintenance, readout and causal editing do not tell a special state from an ordinary one; (3) a memory adds nothing to a model that already sees everything, so the test must run on a full-context GPT; (4) every claim needs a control that could do the same thing more simply.

A quick search on 6 December (titles and abstracts only, to be read properly before anything is built) shows how crowded the neighbourhood is: a State Stream Transformer (arXiv:2501.18356, January 2025) already reports "emergent metacognitive behaviours through latent state persistence", which is close to the starting intuition of this project; feeding a model's own states back to its input is an active line (LIFT, arXiv:2609.38149; closed-loop transformers, arXiv:2511.21882); and post-trained language models were reported in 2026 to carry an internal representation of their own input surprise that modulates output entropy (arXiv:2605.25459).

Candidate circuits proposed by Claude, none started:

1. **An error loop (recommended).** A GPT never receives what it had predicted: at each position it gets the token, not how wrong it was about it. Circuit: a first pass predicts; a second pass of the same network reads each token together with the error of the first pass on that token (observed embedding minus expected embedding, and the surprisal), and a few leaky integrators of that error at different timescales are broadcast to all layers as gains. The thing maintained is a state about the model itself: how well it is predicting this text. Tests: no loss against the same network fed with errors from another text; whether that state predicts the model's own coming errors better than probes on a plain GPT; recovery after a change of regime in the text; whether injecting "surprise" raises the entropy of the predictions. Known relative: surprisal-driven feedback in LSTMs, tested on enwik8 (Rocki, 2016, arXiv:1608.06027). A plain memory cannot do this, because it does not see the errors; but a plain GPT may already estimate its own surprise, which is the control to beat.
2. **A phase plasma (bolder, riskier).** A small bank of coupled oscillators, whose state space is literally a torus: phases advance on their own at learned frequencies, are pushed by the tokens, and are read by the tokens through sines and cosines. Unlike a slot memory, the state keeps moving with no input. What could emerge: clocks at several timescales, phase resets at events, groups that lock together. Relatives to check: coupled oscillatory RNNs, Kuramoto oscillatory neurons.
3. **An attention schema.** A small recurrent state trained to predict the model's own next attention pattern and allowed to bias it: a model of its own attention, after Graziano's theory. Relatives to check: attention schema in reinforcement-learning agents.

The second candidate, the phase plasma, was chosen on 6 December 2026. It is developed in a separate repository, not here.

How to proceed: start with a proper literature review of the chosen candidate, then a prototype in a new repository or a new folder, one Colab session per question, with the control and the stop criterion written first.

## Bolder directions (proposed on 6 December, to question the initial leads)

None is started. Each questions something the project took for granted.

1. **Drop the short window as a premise.** Tore was built on a token path that sees 16 tokens, to force everything through the plasma. Real models see everything. The honest test of objective 1 is the plasma on top of full attention; it is in the next suite. If it adds nothing there, the plasma is a substitute for attention, not a complement, and the project says so.
2. **Close the loop (Tore v2).** Today the plasma is written from below and read from above; it never changes what the low stage perceives. In workspace theories the defining feature is re-entry: what is held changes what is processed next. Feeding the plasma back into the low stage costs the parallel pass over the low stage (blocks must be processed in order) and is the largest change to the architecture since the start.
3. **Computation in the plasma, not only storage.** Every test so far asks the plasma to hold. A workspace is supposed to work on what it holds. Test: a task whose answer requires combining two stored items during a delay with no input, and extra laps of the loop during that delay. If the plasma can only store, it is a memory and should be called one.
4. **Scale.** 7 M parameters and 512 bytes say little. One run at 30 to 50 M parameters and 2,048 bytes on a larger GPU would show whether the lead grows, holds or vanishes. Costs GPU hours.
5. **Compare with the published recomputed workspace on the same task.** A looped transformer on the working-memory battery, measured with the same injection test. This is the one comparison that could turn "maintained workspace" from a description into a result.

## Decisions

- **6 December 2026: this repository becomes public once the last run is processed, whatever its conclusion.**

## Decisions pending

- Whether to enable GitHub Pages for `index.html` once the repository is public (the README links to `yannsouetre.github.io/tore`).
- Whether to archive a release on Zenodo for a citable DOI.

## Practical notes

See [`CLAUDE.md`](../CLAUDE.md) for the working rules, the Colab procedure and the pitfalls met so far.
