# Tore

**A transformer that keeps a thought alive between tokens.**

A GPT thinks in brief shots: it computes one token, freezes what it computed, and starts again. Tore adds a loop that sustains a latent state from one block of tokens to the next, the way a tokamak sustains a plasma.

> **Status: finished experiment (4 to 7 December 2026).** Small models, synthetic tasks and one language test at 7 M parameters. Nothing here is a claim about language models at scale. The short version is just below; see also [what the results do not show](#what-the-results-do-not-show).

## What came out of it

The question was whether a GPT given a persistent state would hold something a classic model does not: a thought that is maintained instead of recomputed, with a structure of its own. The answer, at this scale, is mostly no, with two results that stand.

- **The first design failed.** Tore v0 lost to a plain GRU memory on language and could not learn a working-memory task.
- **A second design works as a memory.** Tore v1b (slots that compete for what comes in, each with its own identity) beats the GRU memory on Wikipedia bytes on five seeds out of five, by a small margin, and the gain is lost when the state is reset: it is memory.
- **On a synthetic task it builds a clean store**, one item per slot, that can be edited slot by slot, where the GRU never learns the task.
- **It does not improve a GPT that sees its whole context.** The plasma replaces attention where attention does not reach; it adds nothing where attention reaches.
- **On real text it is not a better workspace than a GRU.** Both keep context, both can be read, and the GRU is easier to edit. The slots do sort themselves by timescale and by role, which can be described but brings no measurable advantage.
- **Forcing the model to read one slot at a time did not help**: it cost the lead over the GRU and did not make the slots more separable.

The properties we had chosen as marks of a workspace (keeping content without refresh, being readable, being editable) are all met by a recurrent memory from 2014. Either they are too weak to mark anything special, or nothing special is there at this scale. The mechanism of Tore v1b is also close to published ones. What the repository offers is a small, careful study with its negative results left in.

<p align="center"><img src="assets/architecture.svg" alt="Tore architecture: a standard GPT stack on the left, a recurrent loop holding a persistent plasma on the right" width="620"></p>

A presentation page with an interactive chart is at [yannsouetre.github.io/tore](https://yannsouetre.github.io/tore/) (source: [`index.html`](index.html)).

## The idea in one minute

There are two families of fusion reactor.

- **Inertial fusion** fires a laser at a pellet. A flash, some energy, and it is over until the next shot.
- **A tokamak** holds a plasma in a ring-shaped magnetic field and tries to keep it burning.

A GPT belongs to the first family. For each token it runs one pass through its layers, and the state it computes is then frozen. Later tokens can look back at it, but nothing ever revises it. The model has a memory, but a write-once one.

Tore is an attempt at the second family. Beside the usual stack of layers it keeps a small working memory: a few vectors that are rewritten in place after every block of tokens and are never reset. We call it the **plasma**. The rest of the design is what a tokamak needs.

| In a tokamak | In Tore |
|---|---|
| Plasma | A latent state `W` of a few vectors, carried from block to block |
| Heating | The plasma reads the new tokens |
| Magnetic confinement | A gate that decides how much of the old state to keep |
| Blanket (energy out) | The upper layers read the plasma before each token |
| Diagnostics | A probe that reads the plasma as words |
| Confinement time | How many tokens the state survives |

## How it works

1. **The lower layers read the tokens**, exactly as in a GPT, except that attention only looks a short distance back. Anything older has to come from the plasma.
2. **The plasma reads the block.** After every 8 tokens it looks at what the lower layers produced, lets its vectors exchange information, and proposes a new state.
3. **The gate confines it.** A gate blends the old state with the proposal. Too open and the past is overwritten; too closed and nothing new gets in.
4. **The upper layers read the plasma** before producing each token. It is the only route by which distant information reaches the output.
5. **The loop goes round again.** The new state is the starting point for the next block. The tokens of a block only ever see a plasma built from earlier blocks, so the model still trains in parallel.

The equations, the reasons behind each choice and the known limits are in [`docs/SPEC.md`](docs/SPEC.md).

## First results

The test is deliberately simple. The model reads random digits and must output, at every step, their running sum modulo 5. It never sees its own answers, so it has to carry the sum in its head. Models have about 300,000 parameters, are trained on sequences of 64 tokens for 6,000 steps on a CPU, and are tested on longer sequences. Three seeds for Tore and for the GPT, one for each control.

<p align="center"><img src="assets/results.svg" alt="Accuracy by position for Tore and a full-context GPT, trained on 64 tokens and tested on 256" width="720"></p>

| Where in the sequence | Tore | GPT with full context | Chance |
|---|---|---|---|
| Tokens 49 to 64 (end of the training length) | 0.82 | 0.38 | 0.20 |
| Tokens 65 to 96 (beyond the training length) | 0.69 | 0.20 | 0.20 |
| Tokens 97 to 128 | 0.44 | 0.20 | 0.20 |

What this shows:

- **The plasma is used, and persistence is what matters.** Tore with its plasma reset at every block (the "inertial" ablation) has every extra parameter but no persistence. It stays at chance as soon as the information leaves its attention window.
- **Tore holds the state further than a GPT of comparable size that sees the whole context**, including some distance beyond the training length.

- **Training on mixed lengths helps Tore further and does not help the GPT** (one seed each, sequences of 32 to 128 tokens, same training budget). Tore then scores 0.57 on tokens 97 to 128 and 0.47 on tokens 129 to 192, where it scored 0.44 and 0.26 before. It is close to chance beyond about 300 tokens.

## What we learned about confinement

We measured a confinement time τ: the number of tokens after which the model's advantage over chance has halved.

- **τ is about 95 tokens** when training on 64 tokens (94 and 96 on the two seeds measured), and 103 with mixed training lengths.
- **The plasma leaks slowly inside the training length and faster beyond it**: about 5% of the remaining advantage is lost per block of 8 tokens up to 64 tokens, then 12% to 19% per block after that. Training on mixed lengths removes part of that extra leak. At this training budget a base leak of about 5% per block remains, and it is what sets τ: at that rate the advantage halves in about 13 blocks.
- **The gate is not the culprit.** It stays mostly closed (opening around 0.17) and steady at every position.
- **The plasma works, but we cannot read it.** A linear probe recovers the very first token of the sequence from the plasma dozens of tokens later, so information does persist. But no probe we tried, linear or a small MLP, recovers the running sum itself, even at positions out of attention's reach where the model's own answer is still about 90% right. The state is in there in a code we do not understand yet.

### What sets the leak

We then changed one thing at a time in the reference model (one seed per row, on a GPU):

| Change | Confinement time τ | Accuracy on tokens 65 to 96 |
|---|---|---|
| Reference (8 slots, 2 laps, 6,000 steps) | 89 tokens | 0.66 |
| Three times the training budget | 162 tokens | 0.97 |
| Width 128 instead of 64 | 106 tokens | 0.78 |
| 16 slots instead of 8 | 104 tokens | 0.74 |
| 4 laps instead of 2 | 95 tokens | 0.71 |
| Gate starts half open | 93 tokens | 0.70 |
| 1 lap instead of 2 | 92 tokens | 0.67 |
| No normalisation of the plasma | 74 tokens | 0.52 |

- **Mostly the training budget.** With three times more steps the leak inside the training length falls from 5.3% to 0.2% per block, and the plasma holds the state well beyond twice the training length. The first models were simply under-trained.
- **Then capacity.** A wider model or more slots both help.
- **Normalising the plasma matters.** Without it confinement gets clearly worse.
- **The number of laps and the initial gate hardly matter.**

A caution on noise: the same seed and settings gave τ = 162 and 118 on two GPU runs, so only large differences mean something. The effects of the training budget and of the combined changes below are far outside that noise; the separate effects of width and slots are not.

### Against a GPT given the same long training

With three times the budget (18,000 steps, two seeds each):

| Where in the sequence | Tore | GPT with full context | Tore, wider and 16 slots (one seed) |
|---|---|---|---|
| Tokens 49 to 64 (end of the training length) | 0.99 | 1.00 | 1.00 |
| Tokens 65 to 96 (beyond the training length) | 0.95 | 0.30 | 1.00 |
| Tokens 97 to 128 | 0.72 | 0.20 | 0.95 |

- **Inside the training length, a well-trained GPT is as good as Tore.** The lead seen there in the first experiment came from under-training.
- **Beyond the training length the GPT collapses and Tore carries on.** With the three helpful changes combined, Tore is still right 81% of the time between tokens 129 and 192, three times the training length, and its confinement time reaches 217 tokens.
- **This is what recurrence is known to buy.** A plain recurrent network also tracks a running sum beyond its training length. The result confirms that the plasma works as a persistent state; it is not a new finding.

That last point about readability is the reason the design includes a readability loss (the "J-lens"), which has not been switched on yet. A plasma you cannot inspect is exactly what this project wants to avoid.

Every number, per seed, is in [`docs/RESULTS.md`](docs/RESULTS.md).

## On language: a memory for what attention cannot see

Models of about 6.5 M parameters predict the next byte of enwik8 (100 MB of Wikipedia) on sequences of 512 bytes. Tore and the windowed models only see the last 16 bytes at each layer; anything older has to come through a memory. 4,000 steps. Loss in bits per byte, lower is better; in brackets, the lowest and highest seed.

| Model | Seeds | At the training length (512 bytes) | At twice that length |
|---|---|---|---|
| Full-context GPT + GRU memory | 1 | 1.610 | 1.982 |
| GPT, full context | 4 | 1.647 (1.614–1.726) | 1.966 |
| Tore v1b on top of full attention | 2 | 1.701 (1.669–1.733) | 2.051 |
| **Tore v1b** (competitive slots with identities, see below) | 5 | **1.711** (1.708–1.714) | **1.690** |
| Windowed GPT + GRU memory (control) | 4 | 1.736 (1.733–1.740) | 1.720 |
| Tore v0 | 4 | 1.751 (1.748–1.754) | 1.736 |
| GPT, windowed (two more layers, no memory) | 3 | 1.764 (1.763–1.767) | 1.753 |
| Tore v1b, plasma reset at every block | 2 | 1.773 (1.772–1.773) | 1.760 |
| Tore v0, plasma reset at every block | 1 | 1.774 | 1.760 |
| Tore v1 (competitive slots, no identities) | 3 | 1.792 (1.790–1.795) | 1.782 |

- **With a short window, Tore v1b beats the GRU control on five seeds out of five.** The two ranges do not touch: the worst Tore v1b seed is 0.019 bits better than the best GRU seed. Tore v0 had lost to the same control.
- **The gain comes from persistence.** Reset the plasma at every block and the same model falls to 1.773, the level of the models with no memory, on both seeds.
- **It does not improve a GPT that already sees everything.** On top of full attention Tore v1b is worse than the full-context GPT (1.701 against 1.647), while a GRU on top of full attention is slightly better (1.610, one seed). Inside the reach of attention the plasma has nothing to add, and here it costs something; we do not know why. Runs with full attention are also much noisier than the others.
- **So the plasma replaces attention where attention does not reach; it does not complement it.** With a 16-byte window Tore v1b recovers 46% of the gap between the windowed and the full-context GPT (the GRU 24%, Tore v0 11%). It stays 0.064 bits behind full attention at the training length, and is 0.28 bits ahead at twice that length, where the full-attention models break down.
- **Without slot identities the plasma is dead.** In Tore v1 the gates open once, at the first block, and never again; replacing the whole plasma changes nothing. That model is a windowed GPT with fewer layers, which is why it is last.

### What the slots do on text

Three saved Tore v1b models, examined on held-out text with `slots_text.py`. The three agree closely.

- **The plasma carries something specific to the text.** Replace it with the plasma of another text and the loss rises by 0.21 bits per byte over the next 64 bytes, 0.05 over the following 192, and almost nothing after. Resetting it to its initial value costs about half as much: a wrong context is worse than none.
- **Slots sort themselves by timescale.** In each model one slot is rewritten in 40 to 47% of the blocks, while 8 to 10 of the 16 slots keep their content for more than 128 bytes, and some for 300 to 400. Slots that keep content longer have effects that last longer (rank correlation 0.71 over the 33 slots that matter).
- **Some slots react to a kind of markup.** In each model, 3 to 5 slots have a gate that opens much more often on blocks containing `<`, `>`, `{{`, `==`, `'''` or `http` (a difference of 0.4 to 0.64 in gate opening).
- **Most slots matter, none dominates.** 9 to 13 of the 16 slots change the predictions when replaced alone; the largest single effect is 11 to 17% of the effect of the whole plasma.
- **In Tore v0 the sixteen slots are sixteen copies.** Replacing any one of them changes nothing, replacing all of them costs 0.13 bits, and every slot gives the same probe score to the third decimal. The first version never had a slot structure on text, which is why more slots did not help it. Slots that differ are specific to the competitive version.
- **The GRU control carries context too, over a similar distance.** A foreign GRU state costs 0.20 bits over the next 64 bytes and 0.04 over the following 192 (Tore v1b, same measure: 0.20 to 0.22, then 0.05 to 0.06). Keeping context for a few hundred bytes is not specific to Tore.
- **Writing is graded on text**: 62 to 63% of gate openings are near 0 or near 1, the rest in between. The all-or-none storage seen on the working-memory task does not carry over.

### Reading and editing the state: Tore v1b against the GRU

The test that was to decide whether this structure is specific to Tore (`slots_roles.py`). The state of interest is "a template `{{` has been open for at least 96 bytes", which stacked local attention cannot see: only a memory can know it. A text where nothing is open receives, from a text where a template is open, either the whole state, one direction of it (the difference between the mean open and the mean closed state), or one slot. The number is how far the prediction of `|` and `}` then moves, as a share of the distance between closed and open texts; in brackets, the damage: the loss added by the same edit with a donor where nothing is open.

| Edit | Tore v1b (three models) | GRU control | Tore v0 |
|---|---|---|---|
| Whole state | 0.35, 0.40, 0.40 (0.27 to 0.28 bits) | 0.51 (0.26) | 0.31 (0.17) |
| One direction | 0.19, 0.21, 0.24 (0.006 to 0.007) | 0.40 (0.015) | 0.24 (0.008) |
| Best single slot | 0.13, 0.09, 0.16 | no slots | 0.001 |

- **Every state can be read.** A linear probe tells whether a template has long been open with an AUC of 0.998 or more in Tore v1b, in the GRU and in Tore v0.
- **The GRU is the easiest to edit.** One direction of its state moves the prediction 40% of the way for 0.015 bits of damage. In Tore v1b the same kind of edit moves it 19 to 24% of the way, and the best single slot 9 to 16%, for more damage (0.02 to 0.06 bits, measured for that slot on the plain "template" state).
- **In Tore v1b the information is spread over slots.** The effects of the sixteen slots taken one by one add up to about half of the effect of the whole plasma. The slot from which the state is best read (AUC 0.999 to 1.000) does nothing when transplanted alone. The slot that moves the prediction most is, in all three models, the fast slot that is rewritten every other block.
- **Slots do differ in what they serve.** The two slots with the largest effect put 23 to 30% of it on letters and spaces, against 55 to 58% for the whole plasma: they serve punctuation, quotes, brackets and line breaks. Most of the other slots that matter put 72 to 97% of their effect on letters and spaces: they serve the words. The same split appears in the three models.

**So, on text, Tore v1b has a structure one can describe, and no advantage one can use.** Its plasma comes divided into units with different timescales and different roles, which a GRU state does not. But it is not easier to read than a GRU state, and it is harder to edit. The clean one-item-per-slot store of the working-memory task does not carry over to text. By the criterion written before the test (a one-direction edit in the GRU must not do as well as the best slot edit in Tore v1b), the structure is not distinctive.

### Last attempt: reading one slot at a time

If the code is spread over slots because nothing forces it to be local, a bottleneck on reading might force it. In Tore v1c each layer of the high stage lets a token read one slot only (two in Tore v1c2). The criteria were written before the run: success if one slot alone moved the prediction as far as one direction of the GRU state (0.40), without the model falling behind the GRU control.

| | Tore v1c (two seeds) | Tore v1c2 (one seed) | Tore v1b (three models) | GRU control |
|---|---|---|---|---|
| Bits per byte at 512 bytes | 1.735, 1.732 | 1.723 | 1.711 (five seeds) | 1.736 (four seeds) |
| Best single slot, share of the way | 0.12, 0.08 | 0.08 | 0.13, 0.09, 0.16 | one direction: 0.40 |
| Slots holding content more than 128 bytes | 2, 2 of 16 | 5 of 16 | 10, 8, 8 of 16 | no slots |

- **The bottleneck cost the lead.** Tore v1c is level with the GRU control and 0.023 bits behind Tore v1b.
- **It did not make slots separable.** The best single slot moves the prediction no further than before, and the slot from which the state is best read still does nothing alone. The effects of single slots add up a little better (78 to 79% of the whole plasma, against 63 to 65%).
- **It shortened the memory.** Reads concentrate on a few slots (the most-read slot takes 32 to 43% of the reads), and almost no slot keeps its content beyond 160 bytes, against 300 to 400 before.

By the criteria written beforehand this is a failure, and the experiment ends here.

Memory cells that track quotes, brackets or line length were found in LSTMs trained on text in 2015 (Karpathy et al., [arXiv:1506.02078](https://arxiv.org/abs/1506.02078)); structure of this kind is expected of gated memories. Limits of this test: one GRU model and one Tore v0 model were examined, against three Tore v1b models, and the held-out sample contains 90 cases of a long-open template, the same for every model.

Earlier and smaller tests on Shakespeare showed no gain, and could not have shown one: on that corpus even full attention did not beat a short window. They are in [`docs/RESULTS.md`](docs/RESULTS.md).

## What the project is now after

Since 5 December 2026 the aim is different: (1) performance must not degrade against a classic GPT, and (2) the persistent state should show an identifiable structure, with something a classic GPT's internal workspace does not have. The underlying question is whether a workspace can be *maintained*, rather than recomputed at every pass as in published looped transformers. No claim about consciousness is made or can be tested; only functional properties are measured.

Three things were built for this:

- **Tore v1** (`tore_v1`): slots compete for the incoming tokens, and each slot has a single all-or-none gate. A slot whose gate is closed is kept exactly as it is.
- **Tore v1b** (`tore_v1b`): the same, plus a fixed learned identity per slot, so that two slots can never be in the same situation.
- **A working-memory battery** (`workspace.py`): key-value pairs to hold across a delay, among distractors, with measures of readout, structure across slots, selectivity, causal editing, maintenance without refresh, ignition and broadcast.

### Results of the battery

Five seeds for Tore v1b, Tore v1 and the GRU control, three for the others. 8,000 steps, about 320,000 parameters. Chance is 0.06. Cells show the mean and, in brackets, the lowest and highest seed.

| Measure | Tore v1b | Tore v1 | Windowed GPT + GRU memory | GPT, full context | Tore v0 |
|---|---|---|---|---|---|
| Runs that learn the task (accuracy above 0.95) | 4 of 5 | 3 of 5 | 0 of 5 | 3 of 3 | 0 of 3 |
| Accuracy after the trained delay | 0.81 (0.06–1.00) | 0.90 (0.63–1.00) | 0.54 (0.06–0.86) | 1.00 | 0.06 |
| Accuracy after a delay of 256 tokens | 0.81 (0.06–1.00) | 0.90 (0.63–1.00) | 0.53 (0.06–0.85) | 0.77 (0.65–0.84) | 0.06 |
| Accuracy with 8 items to hold (trained on at most 6) | 0.79 (0.06–1.00) | 0.81 (0.29–1.00) | 0.28 (0.06–0.51) | 1.00 | 0.06 |
| Editing one item in the state: its answer follows | 0.76 (0.07–1.00) | 0.76 (0.08–1.00) | 0.33 (0.06–0.69) | no state | 0.07 |
| Editing one item: the other answers are unchanged | 0.80 (0.06–1.00) | 0.86 (0.49–1.00) | 0.36 (0.06–0.70) | no state | 0.06 |
| Unseen pairs of key and query type | 0.39 (0.03–0.96) | 0.36 (0.17–0.65) | 0.09 (0.06–0.18) | 0.26 (0.21–0.35) | 0.06 |

- **Tore v0 never learns the task.**
- **With slot identities, four runs out of five build a clean store on their own**, passing 90% accuracy within 1,200 to 1,600 steps: items sit in single slots, replacing one slot changes that item's answer (0.82 to 1.00) and leaves the others alone (0.97 to 1.00), and a state injected from another sequence still drives the answers 256 tokens later (0.94 in all four). Without identities, three runs out of five.
- **Identities removed one failure and left another.** No Tore v1b run shows slots collapsing onto the same content, which ruined Tore v1 runs. But one Tore v1b run never leaves chance: its gate stays half open on everything, useful or not. Learning is all or nothing.
- **The GRU control never learns the task fully** in five seeds (best 0.86), and its memory is entangled: at equal accuracy, editing one item moves the answer far less often and disturbs the others.
- **Two Tore v1b runs answer for pairs of key and query type never seen in training** (0.84 and 0.96). No model did before. The two other good runs do not (0.03 and 0.08), so this is not reliable, and we do not know what separates them.
- **Not distinctive.** Holding content for 256 tokens without refresh, ignoring distractors and the sharp input threshold are found in the GRU control too, to the extent that it learns.

## What the results do not show

- The models are small, at most 7 M parameters. Nothing here says how Tore behaves at a useful scale.
- Few seeds, so the spread is only indicative.
- The GPT baselines were not tuned, and they are matched in parameters, not in compute.
- Runs were stopped at a fixed number of steps, not at convergence.
- On language the lead of Tore v1b over the GRU control is solid at this scale (five seeds, ablation) and small: 0.027 bits per byte on a 7 M parameter model with a 16-byte window. It says nothing about models that see their whole context: there the plasma did not help.
- On text, nothing shows that the plasma of Tore v1b is a better workspace than the state of a GRU: both keep context, both can be read, and the GRU is easier to edit. What Tore v1b has is a state that comes divided into slots with different timescales and roles.
- The structure on the working-memory task is on a synthetic task with tiny models.
- One Tore v1b run out of five fails completely on the working-memory task.
- **The mechanism is not new.** Tore v1b is close to two published recurrent memories: Recurrent Independent Mechanisms (Goyal et al., 2019, [arXiv:1909.10893](https://arxiv.org/abs/1909.10893)), where modules compete for the input against a null input and stay unchanged when they lose, and Recurrent Entity Networks (Henaff et al., 2017, [arXiv:1612.03969](https://arxiv.org/abs/1612.03969)), where each memory slot has a fixed learned key and a gate. A store with one item per slot is what such memories are designed to produce. What is specific here is the placement inside a GPT, and the tests of maintenance and causal editing. Nothing here bears on consciousness.
- The readability loss, the harder S5 task and the divertor (long-term memory) are untested.
- Related architectures already exist: recurrent and looped transformers, persistent latent memories. They are listed in [`docs/SPEC.md`](docs/SPEC.md#8-related-work-2026). What is new here, if anything, is the assembly: a readable plasma as a training objective, and confinement time as a metric.

## Try it

```bash
pip install torch matplotlib
python test_smoke.py                                         # shapes, causality, gradient, long range
python train.py --task z5 --variant tore --steps 6000 --save # about half an hour on a laptop CPU
python probe.py runs/z5_tore_s0 --T 256                      # confinement time
python tools/make_results.py                                 # rebuilds the tables, the figure and the page
```

Variants: `tore` (v0), `tore_v1` (competitive slots), `tore_v1b` (v1 with slot identities), `tore_v1c` and `tore_v1c2` (v1b where each layer of the high stage reads one slot per token, or two), `tore_v1b_inertial` (v1b with its plasma reset at every block), `tore_v1b_full` (v1b on top of full attention), `inertial` (v0 with its plasma reset at every block), `gru` (classic recurrent memory, a control), `gru_full` (the same on top of full attention), `gpt_windowed`, `gpt_full`.
Tasks: `z5` (or `zN`, running sum modulo N), `s5` (composition of permutations), `text:<file>` (next-character prediction) and `bytes:<file>` (next-byte prediction, for large corpora).

### Larger experiments on a free GPU

[`notebooks/tore_colab.ipynb`](notebooks/tore_colab.ipynb) runs the heavier suites on a free Google Colab GPU and packs the results into one file. The suites are defined in [`experiments.py`](experiments.py):

```bash
python experiments.py language                       # the small language test above (CPU)
python experiments.py leak --device cuda --jobs 2    # what sets the leak of the plasma? (done)
python experiments.py budget --device cuda --jobs 2  # Tore against the GPT at three times the budget
python experiments.py language_large --device cuda   # language on 100 MB of Wikipedia (done)
python experiments.py decisive --device cuda         # seeds and the GRU control on language (done)
python experiments.py workspace --device cuda --jobs 3  # the working-memory battery (done)
python experiments.py workspace2 --device cuda --jobs 3 # slot identities, more seeds (done)
python experiments.py v1_language --device cuda        # Tore v1 and v1b on enwik8 (done)
python experiments.py v1b_language --device cuda --jobs 2  # is the lead of Tore v1b real, and what is it made of? (done)
python experiments.py slot_roles --device cuda          # what the state knows on text, and targeted edits (done)
python experiments.py last_attempt --device cuda        # last attempt: a bottleneck on reading (done)
```

## Repository layout

| Path | Content |
|---|---|
| `tore/model.py` | The model and its variants |
| `tore/tasks.py` | The state-tracking tasks |
| `train.py` | Training, and evaluation by position and by length |
| `probe.py` | Confinement time and plasma probes |
| `workspace.py` | Working-memory task and workspace battery |
| `slots_text.py` | What the slots do on text: gates, timescales, causal role |
| `slots_roles.py` | What the state knows on text, targeted edits, comparison with the GRU |
| `experiments.py` | Named suites of experiments, resumable |
| `notebooks/tore_colab.ipynb` | The same suites on a free Colab GPU |
| `test_smoke.py` | Smoke tests |
| `tools/` | Scripts that build the diagram, the figure, the results file and the page |
| `runs/` | Raw results of every run |
| `docs/SPEC.md` | Technical specification |
| `docs/RESULTS.md` | All measurements |
| `docs/ROADMAP.md` | What comes next |
| `index.html` | Presentation page |

## Credits

Idea and direction: Yann Souetre. Detailed design and code: Claude (Anthropic), at his request.

To cite this work, see [`CITATION.cff`](CITATION.cff).

## License

Code: [MIT](LICENSE). Text, figures and results: [CC BY 4.0](LICENSE-docs.md). Please attribute as "Tore, Yann Souetre, https://github.com/yannsouetre/tore".
