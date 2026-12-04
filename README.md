# Tore

**A transformer that keeps a thought alive between tokens.**

A GPT thinks in brief shots: it computes one token, freezes what it computed, and starts again. Tore adds a loop that sustains a latent state from one block of tokens to the next, the way a tokamak sustains a plasma.

> **Status: early research prototype.** Small models, one easy task, first measurements. Nothing here is a claim about language models at scale. See [what the results do not show](#what-the-results-do-not-show).

<p align="center"><img src="assets/architecture.svg" alt="Tore architecture: a standard GPT stack on the left, a recurrent loop holding a persistent plasma on the right" width="620"></p>

A presentation page with an interactive chart is in [`index.html`](index.html).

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

Two cautions. The same seed gives τ = 96 on a CPU and 89 on a GPU, so differences of about ten tokens are noise. And the full-context GPT has not yet been given the same threefold budget: until it has, we do not know how much of Tore's lead survives longer training.

That last point about readability is the reason the design includes a readability loss (the "J-lens"), which has not been switched on yet. A plasma you cannot inspect is exactly what this project wants to avoid.

Every number, per seed, is in [`docs/RESULTS.md`](docs/RESULTS.md).

## A first look at language: no gain yet

We ran the four models on Shakespeare, character by character (tiny models, 2,000 steps, one seed). Validation loss in bits per character, lower is better:

| Model | At the training length (128 characters) | At twice that length |
|---|---|---|
| GPT, windowed (two more layers, no plasma) | 2.35 | 2.32 |
| GPT, full context | 2.37 | 3.06 |
| Tore | 2.39 | 2.36 |
| Inertial ablation | 2.41 | 2.38 |

- **Persistence helps a little**: Tore is slightly ahead of its own ablation at every length. With one seed this is within what noise could produce.
- **It is not a gain**: a windowed GPT that spends the same parameters on two more layers does better than Tore.
- **This test could not have shown a gain.** The full-context GPT is no better than the windowed one at the training length, so in this setting there was nothing to win from long-range memory in the first place.
- **Tore stays stable on longer texts**, like the windowed GPT, where the full-context GPT breaks down beyond its training length.

A first attempt with larger models on the same corpus was stopped early: Shakespeare is far too small for models of several million parameters, which overfit within a few hundred steps. The next test uses 100 MB of Wikipedia (enwik8), sequences of 512 bytes and a short attention window, so that long-range context can matter. It needs a GPU; see below.

## What the results do not show

- The task is easy and the models are tiny. Nothing here says how Tore behaves on language.
- Three seeds, so the spread is only indicative.
- The GPT baselines were not tuned, and they are matched in parameters, not in compute.
- Runs were stopped at a fixed number of steps, not at convergence.
- On language there is no gain so far.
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

Variants: `tore`, `inertial` (plasma reset at every block), `gpt_windowed`, `gpt_full`.
Tasks: `z5` (or `zN`, running sum modulo N), `s5` (composition of permutations) and `text:<file>` (next-character prediction).

### Larger experiments on a free GPU

[`notebooks/tore_colab.ipynb`](notebooks/tore_colab.ipynb) runs the heavier suites on a free Google Colab GPU and packs the results into one file. The suites are defined in [`experiments.py`](experiments.py):

```bash
python experiments.py language                       # the small language test above (CPU)
python experiments.py leak --device cuda --jobs 2    # what sets the leak of the plasma? (done)
python experiments.py budget --device cuda --jobs 2  # Tore against the GPT at three times the budget
python experiments.py language_large --device cuda   # language on 100 MB of Wikipedia
```

## Repository layout

| Path | Content |
|---|---|
| `tore/model.py` | The model and its four variants |
| `tore/tasks.py` | The state-tracking tasks |
| `train.py` | Training, and evaluation by position and by length |
| `probe.py` | Confinement time and plasma probes |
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
