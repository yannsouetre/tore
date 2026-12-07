# Tore: working notes for Claude

Read this file first, then `docs/ROADMAP.md`. Update both at the end of every session.

Copyright (c) 2026 Yann Souetre.

## What this is

A research prototype: a GPT extended with a persistent latent state (the "plasma"), after a tokamak analogy. Pure experimentation, no application in view.

Idea and direction: Yann Souetre. Detailed design and code: Claude (Anthropic), at his request.

## Rules of the project

- **Everything in the repository is in English** (README, docs, code, page, notebook, Whiteboard).
- **Say as soon as it is perceptible that the project is pointless.** Keep the "Candid assessment" section of `docs/ROADMAP.md` current and state the verdict in every report. Do not oversell; say what is not tested and what already exists elsewhere.
- **Objectives, restated on 5 December 2026.** Not a performance gain as such. (1) Performance must not degrade significantly against a classic GPT, and ideally improves. (2) An emergent structure must be identified in the J-space of the torus, with a typology or an interest compared with the J-space of classic GPTs. The underlying question and the evaluation criteria are in `docs/ROADMAP.md` ("Workspace criteria"). Make no claim about consciousness: report functional properties only, as the published workspace studies do.
- **Language must be tested**, not only toy tasks.
- **Heavy runs go to Google Colab**, not to the sandbox.
- Licenses: MIT for code, CC BY 4.0 for text, figures and results.
- **Keep notes so that nothing is lost** from one session to the next: this file, `docs/ROADMAP.md`, `docs/SPEC.md`.
- Header "Copyright (c) 2026 Yann Souetre" in every file. Credit line: "Idea and direction: Yann Souetre. Detailed design and code: Claude (Anthropic), at his request."

## How a session goes

1. Attach the repository `yannsouetre/tore` with push access, read this file and the roadmap.
2. When a `results.zip` comes back from Colab: unzip it in a separate folder, copy only the new `runs/<suite>/*.json` and `*.csv` into the repository, run `python tools/make_results.py`, read the numbers, then update README, page template, roadmap.
3. Work on the branch `claude/prototype-v0`, then fast-forward `main` and push both.
4. Report, short: what works, what is measured, what is not, the candid verdict, the next step.
5. If new Colab runs are needed: add a suite to `experiments.py`, rebuild `notebooks/tore_colab.ipynb`, provide the notebook and a fresh `tore.zip` (`git archive --format=zip -o tore.zip HEAD`).

## Colab procedure that works

- Import the notebook, set Runtime → Change runtime type → T4 GPU (or L4), then Runtime → Run all.
- First cell: if the clone fails (private repository, normal red "fatal" line), upload `tore.zip`.
- Second cell mounts Google Drive and keeps `runs/` in the Drive folder `tore_runs`. Finished runs are skipped on a rerun, so disconnections cost nothing.
- Last cell packs and downloads `results.zip`. To stop early: interrupt the running cell, run the last cell alone.
- The top-right label can say "Connecting" while everything runs: ignore it. If Colab says that no GPU backend is available: cancel, never continue without a GPU, try another GPU type or wait some hours. An inactivity disconnection overnight is harmless once Drive is mounted.
- Speeds on a T4: a 6,000-step z5 run takes about 11 minutes, an enwik8 run of 4,000 steps about 27 minutes. The plasma loop in Python is the bottleneck, not the GPU.

## Running things in the Claude sandbox

- Two CPU cores, no GPU. A 6,000-step z5 run takes about half an hour. Programs stop when the reply ends, so long runs mean waiting inside the turn. Prefer Colab.
- Several processes side by side need `OMP_NUM_THREADS=1` each, otherwise they slow each other down ten times.
- In bash, `export X=1 && (a) & (b) & wait` only exports for the first job. Export on its own line first.
- `pip install --break-system-packages torch` from PyPI works; the pytorch.org CPU index is blocked. enwik8 cannot be downloaded here.
- When renaming result files with a script, never let source and destination be the same path (a file was deleted that way once and restored from git).

## Experimental pitfalls already met

- Stacked local attention reaches `(window - 1) × layers` tokens. Test sequences must exceed it or the windowed baseline cheats.
- A language test says nothing about the plasma unless full attention clearly beats the windowed GPT in that setting. Check that gap first. The measure of success is the share of that gap Tore recovers.
- Tiny Shakespeare is too small: no long-range benefit with small models, overfitting within about 600 steps with large ones. Use enwik8 (`bytes:` task).
- Run-to-run noise is large: the same seed and settings gave τ = 162 and 118 on two GPU runs. Use several seeds before believing a difference.
- Baselines must get the same training budget. The first lead of Tore inside the training length came from an under-trained GPT.
- `workspace.py` is self-contained (its own task, training loop and measurements). The model accepts `hook(b, state)` to read or replace the state before block b, and `embeds` to feed edited embeddings; both are used by the battery.
- The J loss is meaningless on tasks with random inputs. The plasma state is not readable by linear or small MLP probes so far.
- The full-context GPT is unstable across seeds on enwik8 (1.61 and 1.73 bits per byte, where other models differ by less than 0.01). Quote any "share of the gap recovered" with that caveat, and run more seeds of it.
- `slots_text.py` needs a run saved with `--save`. The enwik8 runs before 6 December were not saved. In `experiments.py` a job tagged `"slots_text"` runs the analysis right after training; `.pt` files stay on Drive and are left out of `results.zip`.
- On a T4, `--jobs 2` on enwik8 brings nothing: each run takes about 60 minutes instead of 28. Use one job at a time for enwik8 and quote durations accordingly (the eleven runs of `v1b_language` took about five and a half hours).
- **Check that Google Drive was connected** before reading a `results.zip`: if every older file carries the same date (the date of `tore.zip`), `runs/` was a local copy and saved models were neither read nor kept. The notebook now prints "Saved models found on Drive: N" or a loud warning; check what it printed when something is missing.
- In `experiments.py`, a `slots_roles` job whose results exist but whose `.pt` is missing trains a copy named `saved` (stem `bytes_<variant>_saved_s<seed>`), so that results already quoted are never overwritten.
- A probe's direction is a reading direction: moving the state along it changes nothing. For edits along one direction use the difference of class means (done in `slots_roles.py`).
- A state that started less than 90 bytes ago (a link) can be known by the token path alone through stacked local attention. To test the plasma, use states open for longer (`template_far`, 96 bytes).
- The loss added by an edit with an "open" donor mixes damage and success (the model is misled on purpose). Damage is the loss added by the same edit with a "closed" donor.
- `slots_roles.py` reads saved models from the Drive folder (`tore_runs/enwik8/*.pt`); a job whose `.json` exists is not trained again, so listing a saved run in a suite only runs the analysis.
- From 6 December, numbers quoted in a report are computed in Claude Science cells (cloud copy, since the runs are in the cloud workspace); the repository's own scripts and tests still run in the shell.
- `index.html` and `docs/RESULTS.md` are generated: edit `tools/page_template.html` and `tools/make_results.py`, then run `python tools/make_results.py`.

## The project is closed (7 December 2026)

The last run (`last_attempt`, Tore v1c) failed by the criteria written before it: reading one slot per token cost the lead over the GRU (1.733 bits per byte against 1.711 for v1b and 1.736 for the GRU), the best single slot moved the prediction 0.08 to 0.12 of the way where 0.40 was needed, and the memory got shorter. It had been decided that the project would stop after that run. README, page, roadmap and results carry the final conclusion. **The repository is public.** GitHub Pages can serve `index.html` (Settings → Pages → Deploy from a branch → `main`, folder `/ (root)`).

No new Tore experiment is planned. Any later work is done elsewhere. The history of the evidence follows, kept as written at the time.

## State of the evidence

See "What we know" and "Candid assessment" in `docs/ROADMAP.md`. In short (6 December 2026, evening): the plasma works as a persistent state; on a toy task this only reproduces what recurrence is known to do; Tore v0 is refuted on language and never learns the working-memory task. Tore v1b (`tore_v1b`, competitive slots, one gate per slot, a fixed learned identity per slot) builds a clean one-item-per-slot store, editable slot by slot, in four runs out of five on the battery (GRU: none). On enwik8 with a 16-byte window: v1b 1.711 bits per byte on five seeds, GRU control 1.737 on three, no overlap; with the plasma reset at every block v1b falls to 1.773, so the gain is persistence. Full-context GPT 1.647 on four seeds (noisy: 1.61 to 1.73); v1b on top of full attention 1.701 (worse), GRU on top of full attention 1.610 (one seed): objective 1 is not met, the plasma replaces attention beyond its reach and does not complement it. Tore v1 without identities has a dead plasma on text. On text the v1b slots differ by timescale (one fast slot, several holding 300 to 400 bytes) and by gate trigger (kinds of markup), consistently over three seeds; what they hold is unknown and the GRU has not been examined the same way. The mechanism is close to Recurrent Independent Mechanisms (2019) and Recurrent Entity Networks (2017); interpretable memory cells on text are known since Karpathy et al. (2015). Verdict: not pointless, ceiling visible; the open question is whether targeted slot edits work on text and the GRU cannot match them. Prepared for Colab: `slot_roles` (`slots_roles.py` on saved models, plus a saved GRU and a saved Tore v0). The criteria are in the roadmap. Always compare with the `gru` control.

Seventh session, first attempt (6 December, night): Google Drive was not connected, so only the controls were analysed. The GRU keeps text-specific context over a similar distance as v1b, a probe reads from it whether a link is open (AUC 0.998), and a whole-state transplant moves the prediction 22% of the way; in Tore v0 the sixteen slots are copies of one another. So maintenance, reading and whole-state editing on text are not specific to Tore; only slot-level structure can be. The decisive comparison (best slot edit in v1b against the best one-direction edit in the GRU, damage measured by the closed-donor control) is prepared again as `slot_roles` with `slots_roles.py` format 2.

Seventh session, second attempt (6 December, late): the decisive test ran (Drive connected). For "a template has been open for at least 96 bytes": every model's state can be read (AUC 0.998 or more; 90 cases in the sample); a one-direction edit moves the prediction 40% of the way in the GRU (damage 0.015 bits), 19 to 24% in Tore v1b, and the best single slot of v1b 9 to 16%; single-slot effects sum to half of the whole-plasma effect; the best-read slot has no causal effect alone. Slots of v1b fall into two kinds (fast: punctuation and markup; slower: words) in all three models. **Objective 2 in the strong sense is not met on text by the criterion written beforehand: the GRU state is as readable and easier to edit.** What stands: the one-item-per-slot store on the synthetic task (GRU fails there), the 0.026-bit lead on enwik8 with a short window, a descriptive typology of slots. Verdict: not pointless as a small honest study, ceiling reached with this architecture; three options (stop and write up; one last architectural attempt forcing locality or closing the loop; change the question).

Decision of 6 December: one last architectural attempt, one last Colab run, then stop. Prepared: `last_attempt` (Tore v1c: each high layer reads one slot per token; two seeds, plus one seed reading two slots), with success, partial and failure criteria written in the roadmap. After that run: report, final update of README and roadmap, and no further Tore experiments.

**After the last run** the repository becomes public, whatever the conclusion. What Tore taught, for any later work, is in the roadmap ("What Tore taught").

On 6 December the initial leads were questioned; the "Bolder directions" section of the roadmap lists five, none started. Boldness does not relax the rule on overselling. Decision of 6 December evening: concentrate on objective 2; the larger-scale test of objective 1 is not to be prepared.
