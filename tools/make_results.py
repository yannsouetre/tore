"""Aggregates runs/ into docs/RESULTS.md, assets/results.svg and index.html.

Copyright (c) 2026 Yann Souetre. MIT License. Run: python tools/make_results.py
"""
import csv
import glob
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {"tore": "Tore", "gpt_full": "GPT, full context", "inertial": "Inertial ablation",
         "gpt_windowed": "GPT, windowed", "gru": "Windowed GPT + GRU memory", "tore_v1": "Tore v1 (competitive slots)", "tore_v1b": "Tore v1b (v1 + slot identities)",
         "tore_v1c": "Tore v1c (v1b reading one slot per token)", "tore_v1c2": "Tore v1c2 (v1b reading two slots per token)",
         "tore_v1d": "Tore v1d (v1c with all-or-none gates)", "tore_v1b_inertial": "Tore v1b, plasma reset at every block", "tore_v1b_full": "Tore v1b with full attention",
         "gru_full": "Full-context GPT + GRU memory"}
COLORS = {"tore": "#257de0", "gpt_full": "#f47230"}   # validated categorical slots 1 and 2
ORDER = ["tore_v1b_full", "gru_full", "tore_v1b", "tore_v1c", "tore_v1c2", "tore_v1d", "tore_v1b_inertial", "tore_v1", "tore", "gru", "gpt_full", "inertial", "gpt_windowed"]


def load(folder):
    runs = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", folder, "z5_*_s*.json"))):
        if f.endswith("_probe.json"):
            continue
        d = json.load(open(f))
        runs.setdefault(d["variant"], []).append(d)
    return runs


def quarters(rs, T):
    """Mean, min and max over seeds of the accuracy per quarter at test length T."""
    rows = [r["eval"][str(T)]["quarters"] for r in rs if str(T) in r["eval"]]
    return [(st.mean(c), min(c), max(c)) for c in zip(*rows)], len(rows)


def cell(m):
    mean, lo, hi = m
    return f"{mean:.2f}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{mean:.2f} ({lo:.2f}–{hi:.2f})"


def table(runs, lengths, label_T=None):
    out = ["| Model | Seeds | Test length | Q1 | Q2 | Q3 | Q4 |", "|---|---|---|---|---|---|---|"]
    for v in ORDER:
        if v not in runs:
            continue
        for T in lengths:
            q, n = quarters(runs[v], T)
            if n:
                note = " (training length)" if T == label_T else ""
                out.append(f"| {NAMES[v]} | {n} | {T}{note} | " + " | ".join(cell(m) for m in q) + " |")
    return "\n".join(out)


def curves(runs, T):
    """Per-block accuracy at test length T, for the seeds that recorded it."""
    res = {}
    for v, rs in runs.items():
        seeds = [r["eval"][str(T)]["blocks"] for r in rs if "blocks" in r["eval"].get(str(T), {})]
        if seeds:
            res[v] = {"seeds": seeds, "mean": [round(st.mean(c), 4) for c in zip(*seeds)]}
    return res


def load_any(folder, prefix):
    files = sorted(glob.glob(os.path.join(ROOT, "runs", folder, prefix + "_*.json")))
    return [json.load(open(f)) for f in files if not f.endswith(("_probe.json", "_slots.json", "_roles.json"))]


def language_tables(runs):
    """Validation loss in bits per character, by test length and by quarter of the sequence (mean over seeds)."""
    lengths = sorted({int(T) for r in runs for T in r["eval"]})
    T0 = str(max(runs[0]["train_T"]))
    groups = {}
    for r in runs:
        groups.setdefault((r["variant"], r.get("name") or ""), []).append(r)
    a = ["| Model | Seeds | Parameters | " + " | ".join(f"{T} characters" for T in lengths) + " |",
         "|---|---|---|" + "---|" * len(lengths)]
    b = ["| Model | Q1 | Q2 | Q3 | Q4 |", "|---|---|---|---|---|"]
    bits = lambda v: v / math.log(2)
    stat = lambda vals: (f"{st.mean(vals):.3f}" if len(vals) == 1 else f"{st.mean(vals):.3f} ({min(vals):.3f}–{max(vals):.3f})")
    for v in ORDER:
        for (variant, name), rs in sorted(groups.items()):
            if variant != v:
                continue
            label = NAMES[v] + (f" ({name})" if name else "")
            a.append(f"| {label} | {len(rs)} | {rs[0]['params'] / 1e3:.0f} k | "
                     + " | ".join(stat([bits(r["eval"][str(T)]["loss"]) for r in rs]) for T in lengths) + " |")
            b.append(f"| {label} | " + " | ".join(f"{st.mean(bits(r['eval'][T0]['loss_quarters'][i]) for r in rs):.3f}" for i in range(4)) + " |")
    return "\n".join(a), "\n".join(b), T0


def roles_tables():
    """Targeted edits on text (slots_roles.py, format 2): one table per state."""
    runs = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "*_roles.json"))):
        d = json.load(open(f))
        if d.get("format") == 2:
            runs.append((os.path.basename(f)[:-11], d))
    out = []
    for name in ("template_far", "template", "link"):
        rows = ["| Run | Open cases | Probe AUC, whole state | Best slot AUC | Whole state: way (damage) | One direction: way (damage) | Best single slot: way | Sum over slots |",
                "|---|---|---|---|---|---|---|---|"]
        for stem, d in runs:
            e = d["states"][name]
            ed = e.get("edit")
            if not ed:
                continue
            span = e["signature_prob_when_open"] - ed["signature_prob_when_closed"]
            way = lambda m: m["signature_prob_change"] / span
            pair = lambda a, b: f"{way(ed[a]):.2f} ({ed[b]['loss_added']:.3f})" if a in ed else "n/a"
            ws = [way(m) for m in ed.get("slot_from_open", [])]
            rows.append(f"| `{stem}` | {e['open_cases']} | {e.get('auc_whole_state', float('nan')):.3f} | "
                        + (f"{max(e['auc_by_slot']):.3f}" if "auc_by_slot" in e else "no slots") + " | "
                        + pair("whole_from_open", "whole_from_closed") + " | " + pair("direction_from_open", "direction_from_closed") + " | "
                        + (f"{max(ws):.2f} | {sum(ws):.2f}" if ws else "no slots | no slots") + " |")
        if len(rows) > 2:
            out += [f"State: `{name}`", "", *rows, ""]
    return out


def slots_text_table():
    rows = ["| Run | Loss (bits) | Gate all-or-none | Slots holding content over 128 bytes | Longest median half-life | Foreign plasma: loss added at 0-3 / 4-15 / 16+ blocks | Slots that matter |",
            "|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "*_slots.json"))):
        d = json.load(open(f))
        w = d["whole_plasma_transplant"]
        rows.append(f"| `{os.path.basename(f)[:-11]}` | {d['loss_bits']:.3f} | {d['all_or_none']:.2f} | "
                    f"{d['slots_holding_over_128_bytes']} of {d['slots']} | {max(d['half_life_bytes']):.0f} bytes "
                    f"(limit {d['half_life_limit_bytes']}) | " + " / ".join(f"{v:.3f}" for v in w.values())
                    + f" | {d['slots_that_matter']} of {d['slots']} |")
    return "\n".join(rows) if len(rows) > 2 else None


LEAK_LABELS = {"ref": "Reference (8 slots, 2 laps)", "k16": "16 slots", "laps1": "1 lap", "laps4": "4 laps",
               "nonorm": "No normalisation of the plasma", "gate0": "Gate starts half open",
               "d128": "Width 128 instead of 64", "long": "Three times the training budget",
               "long_d128_k16": "Three times the budget, width 128 and 16 slots"}


def leak_table():
    rows = ["| Change | τ output | Leak per block, in range | Leak per block, beyond | Tokens 49–64 | Tokens 65–96 |",
            "|---|---|---|---|---|---|"]
    pc = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"
    runs = sorted(load_any("leak", "z5"), key=lambda r: list(LEAK_LABELS).index(r["name"]) if r["name"] in LEAK_LABELS else 99)
    for r in runs:
        f = os.path.join(ROOT, "runs", "leak", f"z5_tore_{r['name']}_s{r['seed']}_probe.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        tau = "not reached" if d["tau_output_tokens"] is None else f"{d['tau_output_tokens']:g} tokens"
        rows.append(f"| {LEAK_LABELS.get(r['name'], r['name'])} | {tau} | {pc(d['leak_per_block_in_training_range'])} | "
                    f"{pc(d['leak_per_block_beyond'])} | {r['eval']['64']['quarters'][3]:.2f} | "
                    f"{r['eval']['128']['quarters'][2]:.2f} |")
    return "\n".join(rows) if len(rows) > 2 else None


def csv_best(folder):
    """(variant, steps completed, best validation loss, step of the best) from the training logs."""
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", folder, "*.csv"))):
        rows = list(csv.DictReader(open(f)))
        if not rows or "val_loss" not in rows[0]:
            continue
        best = min(rows, key=lambda r: float(r["val_loss"]))
        variant = os.path.basename(f).split("_", 1)[1].rsplit("_s", 1)[0]
        out.append((variant, int(rows[-1]["step"]), float(best["val_loss"]), int(best["step"])))
    return out


WS_ROWS = [
    ("Behaviour", None),
    ("Accuracy, delay of 32 tokens (trained)", ("by_delay", "32")),
    ("Accuracy, delay of 128 tokens", ("by_delay", "128")),
    ("Accuracy, delay of 256 tokens", ("by_delay", "256")),
    ("Accuracy with 8 items to hold (trained on at most 6)", ("by_load", "8")),
    ("Broadcast: unseen pairs of key and query type", ("broadcast_held_out",)),
    ("Readout", None),
    ("Stored values readable by a linear probe", ("readout",)),
    ("Distractor values readable", ("readout_distractors",)),
    ("Selectivity (1 = only useful content is kept)", ("selectivity",)),
    ("Share of an item's content found in its best single slot", ("localisation_by_key",)),
    ("Causal role", None),
    ("Subspace swap: answer follows the donor", ("swap_subspace", "target_follows_donor")),
    ("Subspace swap: other answers unchanged", ("swap_subspace", "others_unchanged")),
    ("Single-slot swap: answer follows the donor", ("swap_best_slot", "target_follows_donor")),
    ("Single-slot swap: other answers unchanged", ("swap_best_slot", "others_unchanged")),
    ("Maintenance without refresh", None),
    ("Injected state still drives answers after 128 tokens", ("injection_survival", "128", "follows_injected")),
    ("Injected state still drives answers after 256 tokens", ("injection_survival", "256", "follows_injected")),
    ("Ignition", None),
    ("Width of the transition (share of the input range)", ("ignition_width",)),
    ("All-or-none index (1 = stored or not, nothing between)", ("ignition_all_or_none",)),
    ("Gate opening", None),
    ("On useful pairs", ("gate", "useful_pairs")),
    ("On distractor pairs only", ("gate", "distractor_pairs_only")),
    ("On filler", ("gate", "filler_only")),
]


def workspace_table():
    runs = {}
    for r in load_any("workspace", "bind"):
        runs.setdefault(r["variant"], []).append(r)
    if not runs:
        return None
    cols = [v for v in ORDER if v in runs]
    def get(r, path):
        for k in path:
            r = r.get(k) if isinstance(r, dict) else None
        return r
    out = ["| Measure | " + " | ".join(f"{NAMES[v]} ({len(runs[v])})" for v in cols) + " |", "|---|" + "---|" * len(cols)]
    for label, path in WS_ROWS:
        if path is None:
            out.append(f"| **{label}** |" + " |" * len(cols))
            continue
        cells = []
        for v in cols:
            vals = [x for x in (get(r, path) for r in runs[v]) if x is not None]
            cells.append(cell((st.mean(vals), min(vals), max(vals))) if vals else "n/a")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def probes(folder):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", folder, "*_probe.json"))):
        d = json.load(open(f))
        d["name"] = os.path.basename(f).replace("_probe.json", "")
        out.append(d)
    return out


def figure(cv, T, block, train_T, chance, path):
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=100)
    x = [(b + 0.5) * block for b in range(T // block)]
    for v in ("gpt_full", "tore"):
        if v not in cv:
            continue
        for s in cv[v]["seeds"]:
            ax.plot(x, s, color=COLORS[v], lw=1, alpha=0.3, solid_capstyle="round")
        ax.plot(x, cv[v]["mean"], color=COLORS[v], lw=2, label=NAMES[v], solid_capstyle="round")
    ax.axhline(chance, color="#c9c9c9", lw=1)
    ax.text(T - 2, chance + 0.02, "chance", ha="right", va="bottom", color="#666666", fontsize=9)
    ax.axvline(train_T, color="#c9c9c9", lw=1)
    ax.text(train_T + 3, 1.03, "training length", ha="left", va="bottom", color="#666666", fontsize=9)
    ax.set_xlim(0, T); ax.set_ylim(0, 1.0)
    ax.set_xticks(range(0, T + 1, 32)); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Position in the sequence (tokens)", color="#666666", fontsize=10)
    ax.set_ylabel("Accuracy", color="#666666", fontsize=10)
    ax.tick_params(colors="#666666", labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c9c9c9")
    ax.grid(axis="y", color="#ebebeb", lw=1); ax.set_axisbelow(True)
    hs, ls = ax.get_legend_handles_labels()
    ax.legend(hs[::-1], ls[::-1], loc="upper right", frameon=False, fontsize=10, labelcolor="#191919",
              bbox_to_anchor=(1.0, 0.92))
    ax.set_title("Who still knows the running sum? Trained on 64 tokens, tested on 256",
                 loc="left", fontsize=11, color="#191919", pad=22)
    fig.tight_layout()
    fig.savefig(path, format="svg", facecolor="white")
    plt.close(fig)


def main():
    long, short, varlen = load("long"), load("short"), load("varlen")
    any_run = next(iter(long.values()))[0]
    block, chance, train_T = any_run["config"]["block"], any_run["chance"], max(any_run["train_T"])
    cv = curves(long, 256)
    figure(cv, 256, block, train_T, chance, os.path.join(ROOT, "assets", "results.svg"))
    pr_long, pr_var = probes("long"), probes("varlen")

    md = ["# Results", "",
          "Copyright (c) 2026 Yann Souetre. CC BY 4.0. Generated by `tools/make_results.py` from the raw files in `runs/`.", "",
          "Task: running sum modulo 5 (`z5`). Chance is 0.20. Models of about 300 k parameters "
          "(d=64, K=8 slots, block of 8 tokens, attention window of 8), trained on CPU. "
          "Accuracy is given per quarter of the sequence, from start (Q1) to end (Q4). "
          "Where several seeds exist the cell shows the mean and, in brackets, the lowest and highest seed.", "",
          "## Main experiment: 6,000 steps, trained on 64 tokens", "", table(long, [64, 128, 256], 64), "",
          "![Accuracy by position](../assets/results.svg)", "",
          "The figure uses the seeds that recorded per-block accuracy; thin lines are individual seeds.", ""]
    if varlen:
        md += ["## Training on variable lengths (32 to 128 tokens), one seed", "",
               table(varlen, [64, 128, 256, 512]), ""]
    if pr_long or pr_var:
        md += ["## Confinement time", "",
               "Measured with `probe.py`. Survival is `(accuracy - chance) / (1 - chance)`; a confinement time τ is "
               "the number of tokens after which survival falls below 0.5.", "",
               "- **τ output**: on the model's own answers.",
               "- **τ fact**: on a linear probe that reads the very first token of the sequence back from the plasma. "
               "It says how long one fact written into the plasma stays readable.",
               "- **Leak per block**: share of output survival lost per block of 8 tokens, inside the training "
               "length and just beyond it.",
               "- **State probe**: accuracy of a linear probe that tries to read the running sum itself from the "
               "plasma, averaged over positions. Chance is 0.20.",
               "- **Gate**: mean opening of the confinement gate (0 = keep the old state, 1 = overwrite it).", "",
               "| Run | Tested on | τ output | τ fact | Leak per block, in range | Leak per block, beyond | State probe | Gate |",
               "|---|---|---|---|---|---|---|---|"]
        for d in pr_long + pr_var:
            fmt = lambda v, suf="": "not reached" if v is None else f"{v:g}{suf}"
            pc = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"
            folder = "varlen" if d in pr_var else "long"
            md.append(f"| `{folder}/{d['name']}` | {d['T']} tokens | {fmt(d['tau_output_tokens'], ' tokens')} | "
                      f"{fmt(d['tau_fact_tokens'], ' tokens')} | {pc(d['leak_per_block_in_training_range'])} | "
                      f"{pc(d['leak_per_block_beyond'])} | {d['state_probe_mean']:.2f} | {st.mean(d['gate'][1:]):.2f} |")
        md.append("")
    lt = leak_table()
    if lt:
        md += ["## What sets the leak? One change at a time", "",
               "Each row changes one thing in the reference Tore (seed 1, trained on 64 tokens, 6,000 steps unless "
               "stated). The last two columns are accuracies.", "", lt, ""]
    ws = workspace_table()
    if ws:
        md += ["## Working-memory battery: does the state behave like a workspace?", "",
               "Task and measures are described at the top of `workspace.py`. Key-value pairs are shown among "
               "filler and distractors; after a delay longer than the reach of attention, queries ask for a value. "
               "Chance is 0.06. The number of seeds is given after each model name; cells show the mean and, in "
               "brackets, the lowest and highest seed. The full-context GPT has no persistent state, so only its "
               "behaviour is measured.", "", ws, ""]
    budget = load("budget")
    if budget:
        md += ["## Three times the training budget (18,000 steps)", "",
               "Same task and models as the main experiment, trained three times longer.", "",
               table(budget, [64, 128, 256], 64), ""]
    interrupted = csv_best("text_large")
    if interrupted:
        md += ["## Language, larger models on Shakespeare (interrupted run)", "",
               "Models of 6.7 M parameters on sequences of 512 characters, attention window of 16. The corpus "
               "(1 M characters) is far too small for models of this size: validation loss is at its lowest after "
               "about 600 steps and rises afterwards (overfitting). The run was stopped before the two GPT "
               "baselines were trained, so it says nothing about a gain. Validation loss in bits per character, "
               "measured on a small sample during training.", "",
               "| Model | Steps completed | Best validation loss | Reached at step |", "|---|---|---|---|"]
        md += [f"| {NAMES[v]} | {n:,} | {b / math.log(2):.3f} | {at:,} |" for v, n, b, at in interrupted] + [""]
    for folder, prefix, title, what in (
            ("text", "text", "Language, small models",
             "Next-character prediction on Shakespeare (about 1 M characters, last 10% held out)."),
            ("enwik8", "bytes", "Language, larger models on Wikipedia",
             "Next-byte prediction on enwik8 (100 MB of Wikipedia, last 10% held out).")):
        runs = load_any(folder, prefix)
        if runs:
            a, b, T0 = language_tables(runs)
            r0 = runs[0]
            md += [f"## {title}", "",
                   f"{what} "
                   f"Width {r0['args']['d_model']}, {r0['args']['k_slots']} slots, attention window of "
                   f"{r0['args']['window']} characters for Tore and the windowed models, trained on sequences of "
                   f"{T0} characters for {r0['steps']:,} steps, one seed. "
                   "Validation loss in bits per character: lower is better.", "",
                   "Where several seeds exist the cell shows the mean and, in brackets, the lowest and highest seed.", "",
                   "By test length:", "", a, "",
                   f"By quarter of the sequence, at the training length ({T0} characters):", "", b, ""]
    stt = slots_text_table()
    if stt:
        md += ["## What the slots do on text", "",
               "Measured with `slots_text.py` on held-out text of 1,024 bytes. Gate all-or-none: share of gate "
               "openings below 0.1 or above 0.9. Half-life: bytes a slot's content survives before half of it is "
               "overwritten. Foreign plasma: the whole state is replaced by that of another text, and the loss "
               "added afterwards is given by distance. Slots that matter: slots whose replacement adds more than "
               "0.002 bits in the next 4 blocks.", "", stt, ""]
    rt = roles_tables()
    if rt:
        md += ["## Reading and editing the state on text", "",
               "Measured with `slots_roles.py` on held-out text of 2,048 bytes, in the second half. States at the start "
               "of a block: `template` (a template is open), `template_far` (open for at least 96 bytes, beyond the "
               "reach of local attention), `link` (a link is open). A text where nothing is open receives the whole "
               "state, one direction of it, or one slot, from a text where it is open. Way: how far the probability of "
               "the bytes typical of the open state moves, as a share of the distance between closed and open texts. "
               "Damage: loss added, in bits, by the same edit with a donor where nothing is open.", "", *rt]
    if short:
        md += ["## First run: 2,000 steps, one seed (4 December 2026)", "", table(short, [64, 128, 256], 64), ""]
    md += ["## What these results do not show", "",
           "- The task is easy and the models are tiny. Nothing here says how Tore behaves on language.",
           "- Few seeds, so the spread is only indicative.",
           "- The GPT baselines were not tuned, and the matching is in parameters, not in compute.",
           "- Runs were stopped at a fixed number of steps, not at convergence.",
           "- The readability loss (J loss), the S5 task and the divertor are untested.", ""]
    open(os.path.join(ROOT, "docs", "RESULTS.md"), "w").write("\n".join(md))

    data = {"block": block, "chance": chance, "train_T": train_T, "T": 256, "curves": cv,
            "names": NAMES, "colors": COLORS,
            "quarters": {v: {str(T): [m[0] for m in quarters(long[v], T)[0]] for T in (64, 128, 256)}
                         for v in long},
            "seeds": {v: len(rs) for v, rs in long.items()},
            "varlen": {v: {T: e["quarters"] for T, e in rs[0]["eval"].items()} for v, rs in varlen.items()},
            "probes": [{k: d[k] for k in ("name", "T", "tau_output_tokens", "tau_fact_tokens")} for d in pr_long + pr_var]}
    tpl = os.path.join(ROOT, "tools", "page_template.html")
    if os.path.exists(tpl):
        html = open(tpl).read().replace("__DATA__", json.dumps(data, separators=(",", ":")))
        html = html.replace("__DIAGRAM__", open(os.path.join(ROOT, "assets", "architecture.svg")).read())
        open(os.path.join(ROOT, "index.html"), "w").write(html)
    print(open(os.path.join(ROOT, "docs", "RESULTS.md")).read())


if __name__ == "__main__":
    main()
