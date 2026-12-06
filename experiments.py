"""Runs named suites of experiments. Finished runs are skipped, so a suite can be resumed.

Copyright (c) 2026 Yann Souetre. MIT License.

Examples:
  python experiments.py language                      # small language test, CPU is enough
  python experiments.py leak --jobs 2                 # what sets the base leak of the plasma?
  python experiments.py language_large --device cuda  # needs a GPU (a Colab T4 is fine)
  python experiments.py decisive --device cuda        # seeds and the GRU control on language
  python experiments.py workspace --device cuda --jobs 3  # the working-memory battery (objective 2)
  python experiments.py v1b_language --device cuda --jobs 2  # is the lead of Tore v1b on language real, and what is it made of?
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

TEXT = "data/tinyshakespeare.txt"
TEXT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ENWIK8 = "data/enwik8"
ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"
VARIANTS = ["tore", "inertial", "gpt_windowed", "gpt_full"]

Z5 = "--task z5 --variant tore --seed 1 --steps 6000 --save --out runs/leak"
LANG_S = f"--task text:{TEXT} --T 128 --eval_T 128 256 512 --bsz 32 --steps 2000 --window 16 --out runs/text"
# Long sequences and a short attention window, so that anything older than about 100 bytes can only
# reach the output through the plasma (or through full attention, for gpt_full). The corpus is
# enwik8 (100 MB of Wikipedia): large enough that these models do not overfit, unlike Shakespeare.
# Blocks of 16 and a single lap keep the plasma loop four times shorter (laps hardly matter, see RESULTS).
LANG_L = (f"--task bytes:{ENWIK8} --T 512 --eval_T 512 1024 --bsz 32 --steps 4000 --lr 6e-4 --d_model 256 "
          f"--n_low 3 --n_high 3 --k_slots 16 --block 16 --n_laps 1 --window 16 --out runs/enwik8")
BUDGET = "--task z5 --steps 18000 --out runs/budget"

SUITES = {
    # One change at a time against the reference Tore: what sets the leak per block?
    "leak": [(f"{Z5} --name ref", True),
             (f"{Z5} --name k16 --k_slots 16", True),
             (f"{Z5} --name laps1 --n_laps 1", True),
             (f"{Z5} --name laps4 --n_laps 4", True),
             (f"{Z5} --name nonorm --no_out_norm", True),
             (f"{Z5} --name gate0 --gate_bias 0", True),
             (f"{Z5} --name d128 --d_model 128", True),
             (f"{Z5} --name long --steps 18000", True)],
    # Does persistence help on language? Small models, character level.
    "language": [(f"{LANG_S} --variant {v}", False) for v in VARIANTS],
    # Same question with a few million parameters on a large corpus, where long context can matter (GPU).
    "language_large": [(f"{LANG_L} --variant {v}", False) for v in VARIANTS],
    # Is the gain still there when both models get three times the training budget?
    "budget": [(f"{BUDGET} --variant tore --seed {s} --save", True) for s in (1, 2)]
              + [(f"{BUDGET} --variant gpt_full --seed {s}", False) for s in (1, 2)]
              + [(f"{Z5} --name long_d128_k16 --steps 18000 --d_model 128 --k_slots 16", True)],
    # Is the small gain on language real, and does the Tore design beat a classic recurrent memory?
    # Ordered so that the most informative runs come first.
    "decisive": [(f"{LANG_L} --variant gru", False),
                 (f"{LANG_L} --variant tore --seed 1", False),
                 (f"{LANG_L} --variant gpt_windowed --seed 1", False),
                 (f"{LANG_L} --variant gru --seed 1", False),
                 (f"{LANG_L} --variant gpt_full --seed 1", False),
                 (f"{LANG_L} --variant tore --seed 2", False),
                 (f"{LANG_L} --variant gpt_windowed --seed 2", False),
                 (f"{LANG_L} --variant gru --seed 2", False),
                 (f"{LANG_L} --variant tore --name k64 --k_slots 64", False)],
    # Objective 2: does the persistent state behave like a workspace? (workspace.py, about 30 minutes a run)
    "workspace": [(f"--out runs/workspace --variant {v} --seed {s}", "workspace")
                  for s in (0, 1, 2) for v in ("tore_v1", "tore", "gru", "gpt_full")],
    # Does a fixed identity per slot stop the slots from collapsing together? More seeds for v1 and the GRU.
    "workspace2": [(f"--out runs/workspace --variant tore_v1b --seed {s}", "workspace") for s in range(5)]
                  + [(f"--out runs/workspace --variant {v} --seed {s}", "workspace") for s in (3, 4) for v in ("tore_v1", "gru")],
    # Tore v1 on language: objective 1, against the runs already made on enwik8.
    "v1_language": [(f"{LANG_L} --variant {v} --seed {s}", False) for s in (0, 1) for v in ("tore_v1b", "tore_v1")],
    # Is the lead of Tore v1b on language real, does it come from persistence, and does it survive full attention?
    "v1b_language": [(f"{LANG_L} --variant tore_v1b --seed 2 --save", "slots_text"),
                     (f"{LANG_L} --variant tore_v1b_inertial --seed 0", False),
                     (f"{LANG_L} --variant tore_v1b_full --seed 0", False),
                     (f"{LANG_L} --variant gpt_full --seed 2", False),
                     (f"{LANG_L} --variant tore_v1b --seed 3 --save", "slots_text"),
                     (f"{LANG_L} --variant gru_full --seed 0", False),
                     (f"{LANG_L} --variant tore_v1b_inertial --seed 1", False),
                     (f"{LANG_L} --variant tore_v1b_full --seed 1", False),
                     (f"{LANG_L} --variant gpt_full --seed 3", False),
                     (f"{LANG_L} --variant tore_v1b --seed 4 --save", "slots_text"),
                     (f"{LANG_L} --variant tore_v1 --seed 2 --save", "slots_text")],
    # What the state knows on text and what a targeted edit does. The three Tore v1b models and the Tore v1 model
    # were saved by v1b_language (they are not trained again); a GRU control and a Tore v0 are trained and saved.
    "slot_roles": [(f"{LANG_L} --variant tore_v1b --seed 2 --save", "slots_roles"),
                   (f"{LANG_L} --variant tore_v1b --seed 3 --save", "slots_roles"),
                   (f"{LANG_L} --variant tore_v1b --seed 4 --save", "slots_roles"),
                   (f"{LANG_L} --variant gru --seed 3 --save", "slots_roles"),
                   (f"{LANG_L} --variant tore --seed 3 --save", "slots_roles"),
                   (f"{LANG_L} --variant tore_v1 --seed 2 --save", "slots_roles")],
    # Last attempt on the architecture (6 December 2026): a bottleneck on reading. Each high layer reads one slot
    # per token (tore_v1c) or two (tore_v1c2). Does the code become local to slots on text, and at what price?
    "last_attempt": [(f"{LANG_L} --variant tore_v1c --seed 0 --save", "slots_all"),
                     (f"{LANG_L} --variant tore_v1c --seed 1 --save", "slots_all"),
                     (f"{LANG_L} --variant tore_v1c2 --seed 0 --save", "slots_all")],
    # More seeds for the controls and for mixed training lengths.
    "seeds": [(f"--task z5 --steps 6000 --out runs/long --variant {v} --seed {s}", False)
              for v in ("inertial", "gpt_windowed") for s in (1, 2)]
             + [(f"--task z5 --steps 6000 --out runs/varlen --T 32 64 96 128 --eval_T 64 128 256 512 "
                 f"--variant {v} --seed {s}" + (" --save" if v == "tore" else ""), v == "tore")
                for v in ("tore", "gpt_full") for s in (1, 2)],
}


def stem_of(args, script="train.py"):
    if script == "workspace.py":
        p = argparse.ArgumentParser()
        for k, d in (("--variant", "tore_v1"), ("--seed", "0"), ("--out", "runs/workspace")):
            p.add_argument(k, default=d)
        a, _ = p.parse_known_args(shlex.split(args))
        return os.path.join(a.out, f"bind_{a.variant}_s{a.seed}")
    p = argparse.ArgumentParser()
    for k, d in (("--task", "z5"), ("--variant", "tore"), ("--name", ""), ("--seed", "0"), ("--out", "runs")):
        p.add_argument(k, default=d)
    a, _ = p.parse_known_args(shlex.split(args))
    return os.path.join(a.out, f"{a.task.split(':')[0]}_{a.variant}{'_' + a.name if a.name else ''}_s{a.seed}")


def roles_done(stem):
    try:
        return json.load(open(stem + "_roles.json")).get("format") == 2
    except (OSError, ValueError):
        return False


def run(job, device, env):
    args, probe = job
    script = "workspace.py" if probe == "workspace" else "train.py"
    stem = stem_of(args, script)
    need = not os.path.exists(stem + ".json")
    if probe in ("slots_roles", "slots_all") and not need and not os.path.exists(stem + ".pt"):
        # The results are there but the saved model is not (it was not saved, or Google Drive is not connected):
        # the results are kept and a copy is trained under the name "saved".
        args += " --name saved"
        stem = stem_of(args, script)
        need = not os.path.exists(stem + ".pt")
        print("no saved model: using a copy,", stem, flush=True)
    if need:
        print("start", stem, flush=True)
        subprocess.run([sys.executable, script, *shlex.split(args), "--device", device], check=True, env=env)
    if probe in ("slots_text", "slots_all") and os.path.exists(stem + ".pt") and not os.path.exists(stem + "_slots.json"):
        subprocess.run([sys.executable, "slots_text.py", stem, "--device", device], check=True, env=env,
                       stdout=subprocess.DEVNULL)
    if probe in ("slots_roles", "slots_all") and os.path.exists(stem + ".pt") and not roles_done(stem):
        print("roles", stem, flush=True)
        subprocess.run([sys.executable, "slots_roles.py", stem, "--device", device], check=True, env=env,
                       stdout=subprocess.DEVNULL)
    if probe is True and os.path.exists(stem + ".pt") and not os.path.exists(stem + "_probe.json"):
        subprocess.run([sys.executable, "probe.py", stem, "--T", "256"], check=True, env=env,
                       stdout=subprocess.DEVNULL)
    print("done ", stem, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="+", choices=sorted(SUITES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--jobs", type=int, default=1, help="runs in parallel")
    a = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    if "language" in a.suites and not os.path.exists(TEXT):
        urllib.request.urlretrieve(TEXT_URL, TEXT)
    if any(s in a.suites for s in ("language_large", "decisive", "v1_language", "v1b_language", "slot_roles", "last_attempt")) and not os.path.exists(ENWIK8):
        urllib.request.urlretrieve(ENWIK8_URL, ENWIK8 + ".zip")
        with zipfile.ZipFile(ENWIK8 + ".zip") as z:
            z.extract("enwik8", "data")
    env = dict(os.environ)
    if a.jobs > 1:
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")   # otherwise CPU runs fight for the cores
    jobs = [j for s in a.suites for j in SUITES[s]]
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(lambda j: run(j, a.device, env), jobs))


if __name__ == "__main__":
    main()
