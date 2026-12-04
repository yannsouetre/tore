"""Runs named suites of experiments. Finished runs are skipped, so a suite can be resumed.

Copyright (c) 2026 Yann Souetre. MIT License.

Examples:
  python experiments.py language                      # small language test, CPU is enough
  python experiments.py leak --jobs 2                 # what sets the base leak of the plasma?
  python experiments.py language_large --device cuda  # needs a GPU (free Colab T4 is fine)
"""
import argparse
import os
import shlex
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TEXT = "data/tinyshakespeare.txt"
TEXT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
VARIANTS = ["tore", "inertial", "gpt_windowed", "gpt_full"]

Z5 = "--task z5 --variant tore --seed 1 --steps 6000 --save --out runs/leak"
LANG_S = f"--task text:{TEXT} --T 128 --eval_T 128 256 512 --bsz 32 --steps 2000 --window 16 --out runs/text"
# Long sequences and a short attention window, so that anything older than about 100 characters
# can only reach the output through the plasma (or through full attention, for gpt_full).
LANG_L = (f"--task text:{TEXT} --T 512 --eval_T 512 1024 --bsz 32 --steps 6000 --lr 6e-4 --d_model 256 "
          f"--n_low 3 --n_high 3 --k_slots 16 --window 16 --out runs/text_large")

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
    # Same question with a few million parameters, in a setting where long context can matter (GPU).
    "language_large": [(f"{LANG_L} --variant {v}", False) for v in VARIANTS],
    # More seeds for the controls and for mixed training lengths.
    "seeds": [(f"--task z5 --steps 6000 --out runs/long --variant {v} --seed {s}", False)
              for v in ("inertial", "gpt_windowed") for s in (1, 2)]
             + [(f"--task z5 --steps 6000 --out runs/varlen --T 32 64 96 128 --eval_T 64 128 256 512 "
                 f"--variant {v} --seed {s}" + (" --save" if v == "tore" else ""), v == "tore")
                for v in ("tore", "gpt_full") for s in (1, 2)],
}


def stem_of(args):
    p = argparse.ArgumentParser()
    for k, d in (("--task", "z5"), ("--variant", "tore"), ("--name", ""), ("--seed", "0"), ("--out", "runs")):
        p.add_argument(k, default=d)
    a, _ = p.parse_known_args(shlex.split(args))
    return os.path.join(a.out, f"{a.task.split(':')[0]}_{a.variant}{'_' + a.name if a.name else ''}_s{a.seed}")


def run(job, device, env):
    args, probe = job
    stem = stem_of(args)
    if not os.path.exists(stem + ".json"):
        print("start", stem, flush=True)
        subprocess.run([sys.executable, "train.py", *shlex.split(args), "--device", device], check=True, env=env)
    if probe and os.path.exists(stem + ".pt") and not os.path.exists(stem + "_probe.json"):
        subprocess.run([sys.executable, "probe.py", stem, "--T", "256"], check=True, env=env,
                       stdout=subprocess.DEVNULL)
    print("done ", stem, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="+", choices=sorted(SUITES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--jobs", type=int, default=1, help="runs in parallel")
    a = ap.parse_args()
    if any(s.startswith("language") for s in a.suites) and not os.path.exists(TEXT):
        os.makedirs(os.path.dirname(TEXT), exist_ok=True)
        urllib.request.urlretrieve(TEXT_URL, TEXT)
    env = dict(os.environ)
    if a.jobs > 1:
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")   # otherwise CPU runs fight for the cores
    jobs = [j for s in a.suites for j in SUITES[s]]
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(lambda j: run(j, a.device, env), jobs))


if __name__ == "__main__":
    main()
