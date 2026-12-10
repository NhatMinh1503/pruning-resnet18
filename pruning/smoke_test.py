"""Smoke test for everything in pruning/ (P4: reproducibility).

Owner: Hoa.

Runs every pruning/ entry point once with an untrained model and fake data
(no GPU, no dataset, no checkpoint), writes all outputs to a temporary folder,
and checks:

  1. every script exits with code 0,
  2. every CSV it should write exists, has the documented header and >= 1 row,
  3. magnitude + iterative pruning gives the SAME mask as one-shot
     (the invariant behind the BN-aware experiment; it holds for any weights),
  4. the four pruning/ figures can be regenerated from the committed CSVs,
  5. nothing under results/ was modified.

Numbers produced here are meaningless; only "does the pipeline run" is tested.

    python pruning/smoke_test.py          # about 1-3 min on a laptop CPU
    python pruning/smoke_test.py --keep   # keep the temporary folder to inspect it
"""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO_ROOT, "results")

# expected CSV headers (also documented in pruning/README.md)
HEADERS = {
    "layer_sparsity.csv": ["method", "sparsity", "layer", "num_params", "layer_sparsity"],
    "ablation_layers.csv": ["config", "method", "sparsity", "excluded", "real_sparsity", "acc_raw"],
    "ablation_stages.csv": ["config", "method", "sparsity", "layer_sparsity", "real_sparsity",
                            "acc_raw"],
    "structured_raw.csv": ["method", "ratio", "params_m", "file_size_mb", "flops_m",
                           "latency_cpu_ms", "latency_gpu_ms", "acc_before_finetune",
                           "acc_after_finetune", "seed"],
    "bn_recalib.csv": ["method", "sparsity", "real_sparsity", "acc_raw", "acc_bn_recalib",
                       "n_calib", "seed"],
    "bn_recalib_ncalib.csv": ["method", "sparsity", "n_calib", "acc_bn_recalib", "seed"],
    "bn_aware.csv": ["method", "criterion", "schedule", "sparsity", "real_sparsity", "acc_raw",
                     "acc_bn_recalib", "n_calib", "seed"],
    "bn_aware_stages.csv": ["method", "criterion", "schedule", "sparsity", "stage",
                            "stage_sparsity"],
}
FIGURES = ["q2_stage_ablation.png", "q3_bn_recalib.png", "q2_bn_aware.png", "q2_q5_tradeoff.png"]


def tree_hash(root):
    """{relative path: sha256} of every file under root."""
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def check_csv(path, header):
    if not os.path.isfile(path):
        return f"missing {os.path.basename(path)}"
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != header:
        return f"bad header in {os.path.basename(path)}: {rows[0] if rows else '(empty)'}"
    if len(rows) < 2:
        return f"no data rows in {os.path.basename(path)}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", action="store_true", help="keep the temporary output folder")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="pruning_smoke_")
    T = lambda name: os.path.join(tmp, name)  # noqa: E731
    py = [sys.executable]
    fast = ["--num-workers", "0"]
    steps = [
        ("prune.py self-test", ["pruning/prune.py"], [], "all checks passed"),
        ("structured.py self-test", ["pruning/structured.py"], [], "all checks passed"),
        ("analyze_layers (Q2 per-layer)",
         ["pruning/analyze_layers.py", "--random-init", "--sparsities", "0.5,0.9",
          "--csv", T("layer_sparsity.csv"), "--fig", T("figures/layer_sparsity.png")],
         ["layer_sparsity.csv"], None),
        ("ablate_layers (Q2 small layers)",
         ["pruning/ablate_layers.py", "--random-init", "--smoke", "--sparsities", "0.9",
          "--csv", T("ablation_layers.csv")] + fast, ["ablation_layers.csv"], None),
        ("ablate_stages (Q2 stages)",
         ["pruning/ablate_stages.py", "--random-init", "--smoke", "--sparsities", "0.9",
          "--csv", T("ablation_stages.csv")] + fast, ["ablation_stages.csv"], None),
        ("run_structured (Q5 raw + speed)",
         ["pruning/run_structured.py", "--random-init", "--smoke", "--ratios", "0.5",
          "--ft-epochs", "0", "--csv", T("structured_raw.csv"), "--ckpt-dir", T("ckpt")] + fast,
         ["structured_raw.csv"], None),
        ("bn_recalib (Q3 BN re-calibration + n_calib sweep)",
         ["pruning/bn_recalib.py", "--random-init", "--smoke", "--sparsities", "0.9",
          "--ratios", "0.5", "--n-calib", "64", "--sweep", "--csv", T("bn_recalib.csv")],
         ["bn_recalib.csv", "bn_recalib_ncalib.csv"], None),
        ("bn_aware (Q2 BN-folded ranking, one-shot vs iterative)",
         ["pruning/bn_aware.py", "--random-init", "--smoke", "--sparsities", "0.9",
          "--ratios", "0.5", "--steps", "2", "--n-calib", "64", "--check-magnitude-iter",
          "--csv", T("bn_aware.csv")],
         ["bn_aware.csv", "bn_aware_stages.csv"], "mask == oneshot: True"),
    ]
    for fig_script in ("plot_ablation", "plot_bn_recalib", "plot_bn_aware", "plot_tradeoff"):
        steps.append((f"{fig_script} (figure from committed CSVs)",
                      [f"pruning/{fig_script}.py", "--out-dir", T("figures")], [], "Wrote"))

    before = tree_hash(RESULTS)
    failures, t_all = [], time.time()
    print(f"pruning/ smoke test, outputs -> {tmp}\n")
    for i, (name, cmd, csvs, must_print) in enumerate(steps, 1):
        t0 = time.time()
        p = subprocess.run(py + cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        out = p.stdout + p.stderr
        problems = []
        if p.returncode != 0:
            problems.append(f"exit code {p.returncode}")
        if must_print and must_print not in out:
            problems.append(f"expected output '{must_print}' not found")
        problems += [e for e in (check_csv(T(c), HEADERS[c]) for c in csvs) if e]
        status = "PASS" if not problems else "FAIL"
        print(f"[{i:2d}/{len(steps)}] {status}  {name}  ({time.time() - t0:.0f}s)")
        if problems:
            failures.append(name)
            for pr in problems:
                print(f"         - {pr}")
            print("         --- last output lines ---")
            for line in out.strip().splitlines()[-15:]:
                print(f"         {line}")

    missing = [f for f in FIGURES if not os.path.isfile(T(os.path.join("figures", f)))]
    if missing:
        failures.append("figures")
        print(f"FAIL  figures not written: {missing}")
    changed = sorted(k for k in set(before) | set(tree_hash(RESULTS))
                     if before.get(k) != tree_hash(RESULTS).get(k))
    if changed:
        failures.append("results/ untouched")
        print(f"FAIL  results/ was modified: {changed}")
    else:
        print("PASS  results/ untouched (official CSVs and figures unchanged)")

    n_ok = len(steps) + 2 - len(failures)
    print(f"\n{n_ok}/{len(steps) + 2} checks passed in {time.time() - t_all:.0f}s")
    if args.keep:
        print(f"outputs kept in {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
