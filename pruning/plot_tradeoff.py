"""Accuracy vs effective FLOPs (Q2/Q5) and FLOPs vs real latency (Q4/Q5), final data.

Owner: Hoa.

Panel A  test accuracy after fine-tune (3 seeds, mean +/- std) vs effective
         FLOPs (zeros skipped) for Local, Global (10-90%) and Structured
         (25/50/75%); baseline band and the "baseline + 10 epochs" control.
Panels B, C  real latency (batch 64) vs effective FLOPs on CPU and on GPU,
         both from the SAME measurement session (Colab, Xeon 2 vCPU / T4).
         The dashed diagonal is "latency follows FLOPs".

Inputs (all in results/, nothing is re-measured here)
    accuracy_seeds_summary.csv        Local / Global, 3 seeds          (Khang)
    accuracy_structured_summary.csv   Structured, 3 seeds              (Khang)
    accuracy_control*.csv             baseline + 10 ep fine-tune       (Khang)
    efficiency.csv                    flops_sparse_m, Local / Global   (Canh)
    structured_efficiency.csv         flops + latency BS 1/16/64       (Canh)
Output
    results/figures/q2_q5_tradeoff.png

Earlier versions used results/structured_speed_prelim.csv (a quick CPU-only
measurement); that file is kept for the record but no longer plotted.

    python pruning/plot_tradeoff.py
    python pruning/plot_tradeoff.py --out-dir /tmp/figs   # smoke test: leave results/ untouched
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
# categorical slots 1-3 (validated: CVD dE >= 9, normal dE >= 27 on white);
# AQUA is < 3:1 on white, so every series also has its own marker + direct label.
COLORS = {"local": "#2a78d6", "global": "#eb6834", "structured": "#1baf7a"}
MARKERS = {"local": "o", "global": "^", "structured": "s"}
LABELS = {"local": "Local (unstructured)", "global": "Global (unstructured)",
          "structured": "Structured (channels removed)"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e3"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", default=R, help="folder with the input CSVs (default: results/)")
    p.add_argument("--out-dir", default=os.path.join(R, "figures"),
                   help="folder for the PNG (default: results/figures/)")
    return p.parse_args()


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(rd):
    """One table: method, sparsity, acc mean/std (after fine-tune), effective FLOPs %."""
    seeds = pd.read_csv(os.path.join(rd, "accuracy_seeds_summary.csv"))
    struct = pd.read_csv(os.path.join(rd, "accuracy_structured_summary.csv"))
    acc = pd.concat([seeds, struct])[["method", "sparsity", "after_mean", "after_std"]]

    eff = pd.read_csv(os.path.join(rd, "efficiency.csv"))
    seff = pd.read_csv(os.path.join(rd, "structured_efficiency.csv"))
    base_flops = float(eff.query("method == 'baseline'").flops_sparse_m.iloc[0])
    fl = pd.concat([eff[eff.status == "finetuned"],
                    seff[(seff.method == "structured") & (seff.status == "finetuned")]])
    fl = fl.rename(columns={"sparsity_target": "sparsity"})[["method", "sparsity", "flops_sparse_m"]]
    df = acc.merge(fl, on=["method", "sparsity"], how="inner")
    df["flops_pct"] = 100 * df.flops_sparse_m / base_flops

    base = seeds.query("method == 'baseline'").iloc[0]
    ctrl = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(rd, "accuracy_control*.csv"))))
    return df, base, ctrl.acc_after_finetune, seff, base_flops


def panel_accuracy(ax, df, base, ctrl):
    bm, bs = float(base.after_mean), float(base.after_std)
    ax.axhspan(bm - bs, bm + bs, color=GRID, alpha=0.7, lw=0,
               label=f"baseline (no pruning) {bm:.2f} ± {bs:.2f}%")
    ax.axhline(bm, color=MUTED, lw=1, ls="--")
    cm = float(ctrl.mean())
    ax.axhline(cm, color=MUTED, lw=1, ls=":", label=f"control: baseline + 10 ep fine-tune, {cm:.2f}%")
    for m in ("local", "global", "structured"):
        d = df[df.method == m].sort_values("flops_pct")
        ax.errorbar(d.flops_pct, d.after_mean, yerr=d.after_std, color=COLORS[m], lw=2,
                    marker=MARKERS[m], ms=6, mec="white", mew=1.2, capsize=2.5, elinewidth=1,
                    label=LABELS[m])
        low = d.iloc[0]  # highest sparsity = fewest FLOPs
        left = m == "structured"  # keep clear of the legend (lower right)
        ax.annotate(f"{m} {low.sparsity:.0%}: {low.after_mean:.2f}",
                    (low.flops_pct, low.after_mean), textcoords="offset points",
                    xytext=(-6, 8) if left else (6, -12), ha="right" if left else "left",
                    fontsize=7.5, color=INK)
    ax.set_xlim(0, 102)
    ax.set_ylim(93.4, 95.4)
    ax.set_xlabel("Effective FLOPs (% of baseline, zero weights skipped)", fontsize=8.5, color=INK)
    ax.set_ylabel("Test accuracy after 10-ep fine-tune (%)", fontsize=8.5, color=INK)
    ax.set_title("A. Accuracy vs compute (3 seeds, mean ± std)", fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    style(ax)


def panel_latency(ax, seff, base_flops, col, title):
    base = seff[seff.method == "baseline"].iloc[0]
    ax.plot([0, 105], [0, 105], color=MUTED, lw=1, ls="--", alpha=0.6)
    ax.text(8, 13, "latency ∝ FLOPs", fontsize=7.5, color=MUTED, rotation=38)
    ax.axhline(100, color=GRID, lw=1.2)
    for m in ("local", "global", "structured"):
        d = seff[(seff.method == m) & (seff.status == "finetuned")].sort_values("flops_sparse_m")
        x = list(100 * d.flops_sparse_m / base_flops) + [100.0]
        y = list(100 * d[col] / base[col]) + [100.0]
        ax.plot(x, y, color=COLORS[m], lw=2, marker=MARKERS[m], ms=6, mec="white", mew=1.2,
                label=LABELS[m])
        for xi, yi, s in zip(x[:-1], y[:-1], d.sparsity_target):
            ax.annotate(f"{s:.0%}", (xi, yi), textcoords="offset points", xytext=(5, 4),
                        fontsize=7, color=INK)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 125)
    ax.set_xlabel("Effective FLOPs (% of baseline)", fontsize=8.5, color=INK)
    ax.set_ylabel("Latency, batch 64 (% of baseline)", fontsize=8.5, color=INK)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    style(ax)


def main():
    args = parse_args()
    df, base, ctrl, seff, base_flops = load(args.results_dir)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150,
                             gridspec_kw={"width_ratios": [1.25, 1, 1]})
    panel_accuracy(axes[0], df, base, ctrl)
    b = seff[seff.method == "baseline"].iloc[0]
    panel_latency(axes[1], seff, base_flops, "latency_cpu_bs64_ms",
                  f"B. CPU (Xeon 2 vCPU), baseline {b.latency_cpu_bs64_ms:.0f} ms")
    panel_latency(axes[2], seff, base_flops, "latency_gpu_bs64_ms",
                  f"C. GPU (T4), baseline {b.latency_gpu_bs64_ms:.1f} ms")
    axes[2].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("Pruning trade-off, ResNet-18 / CIFAR-10: accuracy, effective FLOPs and real "
                 "latency (fine-tuned models; latency = one Colab session, seed 42)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(args.out_dir, "q2_q5_tradeoff.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
