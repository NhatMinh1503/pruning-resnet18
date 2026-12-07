# training/

Baseline training, Train -> Prune -> Fine-tune, and accuracy evaluation. Owner: Khang.

Outputs: checkpoints go to Google Drive (not Git); accuracy results go to results/accuracy.csv.

## Files

| File | Purpose |
|---|---|
| `common.py` | `build_model()` (CIFAR ResNet-18), data loaders, `train_one_epoch`, `evaluate`, seed=42 |
| `train.py` | Step 1: train baseline -> `resnet18_baseline.pt` |
| `run_pruning.py` | Step 3: local/global x 10%..90% -> prune, eval, fine-tune, eval -> `accuracy.csv` |
| `finetune_control.py` / `finetune_structured.py` / `aggregate_seeds.py` / `flops_breakdown.py` | 報告会2 experiments (see below) |
| `merge_results.py` / `plot_results.py` | Merge CSVs, draw report figures |

**Loading any checkpoint (benchmark/ too):**

```python
from training.common import build_model, load_weights
model = load_weights(build_model(), "checkpoints/resnet18_global_0.5_finetuned.pt")
```

All saved `.pt` files are plain `state_dict`s (no `weight_orig`/`weight_mask`).

## Settings

| | Baseline | Fine-tune |
|---|---|---|
| Optimizer | SGD, momentum 0.9, Nesterov, wd 5e-4 | same |
| LR | 0.1, cosine | 0.01, cosine |
| Epochs | 100 | 10 per (method, sparsity) |
| Batch | 128 | 128 |
| Augment | RandomCrop(32, pad 4) + HFlip | same |
| Seed | 42 | 42 |

Fine-tuning re-applies the pruning mask after every optimizer step, so pruned weights stay 0.

## Run on Colab

**Easiest:** open [`training/colab_training.ipynb`](colab_training.ipynb) in Colab
([open directly](https://colab.research.google.com/github/NhatMinh1503/pruning-resnet18/blob/main/training/colab_training.ipynb))
and run the cells top to bottom. GPU (T4) is preset.

One-time setup: Google Drive → *Shared with me* → right-click `pruning-project` →
**Organize → Add shortcut → My Drive**, so Colab can see it at `/content/drive/MyDrive/pruning-project`.

| Shared Drive path | Content |
|---|---|
| `pruning-project/checkpoints/` | `resnet18_baseline.pt` + `resnet18_{method}_{sparsity}_{raw\|finetuned}.pt` |
| `pruning-project/results/accuracy.csv` | Latest accuracy table (copied back to `results/` in Git) |

Manual commands (same as the notebook):

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/NhatMinh1503/pruning-resnet18.git
%cd pruning-resnet18
CK = "/content/drive/MyDrive/pruning-project/checkpoints"
!python training/train.py --data-dir /content/data --ckpt-dir {CK}          # baseline (done 2026-10-12: 95.10%)
!python training/run_pruning.py --data-dir /content/data --ckpt-dir {CK} --methods local
!python training/run_pruning.py --data-dir /content/data --ckpt-dir {CK} --methods global
```

Measured on Colab T4: ~28 s/epoch (baseline 100 epochs ≈ 47 min). Scripts resume / skip finished work after a disconnect.

Pipeline test without GPU / dataset: `python training/train.py --smoke --ckpt-dir ./ck`.

## Experiments for 報告会2

| Script | Answers | Output |
|---|---|---|
| `flops_breakdown.py` | "Where do the FLOPs come from?" Per-layer FLOPs and a cross-check of the two counting methods (thop vs own hook) | `results/flops_breakdown.csv` |
| `finetune_control.py` | "Pruned models got 10 extra epochs. Is that fair?" Fine-tunes the unpruned baseline with the same recipe | `results/accuracy_control.csv` |
| `finetune_structured.py` | Q5: channel pruning (pruning/structured.py) + fine-tune with the Q3 recipe, 25/50/75% | `results/accuracy_structured[_seedN].csv`, `resnet18_structured_{r}_{raw\|finetuned}.pt` |
| `aggregate_seeds.py` | "Only 1 seed?" Mean ± std over seeds (`accuracy.csv` + `accuracy_seed*.csv`) | `results/accuracy_seeds_summary.csv`, `results/figures/q1_q3_seeds.png` |

Colab: section 5 of `colab_training.ipynb` (5A control, 5B/5C one new seed, 5D aggregate, 5E control per seed) and section 6 (Q5 structured fine-tune).
Each new seed trains its own baseline into `pruning-project/checkpoints_seed{N}/`. Pruned/fine-tuned
checkpoints of extra seeds stay in `/content` (only the CSV matters), saving ~1.5 GB of Drive per seed.

### FLOPs: the two methods

| | Method A: `thop.profile` | Method B: own forward hook (`benchmark/measure.py`) |
|---|---|---|
| Counts | every module (Conv, Linear, BN, ReLU, pooling, add) | Conv2d and Linear only |
| Looks at weight values? | no | yes: `sparse` counts only weights ≠ 0 |
| Baseline | 1115.78 MFLOPs (`flops_m`) | 1110.85 MFLOPs dense (`flops_sparse_m` of baseline) |
| Formula | thop's per-module MAC rules | Conv: `weight.numel() × H_out × W_out` MACs, Linear: `weight.numel()` MACs |

Both use FLOPs = 2 × MACs, input (1, 3, 32, 32). Example: `layer1.0.conv1` = 64×64×3×3 = 36,864 weights
× 32×32 outputs = 37.75 M MACs = 75.50 MFLOPs. Summing dense FLOPs × (1 − layer sparsity) over
`results/layer_sparsity.csv` reproduces the measured sparse FLOPs (Local 90% 111.08, Global 90% 281.76 vs 281.75).

## 実験結果の再現手順 (Reproducibility Guide)

### 環境

| 項目 | 値 |
|---|---|
| 実行環境 | Google Colab, GPU **T4**（`colab_training.ipynb` を上から実行） |
| PyTorch | 2.14.1+cu130（Colab 標準。`requirements.txt` はバージョン固定なし） |
| Seed | **42**（メイン）, 0, 1（3 seed で平均 ± 標準偏差） |
| データ | CIFAR-10。初回のみダウンロード、以降は Drive キャッシュ `pruning-project/data/cifar-10-python.tar.gz` |
| チェックポイント | seed 42: `pruning-project/checkpoints/`、seed N: `pruning-project/checkpoints_seed{N}/`（Git には含めない） |

### Smoke Test（GPU・データ不要、1〜2 分）

ランダムなダミーデータでパイプライン全体が動くかだけ確認する（精度に意味はない）。

```bash
python training/train.py            --smoke --ckpt-dir ./ck --results ./ck/acc.csv
python training/run_pruning.py      --smoke --ckpt-dir ./ck --results ./ck/acc.csv
python training/finetune_control.py --smoke --ckpt-dir ./ck --results ./ck/ctrl.csv
python training/finetune_structured.py --smoke --ckpt-dir ./ck --results ./ck/struct.csv
```

### 本実験の再現コマンド（Colab T4）

```python
CK  = "/content/drive/MyDrive/pruning-project/checkpoints"
D   = "--data-dir /content/data"
# 1) Baseline（100 epoch, 約 47 分）                         -> resnet18_baseline.pt
!python training/train.py {D} --ckpt-dir {CK}
# 2) Q1–Q3: Local / Global × 10–90% → 10 epoch 再学習（各 約 3.5 分 × 18）
!python training/run_pruning.py {D} --ckpt-dir {CK} --methods local,global   # -> results/accuracy.csv
# 3) 対照実験: 枝刈りなしで同じ 10 epoch 再学習（約 4 分）
!python training/finetune_control.py {D} --ckpt-dir {CK}                     # -> results/accuracy_control.csv
# 4) Q5: 構造化（チャネル）枝刈り 25/50/75% + 再学習
!python training/finetune_structured.py {D} --ckpt-dir {CK}                  # -> results/accuracy_structured.csv

# 5) 追加 seed（SEED = 0 と 1 で 2 回）
SEED = 0
CKS  = f"/content/drive/MyDrive/pruning-project/checkpoints_seed{SEED}"
!python training/train.py {D} --ckpt-dir {CKS} --seed {SEED} --results results/accuracy_seed{SEED}.csv
!mkdir -p /content/ckpt_seed{SEED} && cp {CKS}/resnet18_baseline.pt /content/ckpt_seed{SEED}/
!python training/run_pruning.py {D} --ckpt-dir /content/ckpt_seed{SEED} --seed {SEED} --results results/accuracy_seed{SEED}.csv
!python training/finetune_control.py {D} --ckpt-dir {CKS} --seed {SEED} --results results/accuracy_control_seed{SEED}.csv
!python training/finetune_structured.py {D} --ckpt-dir {CKS} --save-dir /content/struct_seed{SEED} --seed {SEED}
```

途中で切断されても、各スクリプトは完了済みの (method, sparsity) をスキップして再開する。

### 集計・グラフ再生成（CPU で数秒）

```bash
python training/aggregate_seeds.py    # -> results/accuracy_seeds_summary.csv, results/figures/q1_q3_seeds.png
python training/flops_breakdown.py    # -> results/flops_breakdown.csv（thop と自作 hook の比較）
python training/merge_results.py      # accuracy + efficiency を results/merged_results.csv に結合
python training/plot_results.py       # results/figures/ の Q1–Q3 グラフ
```

構造化の 3 seed 集計（`results/accuracy_structured_summary.csv`）:

```python
import pandas as pd, glob
df = pd.concat(pd.read_csv(f) for f in glob.glob("results/accuracy_structured*.csv") if "summary" not in f)
print(df.groupby("sparsity")[["acc_before_finetune","acc_after_finetune"]].agg(["mean","std"]).round(2))
```

### 主要結果サマリー（Top-1 精度 %, 3 seed 平均 ± 標準偏差）

| 条件 | 再学習前 | 再学習後 (10 epoch) |
|---|---|---|
| Baseline（枝刈りなし） | 94.90 ± 0.18 | — |
| 対照: Baseline + 10 epoch | — | 94.69 ± 0.09 |
| Local 50% | 94.47 ± 0.06 | 94.94 ± 0.13 |
| Global 50% | 94.78 ± 0.14 | 95.01 ± 0.16 |
| Local 70% | 91.15 ± 0.95 | 94.79 ± 0.07 |
| Global 70% | 94.06 ± 0.48 | 94.93 ± 0.16 |
| Local 90% | 18.31 ± 7.35 | 94.22 ± 0.14 |
| Global 90% | 54.42 ± 15.79 | **94.70 ± 0.01** |
| 構造化 25% | 92.53 ± 0.34 | 94.64 ± 0.11 |
| 構造化 50% | 69.21 ± 3.13 | 94.42 ± 0.04 |
| 構造化 75% | 12.91 ± 1.44 | 93.69 ± 0.07 |

- 再学習なしでは Global の方が高精度（Q2）。10 epoch 再学習で 90% まで baseline 付近に回復（Q3）。
- 対照実験（94.69）と比べると、Global 90% の回復は「追加学習の効果」ではなく枝刈り後も性能が保てていることを示す。
- 統計の元データ: `results/accuracy_seeds_summary.csv`, `results/accuracy_structured_summary.csv`。
