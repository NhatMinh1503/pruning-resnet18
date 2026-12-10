# results/

Experiment outputs: small CSV files and the figures drawn from them. No checkpoints (those live on the shared Drive).
Unless noted, seed = 42 and accuracy = top-1 on the 10,000 CIFAR-10 test images (%).
Column-by-column specs are in each module README: [`training/`](../training/README.md), [`pruning/`](../pruning/README.md) §4, [`benchmark/`](../benchmark/README.md) §3.

Smoke tests never write here: use temporary paths (`results/_smoke*` is git-ignored as a safety net).

## CSV files

| File | Written by | Content |
|---|---|---|
| `accuracy.csv` | `training/run_pruning.py` (Khang) | Local / Global 10–90%: accuracy before / after 10-epoch fine-tune |
| `accuracy_seed0.csv`, `accuracy_seed1.csv` | same, `--seed 0/1` | extra seeds |
| `accuracy_seeds_summary.csv` | `training/aggregate_seeds.py` | mean ± std over seeds 0, 1, 42 |
| `accuracy_control*.csv` | `training/finetune_control.py` | control: unpruned baseline + the same 10-epoch fine-tune |
| `accuracy_lr0001.csv` | `training/run_pruning.py` | ablation: fine-tune lr 0.001 at 10–30% sparsity |
| `accuracy_structured*.csv` | `training/finetune_structured.py` | Q5 structured 25/50/75% + fine-tune, 3 seeds and summary |
| `efficiency.csv` | `benchmark/measure.py` (Canh) | size, zip size, dense / sparse FLOPs, CPU / GPU latency (batch 1), every unstructured checkpoint |
| `structured_efficiency.csv` | `benchmark/measure.py --batch-sizes 1 16 64` | Q5 representative models, latency at batch 1 / 16 / 64 (one Colab session) |
| `int8_efficiency.csv` | `benchmark/measure_int8.py` | FP32 vs INT8 (FX PTQ): size, CPU latency, accuracy |
| `flops_breakdown.csv` | `training/flops_breakdown.py` | per-layer FLOPs, thop vs own hook |
| `merged_results.csv` | `training/merge_results.py` | accuracy + efficiency joined per checkpoint |
| `layer_sparsity.csv` | `pruning/analyze_layers.py` (Hoa) | per-layer sparsity, Local vs Global |
| `ablation_layers.csv` | `pruning/ablate_layers.py` | keep small layers dense / prune only them (no fine-tune) |
| `ablation_stages.csv` | `pruning/ablate_stages.py` | prune only layer1..4, matched total sparsity (no fine-tune) |
| `structured_raw.csv` | `pruning/run_structured.py --ft-epochs 0` | Q5 structured, accuracy before fine-tune + size / FLOPs / CPU speed |
| `bn_recalib.csv` | `pruning/bn_recalib.py` | BN statistics re-estimated on 2000 augmented train images, no weight update |
| `bn_recalib_clean.csv`, `bn_recalib_clean_ncalib.csv` | `pruning/bn_recalib.py --calib-clean --sweep` | same with clean calibration images; accuracy vs number of calibration images |
| `bn_aware.csv`, `bn_aware_stages.csv` | `pruning/bn_aware.py` | ranking by \|w\| vs BN-folded \|w\|·\|γ\|/σ, one-shot vs 5-step iterative (BN re-calibrated, no fine-tune); share pruned per stage |
| `structured_speed_prelim.csv` | (P2 quick CPU measurement) | kept for the record; superseded by `structured_efficiency.csv` |

## Figures (`figures/`)

| Figure | Script | Question |
|---|---|---|
| `q1_q2_accuracy_before_finetune.png` | `training/plot_results.py` | Q1, Q2 |
| `q3_accuracy_after_finetune.png`, `q3_recovery.png` | `training/plot_results.py` | Q3 |
| `q1_q3_seeds.png` | `training/aggregate_seeds.py` | Q1, Q3 (3 seeds) |
| `q4_flops_vs_latency.png` | `training/plot_results.py` | Q4 |
| `storage_comparison.png` | `benchmark/plot_storage.py` | Q4 (.pt vs zip) |
| `q5_multibatch_latency.png`, `q5_int8_quantization.png`, `q5_int8_pareto_frontier.png` | `benchmark/plot_q5_int8.py` | Q5, INT8 |
| `layer_sparsity.png` | `pruning/analyze_layers.py` | Q2 |
| `q2_stage_ablation.png` | `pruning/plot_ablation.py` | Q2 |
| `q2_bn_aware.png` | `pruning/plot_bn_aware.py` | Q2 |
| `q3_bn_recalib.png` | `pruning/plot_bn_recalib.py` | Q3 |
| `q2_q5_tradeoff.png` | `pruning/plot_tradeoff.py` | Q2, Q4, Q5 (accuracy vs effective FLOPs vs real latency, final data) |
