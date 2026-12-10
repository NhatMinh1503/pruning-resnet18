# pruning-resnet18

AI Zemi 2026 H2 research: Magnitude Pruning on ResNet-18 with CIFAR-10 for model compression (AI Efficiency).

Team: Hoa (`pruning/`), Khang (`training/`), Canh (`benchmark/`).

## Research questions and answers

Baseline: CIFAR ResNet-18, 95.10% (seed 42), 94.90 ± 0.18% over 3 seeds. All fine-tunes: 10 epochs, lr 0.01, cosine.

| | Question | Answer (details and numbers in the module READMEs) |
|---|---|---|
| Q1 | How does accuracy change from 10% to 90% sparsity? | Without fine-tune accuracy drops slowly up to 60% (Local) / 70% (Global) sparsity, then collapses (90%: Local 18.3 ± 7.4%, Global 54.4 ± 15.8%, 3 seeds). |
| Q2 | Local vs Global? | At the same **sparsity** Global is far better before fine-tune: it puts the zeros into layer4, whose raw weights are small and redundant, while Local cuts the sensitive layer2/layer3. At the same **effective FLOPs** the gap disappears (Local 80%: 94.71% at 20% FLOPs, Global 90%: 94.70% at 25%). |
| Q3 | How much does Train → Prune → Fine-tune recover? | Back to baseline level up to 90% (Global 90%: 94.70 ± 0.01%, control without pruning 94.69%). Most of the pre-fine-tune collapse is BatchNorm statistics: re-estimating them on 2000 images (no training) recovers 75–94% of it. |
| Q4 | Do fewer FLOPs mean real speed? | Not for unstructured pruning: masks keep tensors dense, so 90% fewer FLOPs gives the same latency and the same `.pt` size on CPU and GPU (only the zip shrinks). |
| Q5 | Structured (channel) pruning? | Removing channels makes the model really smaller and faster (75%: CPU 2.67×, T4 GPU 2.01×, 11.25 MB) at 93.69 ± 0.07%. With INT8 on top: 2.90 MB, CPU 6.52× vs FP32 baseline, 92.77%. |

Summary figure: [`results/figures/q2_q5_tradeoff.png`](results/figures/q2_q5_tradeoff.png) (accuracy vs effective FLOPs vs real latency).

## Repository layout

| Folder | Owner | What it holds | Docs |
|---|---|---|---|
| `pruning/` | Hoa | pruning algorithms (Local / Global / structured) and the analysis experiments (layer and stage ablation, BN re-calibration, BN-aware ranking) | [`pruning/README.md`](pruning/README.md) |
| `training/` | Khang | baseline training, prune + fine-tune, multi-seed runs, control run | [`training/README.md`](training/README.md) |
| `benchmark/` | Canh | size, FLOPs, CPU / GPU latency (multi-batch), INT8 quantization | [`benchmark/README.md`](benchmark/README.md) |
| `results/` | everyone | small CSV outputs and figures only | [`results/README.md`](results/README.md) |

## Reproducing the results

Every module README has a reproducibility guide (environment, smoke test, exact commands, figure regeneration) and a Colab notebook that reproduces its CSVs.

```bash
pip install -r requirements.txt

# smoke tests: no GPU, no dataset, no checkpoint; nothing is written to results/
python pruning/smoke_test.py
python training/train.py --smoke --ckpt-dir ./ck --results ./ck/acc.csv     # + the other commands in training/README.md
python benchmark/measure.py --create-dummy --output-csv /tmp/_smoke_eff.csv  # + the other commands in benchmark/README.md
```

Order of the real runs (Colab T4): `training/` (baseline → prune + fine-tune → extra seeds) → `benchmark/` (every checkpoint) → `pruning/` analyses (baseline checkpoint only).

## Team workflow

Code is written in VS Code as .py files, pushed to GitHub, then pulled and run on Google Colab. Heavy files (checkpoints, datasets) live on the shared Google Drive and are never committed to Git. Colab is only a place to run code, not to store it.

1. Always `git pull` before starting work.
2. Work on your own branch, open a Pull Request, and have a teammate review it before merging to `main`.
3. Only edit your own folder to avoid conflicts.
4. After finishing a step, post one line in the team chat saying what is done and where the files are.

## Checkpoint naming

`resnet18_METHOD_SPARSITY_STAGE.pt` where METHOD is `local`, `global` or `structured`, SPARSITY is like `0.5`, and STAGE is `raw` or `finetuned`. Example: `resnet18_global_0.5_finetuned.pt`. Structured checkpoints store their channel widths and are loaded with `pruning.structured.load_structured`.
