# benchmark/

ResNet-18（CIFAR-10）に対するハードウェア効率評価モジュールです。担当は TRAN QUANG CANH です。  
Google Drive 上のチェックポイントを読み込み、モデルサイズ（`.pt` / `.zip`）、FLOPs（Dense / Sparse）、CPU・GPU 推論レイテンシ（マルチバッチ対応）、および INT8 量子化（PyTorch FX PTQ）の効果を測定して `results/` に記録します。

---

## 1. モジュール構成・役割

| ファイル | 役割 | 主な出力 |
| --- | --- | --- |
| `measure.py` | Unstructured / Structured の両チェックポイントを自動判別し、サイズ・FLOPs・CPU/GPU レイテンシ（単一 / マルチバッチ）を測定 | `results/efficiency.csv`、`results/structured_efficiency.csv` |
| `measure_int8.py` | PyTorch FX による静的 INT8 量子化（PTQ）を実行し、FP32 と INT8 のサイズ・CPU 速度・Top-1 精度を比較 | `results/int8_efficiency.csv` |
| `plot_storage.py` | `results/efficiency.csv` から非圧縮 `.pt` と ZIP 圧縮時の容量推移を描画 | `results/figures/storage_comparison.png` |
| `plot_q5_int8.py` | `structured_efficiency.csv` と `int8_efficiency.csv` から Q5 マルチバッチ速度・INT8 比較・パレート最適図を生成 | `results/figures/q5_*.png`（3枚） |
| `colab_benchmark.ipynb` | Google Colab（T4 GPU）上で Q5 代表 11 モデルのマルチバッチ計測を一括実行するノートブック | `results/structured_efficiency.csv`（Drive バックアップ対応） |

---

## 2. 進捗状況

| 段階 | 期間 | 実施内容 | 状態 |
| --- | --- | --- | --- |
| P1: 基盤構築 | 10/08 – 10/18 | `measure.py` の初期実装、ダミーモデルによる単体検証、`results/efficiency.csv` 形式の確定 | 完了 |
| P2: 初期計測 | 10/19 – 11/04 | Baseline および Local / Global（10%–90%）全チェックポイントの計測、`plot_storage.py` 作成 | 完了 |
| 報告会1 | 11/05・11/09 | Q1–Q4 の初期結果（疎行列のハードウェア的ボトルネック）を発表 | 完了 |
| P3: Q5・INT8 拡張 | 11/12 – 12/02 | `measure.py` の構造化枝刈り・マルチバッチ（BS=1/16/64）対応、`measure_int8.py` / `colab_benchmark.ipynb` / `plot_q5_int8.py` の実装と本測定 | 完了 |
| 報告会2（LT） | 12/03 | 構造化枝刈り（Q5）と INT8 量子化の短縮版報告を実施 | 完了 |
| P4: 再現手順整備 | 12/04 – 12/14 | 出力 CSV 仕様の確定、再現コマンド・検証済み環境の文書化（本 README） | 実施中 |
| P5: 最終報告 | 2027/01 | ゼミ論文執筆およびゼミ内最終発表（選抜発表含む） | 予定 |

---

## 3. 出力CSV仕様

### 3.1 `results/efficiency.csv`（11列・Q4 標準形式）

Unstructured（Local / Global 10%–90% の Raw / Finetuned）および Baseline の基本計測結果を格納します。

```csv
checkpoint_name,method,sparsity_target,actual_sparsity,status,file_size_mb,zip_size_mb,flops_m,flops_sparse_m,latency_cpu_ms,latency_gpu_ms
resnet18_baseline.pt,baseline,0.0,0.0000,baseline,42.70,39.68,1115.78,1110.85,20.460,3.208
```

- `file_size_mb` / `zip_size_mb`: ディスク上の `.pt` 実容量と ZIP 圧縮後の容量（MB）。
- `flops_m` / `flops_sparse_m`: `thop.profile` による Dense FLOPs と、ゼロ重みを除外した理論 Sparse FLOPs（MFLOPs、入力 `(1, 3, 32, 32)`、`FLOPs = 2 × MACs`）。

### 3.2 `results/structured_efficiency.csv`（19列・Q5 マルチバッチ形式）

`--batch-sizes 1 16 64` を指定した場合に動的拡張される 19 列形式です。基本 11 列に加え、パラメータ数（総数・非ゼロ数）およびバッチサイズ別 CPU / GPU レイテンシを記録します。

```csv
checkpoint_name,method,sparsity_target,actual_sparsity,status,file_size_mb,zip_size_mb,flops_m,flops_sparse_m,latency_cpu_ms,latency_gpu_ms,params_m,nonzero_params_m,latency_cpu_bs1_ms,latency_gpu_bs1_ms,latency_cpu_bs16_ms,latency_gpu_bs16_ms,latency_cpu_bs64_ms,latency_gpu_bs64_ms
resnet18_baseline.pt,baseline,0.0,0.0000,baseline,42.70,39.68,1115.78,1110.85,19.489,3.827,11.174,11.174,19.489,3.827,208.959,4.681,805.299,13.459
resnet18_structured_0.75_finetuned.pt,structured,0.75,0.7380,finetuned,11.25,10.43,293.27,289.81,8.165,2.730,2.932,2.932,8.165,2.730,80.469,2.409,301.328,6.709
```

### 3.3 `results/int8_efficiency.csv`（25列・INT8 量子化比較形式）

FP32 モデルと FX 静的量子化（INT8）モデルの容量・CPU 速度・Top-1 テスト精度を同一セッションで比較します。

```csv
checkpoint_name,method,sparsity_target,status,quant_engine,calib_batches,calib_mode,fp32_size_mb,int8_size_mb,size_reduction_pct,fp32_zip_mb,int8_zip_mb,zip_reduction_pct,fp32_lat_bs1_ms,int8_lat_bs1_ms,speedup_bs1,fp32_lat_bs16_ms,int8_lat_bs16_ms,speedup_bs16,fp32_lat_bs64_ms,int8_lat_bs64_ms,speedup_bs64,fp32_acc,int8_acc,acc_drop
resnet18_baseline.pt,baseline,0.0,baseline,onednn,10,real,42.70,10.78,74.75,39.68,9.03,77.24,18.557,7.758,2.39,201.449,105.156,1.92,774.782,382.376,2.03,95.10,94.12,0.98
resnet18_structured_0.75_finetuned.pt,structured,0.75,finetuned,onednn,10,real,11.25,2.90,74.26,10.43,2.48,76.24,8.054,3.566,2.26,71.691,30.940,2.32,254.229,118.898,2.14,93.77,92.77,1.00
```

---

## 4. 実験結果の再現手順（Reproducibility Guide）

### 4.1 検証済み環境・計測設定

本測定（`structured_efficiency.csv` および `int8_efficiency.csv`）は以下の環境・条件で実施しました。

- **実行環境:** Google Colab（NVIDIA Tesla T4 15 GB / Intel Xeon CPU @ 2.00 GHz 2 vCPU）
- **ソフトウェア:** PyTorch `2.14.1+cu130`、CUDA `13.0`、INT8 バックエンド `onednn`
- **依存パッケージ:** ルートの `pip install -r requirements.txt`（`torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`, `thop` など）
- **共通プロトコル:** `SEED = 42`、ウォームアップ `25` 回、本計測 `100` 回の平均値。GPU 計測では各バッチサイズ前に `torch.cuda.empty_cache()` を呼び出し、`torch.cuda.Event` と `torch.cuda.synchronize()` で厳密に計測しています。

### 4.2 オフライン動作確認（Smoke Test）

Google Drive や GPU、CIFAR-10 データセットがないローカル環境でも、ダミーモデルと FakeData を用いてパイプライン全体の動作を確認できます。公式 CSV を上書きしないよう、確認時は一時ファイルへ出力してください。

```bash
# 1. Unstructured モデルの標準計測テスト（11列）
python benchmark/measure.py --create-dummy --output-csv results/_smoke_eff.csv

# 2. Structured モデルのマルチバッチ計測テスト（19列）
python benchmark/measure.py --create-dummy-structured --batch-sizes 1 16 64 --output-csv results/_smoke_struct.csv

# 3. FX INT8 量子化＋精度評価パイプラインのテスト（25列・FakeData使用）
python benchmark/measure_int8.py --create-dummy-structured --dummy-calib --eval-acc --calib-batches 2 --output-csv results/_smoke_int8.csv
```

### 4.3 本測定の再現コマンド（Q4 / Q5 / INT8）

共有 Google Drive（`/content/drive/MyDrive/pruning-project/checkpoints`）上の学習済みチェックポイント（seed 42）を使用します。

- **Google Colab ノートブック（推奨・Q5 代表 11 モデルを一括計測）:**  
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NhatMinh1503/pruning-resnet18/blob/main/benchmark/colab_benchmark.ipynb)  
  `https://colab.research.google.com/github/NhatMinh1503/pruning-resnet18/blob/main/benchmark/colab_benchmark.ipynb`

- **CLI コマンドによる個別再現:**

```bash
CKPT="/content/drive/MyDrive/pruning-project/checkpoints"

# Q4: フォルダ内の全チェックポイントを一括計測 -> results/efficiency.csv
python benchmark/measure.py --checkpoint-dir "$CKPT" --output-csv results/efficiency.csv

# Q5: 単一チェックポイントのマルチバッチ計測 -> results/structured_efficiency.csv
python benchmark/measure.py \
  --checkpoint "$CKPT/resnet18_structured_0.75_finetuned.pt" \
  --batch-sizes 1 16 64 \
  --output-csv results/structured_efficiency.csv

# INT8: FX 静的量子化（実データ 10 batch で較正）＋精度・速度計測 -> results/int8_efficiency.csv
python benchmark/measure_int8.py \
  --checkpoint "$CKPT/resnet18_structured_0.75_finetuned.pt" \
  --batch-sizes 1 16 64 \
  --calib-batches 10 \
  --eval-acc \
  --data-dir /content/data \
  --output-csv results/int8_efficiency.csv
```

### 4.4 グラフの再生成

`results/` の確定 CSV から、本モジュール担当の 4 枚の図をローカル CPU のみで再生成できます。

```bash
python benchmark/plot_storage.py
python benchmark/plot_q5_int8.py
```

出力される図（`results/figures/`）：
1. `storage_comparison.png`（非圧縮 `.pt` と ZIP 圧縮時の容量比較）
2. `q5_multibatch_latency.png`（Q5 CPU / GPU マルチバッチ推論レイテンシ比較）
3. `q5_int8_quantization.png`（INT8 量子化による容量・CPU 速度・精度劣化の 3 軸比較）
4. `q5_int8_pareto_frontier.png`（全 16 構成の精度・容量・速度パレート最適図）

---

## 5. 主要結果サマリー（報告会2確定値）

seed 42 の同一計測セッションに基づく確定値です（`structured_efficiency.csv` と `int8_efficiency.csv` から抜粋）。

| モデル構成 | `.pt` 容量 (MB) | `.zip` 容量 (MB) | CPU BS=64 (ms) | GPU T4 BS=64 (ms) | Top-1 精度 (%) | 備考 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| Baseline（FP32） | 42.70 | 39.68 | 774.8 *(805.3)* | 13.46 | 95.10 | 基準モデル（3-seed 平均 94.90 ± 0.18%） |
| Global 90%（FP32） | 42.70 | 7.18 | 724.8 *(805.0)* | 13.18 | 94.69 | 疎行列のままでは実速度・`.pt` 容量ともほぼ不変 |
| Structured 50%（FP32） | 21.73 | 20.17 | 452.7 *(472.9)* | 8.77 (1.54×) | 94.38 | チャネル物理削減により CPU 1.70×・GPU 1.54× |
| Structured 75%（FP32） | 11.25 | 10.43 | 254.2 *(301.3)* | 6.71 (2.01×) | 93.77 | CPU 2.67×・GPU 2.01×、容量 -73.7% |
| Baseline + INT8 | 10.78 | 9.03 | 382.4 (2.03×) | — | 94.12 | 量子化のみで容量 -74.8%・CPU 2.03×（-0.98 pt） |
| **Structured 75% + INT8** | **2.90** | **2.48** | **118.9 (6.52×)** | — | **92.77** | **パレート最適：容量 -93.2%、CPU 6.52×（vs Base FP32）** |

- CPU BS=64 の括弧内は `structured_efficiency.csv`（GPU 計測と同セッション）での実測値、括弧外は `int8_efficiency.csv`（FP32 vs INT8 対照セッション）での実測値です。
- 最小の圧縮後容量（ZIP）は `Global 90% + INT8` の **1.77 MB**（精度 93.91%）でした。
