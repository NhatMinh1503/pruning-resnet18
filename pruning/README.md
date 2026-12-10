# pruning/

ResNet-18（CIFAR-10）に対する枝刈りアルゴリズムと、その挙動を調べる分析実験のモジュールです。担当は DO DUC HOA です。
Magnitude Pruning（L1、非構造化、Local / Global）、構造化（チャネル）枝刈り、および「なぜ Global が Local より強いのか」「再学習前の精度崩壊は何が原因か」を調べる実験を含みます。

枝刈りの対象は Conv2d と Linear の `weight` のみ（CIFAR ResNet-18 で 21 層）。bias と BatchNorm のパラメータは変更しません。

---

## 1. モジュール構成・役割

| ファイル | 役割 | 主な出力 |
| --- | --- | --- |
| `prune.py` | 枝刈り API（`local_prune` / `global_prune` / `make_permanent` など）。`training/run_pruning.py` から利用 | — |
| `structured.py` | 構造化枝刈り：各 BasicBlock 内部のチャネルを L1 ノルム順に**物理的に削除**（Q5） | — |
| `analyze_layers.py` | Local / Global の層ごとの疎率（Q2） | `results/layer_sparsity.csv`, `figures/layer_sparsity.png` |
| `ablate_layers.py` | 小さい層（fc / conv1 / downsample）を密に残すと Local 90% は救えるか（Q2） | `results/ablation_layers.csv` |
| `ablate_stages.py` | layer1〜4 のどれか 1 つだけを枝刈り、および総疎率をそろえた比較（Q2） | `results/ablation_stages.csv` |
| `run_structured.py` | 構造化枝刈りの精度（再学習前）・サイズ・FLOPs・CPU 速度（Q5） | `results/structured_raw.csv` |
| `bn_recalib.py` | 枝刈り後に BN 統計量だけを再推定（重み更新なし）すると精度はどこまで戻るか（Q3） | `results/bn_recalib.csv`, `bn_recalib_clean.csv`, `bn_recalib_clean_ncalib.csv` |
| `bn_aware.py` | 順位付けを \|w\| から BN 畳み込み後の実効重み \|w\|·\|γ\|/σ に変える／反復的に刈ると良くなるか（Q2） | `results/bn_aware.csv`, `bn_aware_stages.csv` |
| `plot_ablation.py` / `plot_bn_recalib.py` / `plot_bn_aware.py` / `plot_tradeoff.py` | 確定 CSV から図を生成 | `results/figures/q2_stage_ablation.png`, `q3_bn_recalib.png`, `q2_bn_aware.png`, `q2_q5_tradeoff.png` |
| `smoke_test.py` | 上記すべてをダミーモデル＋FakeData で一括実行し、出力形式と `results/` 非破壊を検証（P4） | 一時フォルダのみ |
| `colab_pruning.ipynb` | Colab（T4）で本モジュールの全 CSV・全図を再現するノートブック | `results/` の上記ファイル |

Q5 の構造化枝刈り＋再学習（3 seed）は `training/finetune_structured.py`（担当 Khang）が本モジュールの `channel_prune()` を使って実行しています。

---

## 2. 進捗状況

| 段階 | 期間 | 実施内容 | 状態 |
| --- | --- | --- | --- |
| P1: 基盤構築 | 10/08 – 10/18 | `prune.py`（Local / Global、マスク保持、`make_permanent`、`exclude`）と自己テスト、API 仕様の確定 | 完了 |
| P2: 分析実験 | 10/19 – 11/04 | 層ごとの疎率分析、小層・ステージ別アブレーション、構造化枝刈り（`structured.py`）の実装と再学習前評価 | 完了 |
| 報告会1 | 11/05・11/09 | Q1–Q4 の初期結果を発表 | 完了 |
| P3: 原因分析の深掘り | 11/12 – 12/02 | BN 再較正（`bn_recalib.py`）、BN 畳み込み重みによる順位付けと反復枝刈り（`bn_aware.py`）、構造化再学習結果の図への統合 | 完了 |
| 報告会2（LT） | 12/03 | 構造化枝刈り（Q5）と INT8 量子化の短縮版報告 | 完了 |
| P4: 再現手順整備 | 12/04 – 12/14 | 全スクリプトのダミー実行対応、`smoke_test.py`、公式値と同一の較正画像を再現する `--train-batches`、全実験を網羅した Colab ノートブック、トレードオフ図の確定データ化、本 README | 完了 |
| P5: 最終報告 | 2027/01 | ゼミ論文執筆およびゼミ内最終発表 | 予定 |

---

## 3. API（`prune.py` / `structured.py`）

| Function | Returns | Notes |
|---|---|---|
| `local_prune(model, sparsity, exclude=())` | pruned copy | every layer loses `sparsity` of its own weights |
| `global_prune(model, sparsity, exclude=())` | pruned copy | the smallest `sparsity` of all weights in the network are removed, so layers end up with different sparsity |
| `count_sparsity(model)` | float, 0.0 to 1.0 | fraction of zero weights over all prunable layers |
| `layer_sparsity(model)` | list of `(layer_name, sparsity)` | per-layer breakdown |
| `make_permanent(model)` | the same model | removes the masks and bakes the zeros into `weight` (in place) |
| `channel_prune(model, ratio)` | new, smaller model | removes `ratio` of the inner channels of every BasicBlock (L1 norm of the conv1 filter) |
| `save_structured(model, path)` / `load_structured(path)` | — / model | a structured model stores its widths; it cannot be loaded with `build_model()` |

`sparsity` / `ratio` must be in `[0, 1)`. The input model is never modified. `exclude` takes layer names such as `("fc", "conv1")` and leaves them dense.

```python
from training.common import build_model, load_weights
from pruning.prune import global_prune, count_sparsity, layer_sparsity, make_permanent

base = load_weights(build_model(), "resnet18_baseline.pt")
model = global_prune(base, 0.5)
print(count_sparsity(model))      # 0.5
print(layer_sparsity(model)[:3])  # [('conv1', ...), ('layer1.0.conv1', ...), ...]
```

**Masks and fine-tuning.** After pruning, each layer holds `weight_orig` and `weight_mask`, and the model uses
`weight = weight_orig * weight_mask`. Keep the mask on while fine-tuning so pruned weights stay at 0;
if it is removed too early, the optimizer regrows them.
Order: prune -> fine-tune (mask on) -> `make_permanent` -> save checkpoint.

---

## 4. 出力 CSV 仕様

いずれも `results/` に置かれ、seed は 42、精度は CIFAR-10 テスト 10,000 枚の Top-1（%）です。`acc_raw` は枝刈り直後（再学習なし）の精度です。

| ファイル | 列 | 内容 |
| --- | --- | --- |
| `layer_sparsity.csv` | `method, sparsity, layer, num_params, layer_sparsity` | Local / Global × 30/50/70/90% の層ごとの疎率（21 層） |
| `ablation_layers.csv` | `config, method, sparsity, excluded, real_sparsity, acc_raw` | 小層を密に残す／小層だけ刈る（80% / 90%） |
| `ablation_stages.csv` | `config, method, sparsity, layer_sparsity, real_sparsity, acc_raw` | 1 ステージのみ枝刈り、総疎率をそろえた matched 構成 |
| `structured_raw.csv` | `method, ratio, params_m, file_size_mb, flops_m, latency_cpu_ms, latency_gpu_ms, acc_before_finetune, acc_after_finetune, seed` | 構造化 25/50/75%（再学習前）。再学習後の列は空（→ `accuracy_structured*.csv`） |
| `bn_recalib.csv` | `method, sparsity, real_sparsity, acc_raw, acc_bn_recalib, n_calib, seed` | BN 再較正（拡張あり訓練画像 2000 枚） |
| `bn_recalib_clean.csv` | 同上 | 較正画像を拡張なしにした場合（アブレーション） |
| `bn_recalib_clean_ncalib.csv` | `method, sparsity, n_calib, acc_bn_recalib, seed` | 較正枚数 64〜16000 の掃引（拡張なし） |
| `bn_aware.csv` | `method, criterion, schedule, sparsity, real_sparsity, acc_raw, acc_bn_recalib, n_calib, seed` | `criterion` = `magnitude`（\|w\|）/ `bn_folded`（\|w\|·\|γ\|/σ）、`schedule` = `oneshot` / `iter5`。全行 BN 再較正後に評価 |
| `bn_aware_stages.csv` | `method, criterion, schedule, sparsity, stage, stage_sparsity` | 上記各行でステージ（conv1, layer1–4, fc）ごとに刈られた割合 |

`results/structured_speed_prelim.csv` は P2 時点のローカル CPU による暫定計測で、記録として残しています（図には使っていません）。

---

## 5. 実験結果の再現手順（Reproducibility Guide）

### 5.1 検証済み環境

| 項目 | 値 |
|---|---|
| 公式値の計算環境 | `analyze_layers` / `ablate_*` / `run_structured`: Colab またはローカル、`bn_recalib` / `bn_aware`: ローカル CPU（`bn_aware` は約 45 分）。CPU と GPU の精度差は 0.02 pt 以内（`bn_recalib.csv` の `acc_raw` と `accuracy.csv` を照合） |
| 再現の推奨環境 | Google Colab, GPU **T4**（`colab_pruning.ipynb` を上から実行） |
| PyTorch | 2.14.1+cu130（Colab 標準。`requirements.txt` はバージョン固定なし）。smoke test は 2.15.0（CPU, Python 3.13）でも確認済み |
| Seed | **42**（`training/common.py` の `SEED`） |
| 入力 | `pruning-project/checkpoints/resnet18_baseline.pt`（seed 42、テスト精度 95.10%）のみ。Git には含めない |
| データ | CIFAR-10（`--data-dir` に初回のみ自動ダウンロード） |

**BN 較正画像について（`bn_recalib` / `bn_aware`）。** 公式値は、手元のデータセットが不完全だったため `data_batch_2`〜`4`（30,000 枚）から seed 42 で固定抽出した 2000 枚で較正しています。完全な CIFAR-10 で同じ 2000 枚を使うには `--train-batches 2,3,4` を付けてください（抽出インデックスはプールの大きさと seed だけで決まり、拡張の乱数も seed 42 から同じ順で引かれます）。付けない場合は 50,000 枚から抽出するため較正画像が変わり、値が少しずれます。テスト集合はどちらも 10,000 枚全部です。

### 5.2 オフライン動作確認（Smoke Test）

GPU・データセット・チェックポイントのない環境でも、ダミーモデルと FakeData で本モジュールの全スクリプトを実行できます。出力はすべて一時フォルダに書かれ、`results/` は変更されません（実行前後のハッシュで検証）。

```bash
python pruning/smoke_test.py          # 12 スクリプト + 2 検証、ノート PC の CPU で 1〜3 分
python pruning/smoke_test.py --keep   # 一時フォルダを残して中身を確認する
```

検証内容：① 全スクリプトが終了コード 0、② 各 CSV が §4 のヘッダーと 1 行以上のデータを持つ、③ magnitude＋反復枝刈りのマスクが one-shot と完全一致（`bn_aware.py` の前提。重みの値によらず成り立つ）、④ 確定 CSV から 4 枚の図を再生成できる、⑤ `results/` が無変更。期待される最終行は `14/14 checks passed` です。

個別に試す場合（出力先は必ず一時パスにする）：

```bash
python pruning/prune.py && python pruning/structured.py                     # 自己テスト: "all checks passed"
python pruning/ablate_stages.py --random-init --smoke --csv /tmp/ablation_stages.csv
python pruning/bn_recalib.py   --random-init --smoke --csv /tmp/bn_recalib.csv --sweep
python pruning/bn_aware.py     --random-init --smoke --csv /tmp/bn_aware.csv --check-magnitude-iter
python pruning/plot_tradeoff.py --out-dir /tmp/figs
```

### 5.3 本実験の再現コマンド（Colab T4）

- **Google Colab ノートブック（推奨・全 CSV と全図を一括再現）:**
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NhatMinh1503/pruning-resnet18/blob/main/pruning/colab_pruning.ipynb)

- **CLI コマンドによる個別再現:**

```bash
BASE="/content/drive/MyDrive/pruning-project/checkpoints/resnet18_baseline.pt"
D="--data-dir /content/data"
TB="--train-batches 2,3,4"   # 公式値と同じ BN 較正画像（§5.1）

# Q2: 層ごとの疎率（データ不要, 数秒）                       -> layer_sparsity.csv + figures/layer_sparsity.png
python pruning/analyze_layers.py --checkpoint "$BASE"
# Q2: 小層アブレーション / ステージ別アブレーション（各 約 2 分） -> ablation_layers.csv, ablation_stages.csv
python pruning/ablate_layers.py  --checkpoint "$BASE" $D
python pruning/ablate_stages.py  --checkpoint "$BASE" $D
# Q5: 構造化枝刈り, 再学習前の精度・サイズ・FLOPs・CPU 速度     -> structured_raw.csv
#     (チェックポイントは /content に書き、Drive 上のチーム共有ファイルを上書きしない)
python pruning/run_structured.py --checkpoint "$BASE" $D --ckpt-dir /content/struct_raw \
    --ft-epochs 0 --csv results/structured_raw.csv
# Q3: BN 再較正（拡張あり, 既定）                              -> bn_recalib.csv
python pruning/bn_recalib.py --checkpoint "$BASE" $D $TB
# Q3: 拡張なし較正 + 較正枚数の掃引（アブレーション）           -> bn_recalib_clean.csv, bn_recalib_clean_ncalib.csv
python pruning/bn_recalib.py --checkpoint "$BASE" $D $TB --calib-clean --sweep --csv results/bn_recalib_clean.csv
# Q2: |w| vs |w|·|γ|/σ, one-shot vs 5 段階反復（全行 BN 再較正後） -> bn_aware.csv, bn_aware_stages.csv
python pruning/bn_aware.py --checkpoint "$BASE" $D $TB
#     任意: --check-magnitude-iter で「magnitude + 反復 = one-shot と同一マスク」を確認（CSV に行が追加される）
```

### 5.4 グラフの再生成

確定 CSV から、本モジュール担当の図をローカル CPU のみ・数秒で再生成できます（`--out-dir` で出力先を変更可）。

```bash
python pruning/plot_ablation.py     # q2_stage_ablation.png
python pruning/plot_bn_recalib.py   # q3_bn_recalib.png   （再学習の線は Khang の accuracy*.csv）
python pruning/plot_bn_aware.py     # q2_bn_aware.png
python pruning/plot_tradeoff.py     # q2_q5_tradeoff.png  （3 チームの確定 CSV を統合）
```

`q2_q5_tradeoff.png` は 12/10 に確定データへ更新しました：(A) 再学習後精度（3 seed 平均 ± 標準偏差）対 実効 FLOPs に構造化を追加、(B)(C) 実レイテンシは暫定 CPU 計測から Canh の最終計測（`structured_efficiency.csv`、同一セッションの Xeon 2 vCPU / T4、BS=64）に差し替え。

---

## 6. 主要結果サマリー

特記なき限り seed 42、テスト精度（%）、ベースライン 95.10%。

### 6.1 Q2: Global が Local より強い理由（再学習前）

| 観察 | 数値（出典） |
| --- | --- |
| 90% で 1 ステージだけ Local 枝刈り：layer3 / layer2 / layer4 / layer1 | **56.81** / **69.41** / 93.82 / 93.11（`ablation_stages.csv`） |
| 　その層が全重みに占める割合 | 18.5% / 4.6% / 74.0% / 1.3% |
| Global 90% がステージごとに刈る割合：conv1 / layer1 / layer2 / layer3 / layer4 / fc | 59 / 70 / **62** / **71** / **97** / 5%（`bn_aware_stages.csv`） |
| 小層（fc + conv1 + downsample）を密に残す、総疎率をそろえた場合 | 80%: 63.43 → 71.99、90%: 24.50 → 11.16（`ablation_stages.csv`） |
| 順位付けを BN 畳み込み重み \|w\|·\|γ\|/σ に変更（Global 90%、BN 再較正後） | \|w\| 92.07 → one-shot **45.77** / 5 段階反復 83.84（`bn_aware.csv`） |

- Local 90% の崩壊は、重みは少ないが感度の高い **layer2・layer3** を 90% 刈ることで起きる。Global は生の \|w\| が小さい layer4（平均約 0.0027、layer1–3 は約 0.01）に刈り込みを集中させ、layer2/3 を守るので生き残る。
- 小層を守っても 90% は救えない（総疎率をそろえると逆に悪化）。原因は「小さい層」ではなく「感度の高いステージ」。
- BN のスケール \|γ\|/σ は layer4 で約 3.9 倍、layer2 で約 1.8 倍。これで重みを補正すると layer4 が重要に見え、刈り込みが layer2/3 に移って精度が大きく落ちる（layer2: 62% → 80%）。**Global の優位は \|w\| が「正しい重要度」だからではなく、冗長な layer4 の生の重みが小さいことに由来する。**
- magnitude ＋ BN 再較正の反復枝刈りは one-shot とマスクが完全一致する（BN 再較正は重みを変えないため順位が不変）。反復が効くのは BN に依存する基準（bn_folded）のときだけで、それでも \|w\| one-shot に届かない。

### 6.2 Q3: 再学習前の精度崩壊の大部分は BN 統計量のずれ

| モデル | 枝刈り直後 | **+ BN 再較正**（重み更新なし） | + 10 epoch 再学習 | 回復分のうち BN で戻る割合 |
| --- | :---: | :---: | :---: | :---: |
| Local 80% | 63.43 | **92.63** | 94.77 | 93% |
| Local 90% | 24.50 | **79.59** | 94.10 | 79% |
| Global 80% | 88.57 | **94.53** | 94.89 | 94% |
| Global 90% | 57.15 | **92.12** | 94.69 | 93% |
| 構造化 50% | 67.18 | **89.83** | 94.38 | 83% |
| 構造化 75% | 14.22 | **73.89** | 93.77 | 75% |

- 訓練画像 2000 枚の順伝播だけ（ラベル・勾配なし、CPU で数秒）で、再学習による回復の 75〜94% が戻る。「再学習で +70 pt 回復」は再学習の寄与を過大に見せており、BN を合わせた出発点から見ると再学習の上積みは多くの場合 2.6 pt 以下。本当に再学習が必要なのは Local 90%（+14.5 pt）と構造化 50–75%（+4.6 / +19.9 pt）。
- 較正画像は学習時と同じ拡張（RandomCrop + Flip）が必要。拡張なしでは密なモデルでも 95.10 → 93.63% に下がる（`bn_recalib_clean.csv`）。較正枚数は約 1000 枚で飽和（`bn_recalib_clean_ncalib.csv`）。

### 6.3 Q4/Q5: 実効 FLOPs と実速度（`q2_q5_tradeoff.png`、再学習後モデル）

| モデル | 実効 FLOPs | 再学習後精度（3 seed） | CPU BS=64 | GPU T4 BS=64 |
| --- | :---: | :---: | :---: | :---: |
| Baseline | 100% | 94.90 ± 0.18 | 805.3 ms | 13.46 ms |
| Local 80% | 20.0% | 94.71 ± 0.06 | — | — |
| Local 90% | 10.0% | 94.22 ± 0.14 | 100.2% | 97.9% |
| Global 90% | 25.4% | 94.70 ± 0.01 | 100.0% | 97.9% |
| 構造化 50% | 50.7% | 94.42 ± 0.04 | 58.7%（1.70×） | 65.1%（1.54×） |
| 構造化 75% | 26.1% | 93.69 ± 0.07 | 37.4%（2.67×） | 49.8%（2.01×） |

- 非構造化はマスクを掛けるだけで密テンソルのままなので、FLOPs を 90% 減らしても CPU・GPU とも速度は変わらない（「疎行列の罠」）。速度に変わるのはチャネルを物理削除する構造化のみで、CPU では FLOPs 比に近く（やや上回る）、GPU では短縮幅が FLOPs 比より小さい。
- 同じ**疎率**では Global が強いが、同じ**実効 FLOPs**で比べると差は消える（Local 80%: FLOPs 20% で 94.71、Global 90%: 25% で 94.70）。Global は FLOPs の少ない layer4 を多く刈るため、同じ疎率でも計算量は Local ほど減らない。
- 精度・速度・容量の総合比較（INT8 量子化を含む）は `benchmark/README.md` §5 を参照。

### 6.4 限界

- `bn_recalib` / `bn_aware` / アブレーションは seed 42 の 1 本のみ。差が数十 pt の結論（Q2 の BN 畳み込み、Q3 の回復割合）は seed 間のばらつき（Global 90% 再学習前の標準偏差 15.8 pt）より大きいが、1 pt 未満の差（Local 80%・構造化 50% の bn_folded 比較など）からは結論を出していない。
- `bn_aware` の bn_folded マスクでは再学習していない（問いは「順位付け基準の質」なので再学習なしの比較としている）。
- レイテンシは Colab の 1 セッション（共有 VM）での計測値。絶対値は環境で変わるため、本文では baseline 比で議論する。
