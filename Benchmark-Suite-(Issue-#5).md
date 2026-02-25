# Benchmark Suite & サンプルデータセット (Issue #5)

> **PR**: [#10](https://github.com/keisuke58/nishioka_cfrp_gnn/pull/10) — feat/benchmark-suite

## Overview

再現可能なベンチマークスイートを追加。固定シード・固定分割・標準化メトリクスにより、
モデル改良の効果を公正に比較評価できる。

### 主要コンポーネント

| コンポーネント | ファイル | 目的 |
|----------------|----------|------|
| Benchmark Runner | `tools/benchmark.py` | (split_type × seed) のマトリクス実行を `launch_run.py` 経由でオーケストレーション |
| Benchmark Config | `tools/benchmark_config.yaml` | デフォルト設定: 3 seeds × 3 splits × GAT base |
| Split Manifest | 訓練スクリプト `--split_manifest` | 外部から制御可能なデータ分割 |
| 標準メトリクス | `gnn_common/metrics.py` `compute_benchmark_metrics()` | macro_f1, top-k, distance error, AUPRC 等を一括計算 |
| サンプルデータセット | `tools/package_sample_dataset.py` | 層化抽出による共有可能な小規模データセット |
| スタンドアロンローダー | `tools/sample_data_loader.py` | プロジェクト依存なしの PyG Dataset クラス |

## Architecture

```
benchmark.py (CLI)
    │
    ├─ benchmark_config.yaml を読み込み
    │
    ├─ (split_type × seed × model) のマトリクスを生成
    │
    ├─ 各 run について:
    │   ├─ create_ood_split() で分割を計算
    │   ├─ split_manifest.json を書き出し
    │   └─ launch_run.py に --split_manifest を渡して実行
    │
    └─ 全 run のメトリクスを集約 → CSV / JSON / summary 出力
```

## CLI Usage

```bash
# ドライラン（コマンドを表示するのみ）
python tools/benchmark.py --config tools/benchmark_config.yaml --dry_run

# 単一分割 + カスタムシード
python tools/benchmark.py --split_types iid --seeds 42 84 126

# フルベンチマーク（3 seeds × 3 splits = 9 runs）
python tools/benchmark.py --config tools/benchmark_config.yaml

# 既存 run のメトリクス再集約（学習なし）
python tools/benchmark.py --collect_only --run_dirs runs/bench_*

# スモークテスト（5 epochs のみ）
python tools/benchmark.py --split_types iid --seeds 42 --epochs 5
```

## Split Manifest

ベンチマークランナーは `gnn_common.data_utils.create_ood_split()` で分割を事前計算し、
JSON マニフェストとして保存。訓練スクリプトは `--split_manifest` で受け取り、内部分割ロジックをスキップ。

```json
{
  "split_type": "iid",
  "seed": 42,
  "split_params": {},
  "train": [["Defect_L1_B1_el100_H4_W4.npy", "Defect_L1_B1_el100_H4_W4_19label.npy", "/path/to/dir"], ...],
  "val": [...],
  "test": [...]
}
```

### 対応分割タイプ

| type | 説明 |
|------|------|
| `iid` | ランダム分割 (70/15/15) |
| `defect_size` | 小欠陥 → train、大欠陥 → test |
| `defect_ratio` | 低欠陥比率 → train、高比率 → test |
| `layer` | 指定層 → train、残り → test |

## 標準メトリクス

`compute_benchmark_metrics()` は以下を一括計算:

| メトリクス | 説明 | 必要入力 |
|-----------|------|----------|
| `accuracy` | 全体正解率 | labels, preds |
| `macro_f1` | Macro F1 (sklearn-like) | labels, preds |
| `weighted_f1` | Weighted F1 | labels, preds |
| `balanced_accuracy` | Balanced Accuracy | labels, preds |
| `mcc` | Matthews Correlation Coefficient | labels, preds |
| `top_1/3/5_accuracy` | Top-k Accuracy | + probs |
| `auprc` | Area Under Precision-Recall Curve | + probs |
| `mean_distance_error` | 位置推定の平均距離誤差 | + probs, coords |
| `size_accuracy` | サイズ分類精度 (multi-task) | + size_labels/preds |

## Default Config

```yaml
seeds: [42, 84, 126]
split_types: [iid, defect_size, layer]
models:
  - name: GAT_base
    args:
      hidden_channels: 16
      learning_rate: 0.002
      epochs: 500
      patience: 100
      batch_size: 64
```

## Output

ベンチマーク結果は `runs/benchmark_<timestamp>/` に出力:

```
runs/benchmark_20260225_120000/
├── benchmark_config_used.json     # 使用した設定
├── benchmark_results.csv          # 比較テーブル
├── benchmark_results.json         # 全結果 (JSON)
├── benchmark_summary.txt          # 人間可読サマリ
├── manifests/                     # split manifest ファイル群
│   ├── split_manifest_iid_s42.json
│   ├── split_manifest_iid_s84.json
│   └── ...
├── bench_iid_s42_GAT_base/        # 各 run のディレクトリ
├── bench_iid_s84_GAT_base/
└── ...
```

## サンプルデータセット

```bash
# サンプルデータセット作成
python tools/package_sample_dataset.py --n_per_size 5 --n_per_layer 3

# ローダーの使用例
from tools.sample_data_loader import CFRPSampleDataset
dataset = CFRPSampleDataset("sample_dataset")
data = dataset[0]  # PyG Data object
```

## 変更されたファイル

| ファイル | 変更内容 |
|----------|----------|
| `gnn_common/metrics.py` | `compute_benchmark_metrics()` 追加 |
| `GNN_hole_2026/.../GNN_zscore_sub_noise_defect_free.py` | `--split_manifest` 引数追加 (~20行) |
| `tools/benchmark.py` | **新規**: ベンチマークランナー |
| `tools/benchmark_config.yaml` | **新規**: デフォルト設定 |
| `tools/package_sample_dataset.py` | **新規**: サンプルデータセットパッケージャー |
| `tools/sample_data_loader.py` | **新規**: スタンドアロン PyG ローダー |
| `tests/test_benchmark.py` | **新規**: 17 ユニットテスト |

## テスト

```bash
python -m unittest tests.test_benchmark -v   # 17 tests, all pass
```
