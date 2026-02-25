# Multi-Task Training Script — train_multitask.py (Issue #2)

> **PR**: [#13](https://github.com/keisuke58/nishioka_cfrp_gnn/pull/13) — merged 2026-02-26

## Overview

`GATMultiTaskModel` と `MultiTaskLoss`（[Multi-Task GNN wiki](Multi-Task-GNN-(Issue-#2).md) 参照）を使った
**専用トレーニング + 推論スクリプト**。既存の 4700 行スクリプトから独立した、約 530 行のクリーンな実装。

### 主な機能

- **Multi-task 学習**: 19 クラス位置分類（ノード単位）+ 3 クラス欠陥サイズ分類（グラフ単位）を同時学習
- **DDP 対応**: `torchrun` で複数 GPU 分散学習可能
- **Group-disjoint split**: `group_disjoint_split()` による leakage-free データ分割
- **LogitAdjust / Focal Loss**: クラス不均衡への対応（デフォルト: LogitAdjustLoss）
- **OneCycleLR**: 学習率スケジューリング
- **Early stopping**: location macro_f1 ベース（DDP 全ランク同期）

## Architecture

```
Input: 10,000 graphs (noise-free + defect)
       │
  group_disjoint_split (70/15/15, group_key=LBel)
       │
  ┌────┴────────────┐
  │ GATMultiTaskModel │  (shared 4-layer GAT backbone)
  └────┬────────────┘
       │
  ┌────┴──────────────────┐
  │                       │
  ▼                       ▼
head_location          head_size
LogitAdjustLoss        CrossEntropyLoss (mask -1)
[N, 19]                [G, 3]
       │                       │
       └───── MultiTaskLoss ───┘
              total = loc + size_weight * size
```

## Quick Start

```bash
# 基本実行（1 GPU）
torchrun --nproc_per_node=1 GNN_hole_2026/GNN_program/train_multitask.py \
    --hidden_channels 64 --epochs 500 --size_weight 0.5

# スモークテスト（10% データ、3 エポック）
torchrun --nproc_per_node=1 GNN_hole_2026/GNN_program/train_multitask.py \
    --epochs 3 --batch_size 4 --data_usage_ratio 0.1

# 複数 GPU
torchrun --nproc_per_node=4 GNN_hole_2026/GNN_program/train_multitask.py \
    --hidden_channels 64 --epochs 500
```

## Argparse Parameters

### Model

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--hidden_channels` | 64 | GAT hidden channels |
| `--dropout` | 0.2 | Dropout probability |
| `--num_heads` | 4 | GAT attention heads |

### Training

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--learning_rate` | 0.002 | 学習率 |
| `--batch_size` | 64 | バッチサイズ |
| `--epochs` | 500 | 最大エポック数 |
| `--patience` | 50 | Early stopping patience |
| `--size_weight` | 0.5 | Size loss の重み |

### Loss & Scheduler

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--use_logit_adjust` | True | LogitAdjustLoss を使用 |
| `--logit_adjust_tau` | 1.0 | LogitAdjust の tau パラメータ |
| `--use_onecycle` | True | OneCycleLR を使用 |
| `--use_amp` | False | Mixed precision training |

### Data & I/O

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--group_key` | LBel | Group-disjoint split のグループキー |
| `--data_usage_ratio` | 1.0 | データ使用割合（0.1 = 10%） |
| `--output_root` | `GNN_hole_2026/` | 出力ルートディレクトリ |
| `--run_id` | None | 実行識別子 |
| `--resume_from` | None | チェックポイントから再開 |
| `--split_manifest` | None | 外部 split manifest (JSON) |

## Output Files

`{output_root}/multitask_results/{timestamp}/` に以下が出力される:

| File | Description |
|------|-------------|
| `training_log.csv` | エポックごと: losses, macro_f1, size_accuracy, lr |
| `best_model.pth` | Best macro_f1 時のチェックポイント |
| `latest_model.pth` | 最終エポックのチェックポイント |
| `test_location_confusion_matrix.png` | 19×19 位置分類混同行列 |
| `test_size_confusion_matrix.png` | 3×3 サイズ分類混同行列 |
| `test_location_report.txt` | sklearn classification report |
| `test_predictions.csv` | グラフ単位予測結果 |
| `test_metrics.json` | 全ベンチマークメトリクス |

## training_log.csv Columns

```
epoch, train_loss, train_loc_loss, train_size_loss,
val_loss, macro_f1, macro_f1_support_only, size_accuracy, lr
```

## test_metrics.json Example

```json
{
  "accuracy": 0.9974,
  "macro_f1": 0.0603,
  "macro_f1_support_only": 0.0603,
  "weighted_f1": 0.9983,
  "balanced_accuracy": 0.0884,
  "mcc": 0.2784,
  "top_1_accuracy": 0.9974,
  "auprc": 0.6040,
  "size_accuracy": 0.8939,
  "best_epoch": 2,
  "best_val_macro_f1": 0.0609
}
```

## Changed / Created Files

| File | Change |
|------|--------|
| `gnn_common/data_utils.py` | `group_id_from_filename()`, `group_disjoint_split()` 追加（既存スクリプトから抽出） |
| `GNN_hole_2026/GNN_program/train_multitask.py` | **新規作成** — Multi-task training script |

## Reused Utilities

| Module | Functions |
|--------|-----------|
| `gnn_common/models.py` | `GATMultiTaskModel` |
| `gnn_common/losses.py` | `MultiTaskLoss`, `LogitAdjustLoss`, `FocalLossLogSoftmax` |
| `gnn_common/data_utils.py` | `prepare_data()`, `extract_size_class()`, `compute_class_weights()`, `group_disjoint_split()` |
| `gnn_common/metrics.py` | `metrics_from_confusion_matrix()`, `compute_benchmark_metrics()` |
| `gnn_common/training_utils.py` | `set_seed()`, `setup()`, `cleanup()` |

## Verification

スモークテスト（3 エポック、10% データ）で全出力ファイルが正常に生成されることを確認:

```
$ torchrun --nproc_per_node=1 train_multitask.py --epochs 3 --batch_size 4 --data_usage_ratio 0.1

Datasets loaded: train=700, val=150, test=150
GATMultiTaskModel: 338,198 parameters
Epoch 0/3 | loss=0.3610 | val macro_f1=0.0550 | size_acc=0.9589
Epoch 2/3 | loss=0.1230 | val macro_f1=0.0609 | size_acc=0.9452
Test: macro_f1=0.0603, size_accuracy=0.8939
All results saved to multitask_results/20260226_004036/
```

## Next Steps

- [ ] フル 500 エポック学習の実行と既存モデルとの精度比較
- [ ] `size_weight` のチューニング（Optuna HPO 連携）
- [ ] Issue #2 残タスク: severity / type classification head の追加検討
