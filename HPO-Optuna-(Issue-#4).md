# ハイパーパラメータ自動最適化 (Issue #4)

> **PR**: [#11](https://github.com/keisuke58/nishioka_cfrp_gnn/pull/11) — feat/hpo-optuna

## Overview

Optuna ベースのハイパーパラメータ最適化 (HPO) ランナーと、Fine-tuning 戦略の自動比較スクリプトを追加。
既存の `launch_run.py` をラップし、ベンチマーク基盤 (Issue #5) と統合。

## コンポーネント

| ファイル | 目的 |
|----------|------|
| `tools/optuna_hpo.py` | Optuna HPO ランナー (TPE sampler + MedianPruner) |
| `tools/hpo_config.yaml` | HPO 設定 (探索空間、pruner、固定パラメータ) |
| `tools/finetune_comparison.py` | 3 戦略 × N seeds の自動比較 |
| `tools/analyze_sweeps.py` | Optuna study DB 読み込み対応追加 |

## 探索空間

| パラメータ | 型 | 範囲 |
|-----------|:--:|------|
| `learning_rate` | log_float | [5e-4, 5e-3] |
| `batch_size` | categorical | [32, 64, 128] |
| `hidden_channels` | categorical | [16, 32, 64] |
| `dropout` | float | [0.05, 0.25] |
| `gamma` | float | [2.0, 5.0] |
| `weight_decay` | log_float | [1e-4, 1e-3] |
| `edge_drop_prob` | float | [0.0, 0.05] |
| `use_logit_adjust` | categorical | [true, false] |

## CLI Usage

### HPO 実行

```bash
# 基本 (20 trials)
python tools/optuna_hpo.py --n_trials 20 --study_name cfrp_hpo_v1

# クイック探索 (reduced epochs)
python tools/optuna_hpo.py --n_trials 50 --epochs 200 --patience 50

# Fine-tuning モード
python tools/optuna_hpo.py --mode finetune --pretrained_from runs/.../best.pth

# 既存 study の再開 (SQLite で自動復帰)
python tools/optuna_hpo.py --study_name cfrp_hpo_v1 --n_trials 10

# 結果のみエクスポート
python tools/optuna_hpo.py --export_only --study_name cfrp_hpo_v1

# Dry run
python tools/optuna_hpo.py --n_trials 3 --dry_run
```

### Fine-tuning 戦略比較

```bash
python tools/finetune_comparison.py \
    --pretrained_from runs/.../best_model.pth \
    --seeds 42 84 126
```

3 戦略を自動比較:
1. **freeze_backbone**: バックボーン凍結、ヘッド LR=0.001
2. **differential_lr**: バックボーン LR=0.0001、ヘッド LR=0.001
3. **higher_lr**: 全層 LR=0.0005

### Optuna study の分析

```bash
python tools/analyze_sweeps.py --optuna_db runs/hpo_studies/cfrp_hpo_v1.db
```

## Architecture

```
optuna_hpo.py
    │
    ├─ hpo_config.yaml 読み込み
    ├─ Optuna study 作成 (SQLite storage)
    │
    └─ study.optimize():
        ├─ trial.suggest_*() でパラメータサンプリング
        ├─ launch_run.py で訓練実行
        ├─ metrics.json から macro_f1 回収
        └─ trial 完了 → 次の trial へ
    │
    └─ export_results():
        ├─ hpo_trials.csv
        ├─ hpo_summary.json / .txt
        ├─ hpo_optimization_history.png
        └─ hpo_param_importance.png
```

## Optuna 機能

| 機能 | 説明 |
|------|------|
| TPE Sampler | Tree-structured Parzen Estimator で効率的探索 |
| MedianPruner | 中央値以下の trial を早期打ち切り |
| SQLite Storage | `runs/hpo_studies/*.db` — 中断・再開対応 |
| Visualization | 最適化履歴、パラメータ重要度プロット |

## Output

```
runs/hpo_cfrp_hpo_v1_20260226/
├── hpo_config_used.json
├── hpo_trials.csv              # 全 trial の結果
├── hpo_summary.json            # best trial + 統計
├── hpo_summary.txt             # 人間可読サマリ
├── hpo_optimization_history.png
├── hpo_param_importance.png
├── hpo_cfrp_hpo_v1_t000/      # 各 trial の run dir
├── hpo_cfrp_hpo_v1_t001/
└── ...
```

## テスト

```bash
python -m unittest tests.test_hpo -v   # 15 tests, all pass
```
