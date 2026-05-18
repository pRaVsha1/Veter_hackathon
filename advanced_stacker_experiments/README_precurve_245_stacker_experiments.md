# Precurve 245 Stacker Experiments

Новая ветка проверяет pre-curve сигнал внутри настоящего legacy E2 feature frame, а не в упрощенном stacker из 4 source predictions.

Базовая проверка признаков:

```powershell
python .\advanced_stacker_experiments\run_precurve_245_stacker_experiments.py `
  --sister_stack_dir .\sister_stacking_best_7517_solution_20260516_02\data\sister_stack `
  --precurve_dir .\data\sister_stack\runs\wind_delta `
  --wind_delta_dir .\data\sister_stack\runs\wind_delta `
  --champion_dir .\data\sister_stack\runs\breakthrough_fixed\BT10_G0_a020 `
  --out_dir .\data\sister_stack\runs\precurve_245 `
  --experiments PC00_legacy_feature_audit `
  --dry_run_features `
  --strict_feature_count `
  --seed 42
```

Batch A из ТЗ:

```powershell
python .\advanced_stacker_experiments\run_precurve_245_stacker_experiments.py `
  --sister_stack_dir .\sister_stacking_best_7517_solution_20260516_02\data\sister_stack `
  --precurve_dir .\data\sister_stack\runs\wind_delta `
  --wind_delta_dir .\data\sister_stack\runs\wind_delta `
  --champion_dir .\data\sister_stack\runs\breakthrough_fixed\BT10_G0_a020 `
  --out_dir .\data\sister_stack\runs\precurve_245 `
  --experiments batch_a `
  --strict_feature_count `
  --seed 42
```

Доступные группы:

```text
batch_a: PC00, PC01, PC10a, PC10b, PC11, PC12 grid
batch_b: PC20, PC21, PC22, PC23 ablations
batch_c: PC30, PC31, PC50, PC51
batch_d: PC40, PC41, PC70, PC71
all: all implemented top-level experiments
```

Для ручного ввода public score после каждого submission:

```powershell
python .\advanced_stacker_experiments\run_precurve_245_stacker_experiments.py `
  --sister_stack_dir .\sister_stacking_best_7517_solution_20260516_02\data\sister_stack `
  --precurve_dir .\data\sister_stack\runs\wind_delta `
  --wind_delta_dir .\data\sister_stack\runs\wind_delta `
  --champion_dir .\data\sister_stack\runs\breakthrough_fixed\BT10_G0_a020 `
  --out_dir .\data\sister_stack\runs\precurve_245 `
  --experiments PC12_e2p_scalar_constrained_delta `
  --ask_lb `
  --max_public_submissions 5 `
  --strict_feature_count `
  --seed 42
```

Каждый эксперимент пишет:

```text
experiment_spec.json
feature_columns.json
feature_groups.json
diagnostics.json
slice_metrics.csv
feature_drift_pc_scalar.csv
train_predictions.csv
valid_predictions_full.csv
submission.csv
```

Общий файл:

```text
summary_precurve_245.csv
```
