# Breakthrough Wind Forecasting Experiments

Новая ветка реализована в:

```text
advanced_stacker_experiments/run_breakthrough_experiments.py
```

Baseline по умолчанию:

```text
WD54_blend_with_champion_a015
```

Данные baseline и pre-curve кандидатов берутся из:

```text
data/sister_stack/runs/wind_delta
```

## Полный запуск

```powershell
python .\advanced_stacker_experiments\run_breakthrough_experiments.py `
  --sister_stack_dir .\sister_stacking_best_7517_solution_20260516_02\data\sister_stack `
  --wind_delta_dir .\data\sister_stack\runs\wind_delta `
  --out_dir .\data\sister_stack\runs\breakthrough `
  --experiments BT10 BT11 BT12 BT20 BT21 BT22 BT30 BT31 BT32 BT40 BT41 BT42 BT50 BT51 BT52 BT60 BT61 BT62 BT70 BT71 BT90 BT91 `
  --baseline WD54_blend_with_champion_a015 `
  --ask_lb `
  --seed 42
```

## Быстрый P0 запуск

```powershell
python .\advanced_stacker_experiments\run_breakthrough_experiments.py `
  --sister_stack_dir .\sister_stacking_best_7517_solution_20260516_02\data\sister_stack `
  --wind_delta_dir .\data\sister_stack\runs\wind_delta `
  --out_dir .\data\sister_stack\runs\breakthrough_p0 `
  --experiments BT10 BT11 BT12 BT20 BT21 BT22 BT90 BT91 `
  --ask_lb `
  --seed 42
```

## Smoke

```powershell
python .\advanced_stacker_experiments\run_breakthrough_experiments.py `
  --sister_stack_dir .\sister_stacking_best_7517_solution_20260516_02\data\sister_stack `
  --wind_delta_dir .\data\sister_stack\runs\wind_delta `
  --out_dir .\data\sister_stack\runs\breakthrough_smoke `
  --experiments BT10 BT11 BT12 BT20 BT21 BT22 `
  --smoke `
  --seed 42
```

## Реализованные группы

```text
BT10 adaptive WD54 gates
BT11 trusted-source precurve blend
BT12 precurve-as-delta
BT20 constrained candidate MoE
BT21 convex regime stacking
BT22 pairwise source rescue
BT30 analog residual correction
BT31 analog candidate selector
BT32 analog peak/dip probability
BT40 quantile residual correction
BT41 conformal risk gate
BT42 probabilistic precurve quantiles
BT50 shutdown/dip detector
BT51 hidden peak rescue
BT52 peak/dip conflict manager
BT60 directional efficiency model
BT61 stability/shear correction
BT62 power-curve parameter optimization
BT70 local phase candidate gate
BT71 sequence surrogate candidate
BT90 public-style validation dashboard
BT91 submission pack
```

Каждый submission-кандидат сохраняет:

```text
submission.csv
train_predictions.csv
valid_predictions_full.csv
diagnostics.json
metrics_by_slice.csv
correction_by_slice.csv
experiment_spec.json
feature_columns.json
```

Общий файл:

```text
<out_dir>/summary.csv
```
