# Wind Delta Pre-Curve Experiments

Новая ветка проверяет гипотезу: часть ошибки в ramp-zone полезнее учить как поправку скорости ветра до power curve, а не как поправку мощности после power curve.

Минимальный запуск:

```powershell
python .\wind_delta_experiments\run_wind_delta_experiments.py --sister_stack_dir .\sister_stacking_best_7517_solution_20260516_02\data\sister_stack --out_dir .\data\sister_stack\runs\wind_delta --experiments WD00_fixed_best_reference WD10_inverse_label_diagnostics WD20_table_delta_per_source WD30_histgbm_delta_per_source WD40_four_precurve_predictions_e2ridge WD51a_add_pred_precurve_to_E2W_residual WD54_blend_with_champion --ask_lb --no_auto_iterations --seed 42
```

Smoke:

```powershell
python .\wind_delta_experiments\run_wind_delta_experiments.py --sister_stack_dir .\sister_stacking_best_7517_solution_20260516_02\data\sister_stack --out_dir .\data\sister_stack\runs\wind_delta_smoke --experiments WD30_histgbm_delta_per_source WD40_four_precurve_predictions_e2ridge --smoke --no_auto_iterations --seed 42
```

Файлы каждого эксперимента:

```text
experiment_spec.json
metrics.csv
slice_metrics.csv
train_predictions.csv
valid_predictions_full.csv
submission.csv
feature_columns.json
wind_delta_diagnostics.csv
README.md
```

Общий summary:

```text
data\sister_stack\runs\wind_delta\summary.csv
```

