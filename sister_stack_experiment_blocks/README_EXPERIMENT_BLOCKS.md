# Sister NWP stacker experiment blocks

Этот пакет расширяет `sister_stack_pipeline_v3` и добавляет `run_stacker_experiment_blocks.py` — раннер для быстрой проверки блоков улучшений **поверх уже рассчитанных base predictions**.

Базовая идея остаётся прежней:

```text
NWP source → exp25 base model → pred_source
несколько pred_source → stacker → submission.csv
```

Новый раннер не переобучает exp25 для каждого эксперимента, если уже есть:

```text
data/sister_stack/prepared_manifest.json
data/sister_stack/source_prediction_manifest.json
```

То есть сначала можно один раз запустить полный sister-stack pipeline, а затем очень быстро гонять stacker-эксперименты.

## Быстрый запуск всех блоков

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --yes \
  --ask-lb
```

Выходы будут в:

```text
data/sister_stack/stacker_experiments_v4/<experiment_name>/
```

В каждой папке:

```text
submission.csv
stacker_diagnostics.json
stacker_train_features.csv
stacker_valid_features.csv
stacker_train_predictions_in_sample.csv
stacker_valid_predictions_full.csv
experiment_spec.json
```

Общее сравнение:

```text
data/sister_stack/stacker_experiments_v4/stacker_experiment_summary.csv
```

## Если base predictions ещё не посчитаны

Команда сама построит inputs и обучит base source-модели, если не найдёт manifest-файлы:

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --yes
```

Принудительно пересчитать base-модели:

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --force-train-base \
  --yes
```

Если нужно только stacker-эксперименты и нельзя случайно запустить тяжёлое обучение base-моделей:

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --skip-base \
  --yes
```

## Запуск отдельных блоков

### A. Ablation source'ов

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --blocks A_source_ablation \
  --yes \
  --ask-lb
```

Проверяет:

```text
competition only
competition + gfs
competition + gem
competition + gfs + gem
all four sources
```

### B. Stacker features

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --blocks B_stacker_features \
  --yes \
  --ask-lb
```

Добавляет disagreement-признаки между NWP-прогнозами:

```text
pred_std
pred_range
pred_max
pred_min
pred_gfs - pred_competition
pred_gem - pred_competition
```

Проверяет Ridge, Huber и MAE-optimized nonnegative weights.

### C. Peak lambda grid

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --blocks C_peak_lambda_grid \
  --yes \
  --ask-lb
```

Проверяет:

```text
peak_lambda = 0.50, 0.75, 1.00, 1.25, 1.50
```

На схеме `competition + gfs + gem`, потому что у ICON в diagnostics почти нулевой вес.

### D. Regime-specific stacker

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --blocks D_regime_stacker \
  --yes \
  --ask-lb
```

Важно: это не тяжёлые regime-specific CatBoost base-модели. Это разные Ridge-веса source-прогнозов по режимам `pred_mean`:

```text
low:        pred_mean < 10 MW
ramp_low:   10..35 MW
ramp_high:  35..65 MW
rated:      >65 MW
```

Есть shrinkage к глобальному Ridge, чтобы не переобучаться.

### E. Source prediction phase features

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --blocks E_source_prediction_phase \
  --yes \
  --ask-lb
```

Добавляет lead/lag/rolling признаки не по raw weather, а по **source predictions**:

```text
pred_gfs_lead1h
pred_gfs_lag1h
pred_competition_centered_max_5h
pred_mean_ratio_to_centered_max_5h
...
```

Это дешёвая проверка идеи phase-features на уровне stacker.

## Запуск конкретных экспериментов

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --experiments A3_comp_gfs_gem,C_peak_lambda_125_noicon,E1_noicon_source_phase_ridge \
  --yes \
  --ask-lb
```

## Какой score выводится

Скрипт всегда печатает:

```text
Train stacker nMAE
prediction mean/min/max
submission path
```

`Train stacker nMAE` считается на OOF-прогнозах base-моделей, поэтому это полезная внутренняя диагностика, но не равна public leaderboard. Если указан `--ask-lb`, после каждого сабмита можно вручную ввести public score, и он сохранится в `stacker_experiment_summary.csv`.

## Самые важные эксперименты первыми

Я бы начал с:

```bash
python run_stacker_experiment_blocks.py \
  --config config_full.yaml \
  --experiments A3_comp_gfs_gem,B2_noicon_disagreement_ridge,C_peak_lambda_125_noicon,D_regime_noicon_shrink_075,E1_noicon_source_phase_ridge \
  --ask-lb
```

## Почему эти блоки

Текущий diagnostics показал, что веса positive Ridge примерно такие:

```text
competition_openmeteo ≈ 0.547
gfs_global            ≈ 0.331
gem_global            ≈ 0.128
icon_global           ≈ 0.008
```

Значит нужно проверить:

1. нужен ли ICON;
2. помогает ли disagreement между source'ами;
3. как подобрать peak_lambda;
4. лучше ли разные веса source'ов по режимам мощности;
5. можно ли использовать phase-структуру уже на уровне source predictions.
