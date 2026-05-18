# Sister NWP stacking pipeline v3

Оптимизированный пайплайн для sister NWP stacking поверх решения `exp25_peak_correction_phase_v2`.

## Что исправлено в v3

1. Убран внешний OOF вокруг всего exp25.
   - Было: `source × (outer folds + full)` полных прогонов exp25.
   - Стало: один exp25-прогон на source, используя внутренний OOF из модели коллеги.

2. В `vendor/azov_big5_core.py` сохранён `train_predictions_oof.csv`.
   - Stacker train теперь использует честный internal OOF base prediction.

3. Добавлен per-source cache.
   - Результат каждого source сохраняется в:
     `data/sister_stack/base_predictions/_per_source_cache/*.npz`
   - Повторный запуск переиспользует уже обученные source.

4. Добавлены логи внутреннего OOF.
   - Теперь видно, на каком internal fold идёт обучение.

5. Исправлен порядок valid/submission.
   - `valid_features.csv` сохраняется в исходном row order.
   - Submission пишется в том же порядке, без сортировки по datetime.

6. Stacker по умолчанию Ridge, без PyTorch.
   - Это убирает конфликты Torch/NumPy и быстрее даёт baseline.
   - MLP можно вернуть позже, но для 1-4 base predictions Ridge стабильнее.

7. Два конфига:
   - `config_smoke.yaml` — быстрый тестовый прогон.
   - `config_full.yaml` — полный прогон для prediction.

## Установка

```bash
pip install -r requirements_sister_stack.txt
```

Если раньше был NumPy 2.x:

```bash
pip install --force-reinstall "numpy>=1.26,<2"
pip install -r requirements_sister_stack.txt
```

## Ожидаемая структура проекта

Если запускать из папки `sister_stack_pipeline`, то по умолчанию ожидается:

```text
vetryki/
  data/
    train_dataset.csv
    valid_features.csv
  sister_stack_pipeline/
    run_sister_stacking.py
    config_smoke.yaml
    config_full.yaml
```

Если данные лежат иначе — поправь блок `paths` в YAML-конфиге.

## 1. Быстрый smoke-test

```bash
python run_sister_stacking.py --config config_smoke.yaml
```

Особенности smoke-test:

- только `competition_openmeteo`;
- 3 internal folds;
- мало итераций;
- `max_train_rows=6000`, `max_test_rows=500`;
- нужен только чтобы проверить, что весь код проходит до submission.

Выход:

```text
data/sister_stack_smoke/submission.csv
```

Этот файл не является финальным submission, потому что valid ограничен 500 строками.

## 2. Только сборка входов

```bash
python run_sister_stacking.py --config config_full.yaml --only-build-inputs
```

Создаст:

```text
data/sister_stack/prepared/<source>/train.csv
ndata/sister_stack/prepared/<source>/valid.csv
```

## 3. Полный прогон

```bash
python run_sister_stacking.py --config config_full.yaml
```

Источники по умолчанию:

```text
competition_openmeteo
gfs_global
icon_global
gem_global
```

Финальный файл:

```text
data/sister_stack/submission.csv
```

## 4. Перезапуск с кешем

Если source уже был обучен, повторный запуск использует:

```text
data/sister_stack/base_predictions/_per_source_cache/*.npz
```

Чтобы пересчитать source заново, либо удали соответствующий `.npz`, либо поставь в конфиге:

```yaml
base_model:
  reuse_per_source_cache: false
```

## 5. Важные выходные файлы

```text
data/sister_stack/
  prepared/
  cache/raw_nwp/
  base_predictions/
    competition_openmeteo/
      oof.csv
      valid.csv
      exp25_once/
        train_predictions_oof.csv
        test_predictions_full.csv
    _per_source_cache/
  stacker/
    stacker_train.csv
    stacker_valid.csv
    stacker_diagnostics.json
    submission.csv
  submission.csv
```

`oof.csv` содержит internal OOF base prediction.
`valid.csv` содержит base prediction, peak add и final pred по source.
Stacker обучается на base predictions и затем добавляет `peak_add` от `competition_openmeteo`.
