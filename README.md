# Инструкция по запуску решения

Все команды выполняются из корня распакованного архива.

В репозитории намеренно не хранятся исходные датасеты, feature CSV и готовые
submission/prediction outputs. Кэш внешних погодных источников `nwp_cache/`
тоже не версионируется и будет создан заново при запуске, если нужен. Перед
запуском нужно положить локальные входные файлы в ожидаемые пути или передать
их через аргументы командной строки.

## 1. Что установить

Нужно установить Python-зависимости из файла `requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

Используемые зависимости указаны в `requirements.txt`:

```text
catboost
numpy
pandas
PyYAML
requests
scikit-learn
```

## 2. Как получить прогноз на первый квартал 2026 года

Нужен подготовленный feature-файл:

```text
data/valid_features.csv
```

Либо укажите его явно:

```bash
python predict.py --valid_csv path/to/valid_features.csv --skip_reference_check
```

Для получения прогноза на период с 01.01.2026 по 31.03.2026 нужно запустить:

```bash
python predict.py --skip_reference_check
```

Файл с ответом будет сохранён здесь:

```text
outputs/prediction/submission.csv
```

## 3. Как получить прогноз на 18.05.2026

Нужен исходный CSV с 18.05.2026 и пропущенным target:

```text
input/test_dataset_2026_05_18_raw.csv
```

Для получения прогноза на 18.05.2026 нужно запустить:

```bash
python predict_next_day_raw.py
```

По умолчанию скрипт использует входной файл:

```text
input/test_dataset_2026_05_18_raw.csv
```

Если нужно указать другой файл с данными за 18.05.2026, запуск выполняется так:

```bash
python predict_next_day_raw.py --test_csv path/to/test_dataset.csv
```

Файл с ответом будет сохранён здесь:

```text
outputs/may18_raw_prediction/submission.csv
```

## 4. Как запустить обучение

Для полного переобучения всех этапов решения нужно запустить:

```bash
python train_all.py
```
