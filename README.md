# Ранжирование объявлений в поиске Авито

Решение задачи ранжирования объявлений в поисковой выдаче (метрика NDCG@10): ансамбль из CatBoost, LightGBM, нейросетей и постобработки.

## Структура проекта

```text
.
├── TASK.md                  # постановка задачи
├── ml.sh                    # запуск Python с локальными путями и кэшами
├── requirements.txt         
├── pack_submission.py       # упаковка сабмита
├── sample_submission.csv    
├── dataset/                 # train.csv / test.csv
├── src/                     # код обучения, валидации, инференса и проверок
├── tests/                   # юнит-тесты
├── scripts/                 # скрипты запуска
├── weights/                 # веса, обученные в этом релизе
│   ├── title/               # коэффициенты ridge-регрессии по заголовкам
│   ├── catboost/            # 3 тега x 2 сида (42, 123)
│   ├── lightgbm/            # xendcg, xendcg2, list x 2 сида
│   ├── neural_pairnet/      # onehot, piecewise x 4 сида (42/123/731/2026) + transform
│   ├── sets/                # plain, residual, spline, curved x 4 сида + transform
│   ├── title_sets/          # plain, residual x 4 сида + transform
│   ├── tokens/              # weights_80.npz
│   ├── batch/               # list/binary/soft/cat x 3 сида (+ модели в validation/)
│   └── page/                # модели страничных термов (+ модели в validation/)
├── submission/
│   ├── offline/{submission.csv,submission-top10.txt}
│   └── query-time/{submission.csv,submission-top10.txt}
└── runtime/
    ├── models/{qwen,qwen8,bge}/  # предобученные энкодеры (без дообучения)
    ├── packages/             # установленные зависимости
    └── work/                 # детерминированные признаки и кэши OOF/валидации/теста
```

## Окружение

Установка зависимостей:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

(Опционально, для полного обучения: `python -m src.download qwen` / `qwen8`)

Все команды нужно запускать из корня проекта. Запуск через `python -m` позволяет импортировать `src` без настройки `PYTHONPATH`:

```bash
python -m src.dec_release evaluate
```

Предобученные модели читаются локально из `runtime/models` (`local_files_only=True`). Для обучения и прогона замороженных энкодеров понадобится GPU NVIDIA с CUDA; собрать сабмит из готовых кэшей можно на CPU.

## Порядок запуска

Есть три основных варианта запуска, от быстрого к полному:

1. `python -m src.predict` - сборка сабмита из готовых весов и кэшей (CPU).
2. `scripts/recalc_weights.sh` - переобучение весов на готовых кэшах признаков (GPU, без прогона энкодеров).
3. `scripts/train_from_scratch.sh` - полный цикл обучения с нуля из CSV, включая прогон замороженных энкодеров (GPU, занимает несколько часов).

## Схема ранжирования

Итоговые формулы реализованы в `src/dec_release.py`:

```text
query_score = 0.35 * CatBoost + 0.15 * LightGBM + 0.50 * mean(nets) + 0.25 * token_adjustment

offline_score = query_score + 1.15 * (0.5 * mean_repeat_delta + 0.5 * custom_repeat_delta) + 0.80 * page_terms
```

`mean(nets)` - среднее по трем семействам нейросетей: PairNet (`onehot`/`piecewise`), sets (`plain`/`residual`/`spline`/`curved`) и title_sets (`plain`/`residual`). Каждый скор стандартизован внутри выдачи.

Компоненты:

* **Title ridge**: 3 хронологических фолда, обучение на днях `< 2`; сохраняются `weights/title/coef_{0,1,2}.npy` и `center_{k}.parquet`.
* **CatBoost**: теги `lexical_market_qwen8_bge`, `..._band`, `..._title`; обучение на GPU, сиды 42 и 123.
* **LightGBM**: лоссы `xendcg`, `xendcg2`, `list`; сиды 42 и 123.
* **PairNet**: `onehot`/`piecewise`, 4 сида (42, 123, 731, 2026); признаки `lexical, market, qwen, bge`; 6 эпох, AdamW (lr с 0.002 до 0.0006 на 4-й эпохе), батч 128, softmax loss.
* **Sets / title_sets**: `plain, residual, spline, curved` и `plain, residual` + title; 4 сида; хронологическая OOF-коррекция.
* **Token adjustment** (поправка по токенам): хронологические OOF-базы за дни 1-4, `alpha=80`, `min_df=70`, L-BFGS-B (`maxiter=30`); веса в `weights/tokens/weights_80.npz`.
* **Batch-repeat correction** (поправка на повторы в батче): `list/binary/soft/cat`, 3 сида, `TEMP=0.60`; финальные модели в `weights/batch/`, валидационные в `weights/batch/validation/`.
* **Page terms** (страничные термы): модели из 1 и 3 частей, по 2 сида на каждую; лежат в `weights/page/` и `weights/page/validation/`.

## Воспроизведение из исходников

Входные данные:

* `dataset/train.csv`, `dataset/test.csv`;
* `sample_submission.csv`;
* базовые предобученные энкодеры в `runtime/models/{qwen,qwen8,bge}`:
  * `qwen`: `Qwen/Qwen3-Reranker-0.6B`
  * `qwen8`: `Qwen/Qwen3-Reranker-8B`
  * `bge`: `BAAI/bge-reranker-v2-m3`

Переобучение всех финальных весов:

```bash
python -m src.train_all
```

Запуск по отдельным этапам:

```bash
python -m src.train_all title oof catboost lightgbm pairnet sets title_sets tokens batch page
```

Сборка недостающих тестовых кэшей и экспорт сабмита с проверкой:

```bash
python -m src.predict --caches-only
python -m src.predict
```

## Валидация

Пересборка кэшей валидации (если нужно обновить их заново):

```bash
python -m src.set_rank 2 3 4
python -m src.set_rank 2 3 4 --modes plain residual --prefix title_ --extra title
python -m src.rank_objectives 2 3 4 --methods xendcg xendcg2 list
python -m src.token_adjust 2 3 4 --alpha 80
python -m src.batch_rank --methods list binary soft cat --seeds 0 123 731 2026
python -m src.page_rank
python - <<'PY'
from src.repeat_fit import run
run([4], "batch", parts=1, recent=True, valid_parts=3)
PY
```

Запуск локальной хронологической валидации (`docs/logs/evaluate.log`):

```bash
python -m src.dec_release evaluate
```

Метрики переобученных в релизе весов:

- query-time: **0.3163238**
- offline: **0.3480308**

(на степик была загружен "offline" сабмит)

## Верификация

```bash
# Проверка пересчета весов в предсказания
for step in trees light tokens networks context; do
    python -m src.dec_models "$step"
done

# Проверка структуры и инвариантов сабмита
python -m src.verify submission/offline
python -m src.verify submission/query-time

# Пересборка обеих версий во временной папке и сравнение по байтам
python -m src.dec_release replay

# Юнит-тесты
python -m unittest discover -s tests -v
```

## Эксперименты

Основные этапы, которые дали прирост по локальному NDCG@10 (дни 2-4, кроме офлайн-поправки):

| Шаг | Версия | NDCG@10 | Прирост |
| --- | --- | ---: | ---: |
| CatBoost QuerySoftMax + Qwen 0.6B | `qwen_final` | 0.3072586 | - |
| + признаки BGE (4 CatBoost) | `qwen_bge_blend` | 0.3081439 | +0.0008853 |
| + нейросеть ListNet, вес 25% | `listnet_blend` | 0.3102174 | +0.0020735 |
| + PairNet (`onehot`+`piecewise`) и согласованность топ-20 | `pairnet_agreement` | 0.3111014 | +0.0008840 |
| + Qwen 8B вместо 0.6B в деревьях | `qwen8_pairnet` (query-time) | 0.3137040 | +0.002603 |
| + офлайн-поправка по последующим показам | `batch_1_3_qwen8_pairnet` (offline, день 4) | 0.3483212 | +0.0089921 |

Офлайн-вариант использует более поздние показы того же дня, поэтому возможна утечка по времени; для ранжирования в момент показа подходит версия query-time.

Помимо этого, в ансамбль вошли ridge-регрессия по заголовкам, семейства нейросетей sets и title_sets, поправка по словам (вес 0.25) и страничные термы (вес 0.8, только в offline).

Идеи, которые проверялись, но не вошли в финал (локальный прирост за дни 2-3, если не указано другое):

| Эксперимент | Результат | Итог |
| --- | --- | --- |
| История: item_id / пара запрос-объявление / заголовок | +0.000047 | ниже порога +0.001 |
| Нормализация target/IDCG в QuerySoftMax | -0.000452 | хуже |
| LoRA BGE (r=8, 262 тыс. параметров) | +0.000330 | не вошла |
| Qwen 4B NF4 (прямая добавка / разность) | +0.000314 / +0.000879 | ниже порога +0.002 |
| Qwen 8B NF4 (пересортировка топ-20) | +0.000758 | ниже порога; вошел как признак деревьев |
| QLoRA 4B | -0.001083 | хуже |
| Локальный BM25 | -0.000587 | хуже |
| Piecewise-кодирование сети | +0.000622 | ниже порога |
| Калибровка скора | -0.000611 | хуже |
| YetiRank / PairLogit (GPU CatBoost) | 0.3034933 / 0.3082916 | ниже QuerySoftMax 0.3092361 |
| Индикаторы категорий + согласованность | +0.001029 (2-3), -0.000325 (день 4) | не подтвердилось |
| Согласованность confident/signed | +0.000854 | ниже порога |

Критерии отбора: не меньше +0.001 для легкой фичи или модели и +0.002 для тяжелой (например, крупного энкодера), при условии роста на каждом дне. Полный лог экспериментов есть в `JOURNAL.md`.

## Вспомогательные скрипты

В папке `scripts/` лежат три основных скрипта (внутри каждого уже прописан переход в корень проекта).

### 1. Полное обучение с нуля

Заново считает кэши признаков и скоров из исходных CSV, переобучает все веса, пересобирает кэши валидации, прогоняет оценку и выгружает сабмит:

```bash
scripts/train_from_scratch.sh
```

В начале скрипт очищает `weights/`, `runtime/work/` и `submission/`. Нужна GPU; работает долго - один только прогон замороженной Qwen-8B NF4 занимает несколько часов.

### 2. Пересчет весов на готовых кэшах

Оставляет детерминированные кэши признаков и скоров в `runtime/work/`, чистит только обученные веса и зависимые от них кэши, после чего заново обучает модели, прогоняет валидацию и собирает сабмит:

```bash
scripts/recalc_weights.sh
```

Быстрый способ переобучить все модели на уже собранных кэшах. Для обучения по-прежнему нужна GPU, но тяжелый прогон замороженных энкодеров пропускается.

### 3. Генерация сабмита

Досчитывает недостающие тестовые кэши по готовым весам, после чего собирает и проверяет обе версии сабмита:

```bash
scripts/make_submission.sh
```

То же самое одной командой:

```bash
python -m src.predict
```

Сборка только тестовых кэшей без экспорта сабмита:

```bash
python -m src.predict --caches-only
```
