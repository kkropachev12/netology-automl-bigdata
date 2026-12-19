# AutoML и Big Data: WikiOmnia, PySpark и Qwen

Выпускной проект магистратуры Нетологии, курс **BHEMML-25-AMO-2**. Исследуем ответы на вопросы по русскоязычной WikiOmnia: от обработки 14,63 GB исходных данных до сравнения базовой модели, LoRA и поиска по корпусу статей.

**Команда и вклад:** Богдан Дробков ([@tolstomyshechka](https://github.com/tolstomyshechka)) — этап 1, PySpark ETL; Константин Кропачев ([@kkropachev12](https://github.com/kkropachev12)) — этап 2, обучение LoRA и FAISS RAG; интеграция репозитория и ноутбуков — совместная работа.

```mermaid
flowchart LR
    A["WikiOmnia: 18 исходных batch"] --> B["PySpark ETL: xxhash64"]
    A --> J["Построитель выборок LLM: MD5"]
    K["Контракт данных: contract.py"] --> B
    K --> J
    B --> C["Очищенный Parquet и выборки Spark"]
    J --> D["SFT: 25 000 пар"]
    J --> E["Eval: 500 вопросов"]
    J --> F["RAG: 100 000 статей"]
    D --> G["Qwen2.5-3B: BF16 LoRA"]
    F --> H["FAISS: поиск контекста"]
    G --> I["Оценка четырёх вариантов"]
    H --> I
    E --> I
```

## Этап 1 — PySpark 3.5 ETL: 14,63 GB WikiOmnia

[Манифест](artifacts/spark_etl/download_manifest.json) фиксирует 18 файлов `batch3`–`batch20`: **14 634 332 336 байт** (14,63 GB / 13,63 GiB). [Метрики Spark](artifacts/spark_etl/spark_benchmark_metrics.json) показывают последовательность обработки:

| Этап | Строки |
|---|---:|
| Исходные записи | 7 327 677 |
| После удаления null | 7 327 666 |
| После фильтрации | 7 173 256 |
| После дедупликации QA | 6 221 057 |

Получено 2 419 053 уникальных заголовка. Очищенный Parquet с `snappy` и партициями `batch_id` занимает **4 640 044 663 байта** (4,64 GB): отношение размеров 3,15×, снижение на 68,29%. Отдельные Parquet-файлы выборок занимают 84,56 MB (84 557 401 байт).

Полный запуск в Google Colab занял **3 066,12 с** (около 51,1 мин): один узел, Spark 3.5.10, `local[4]`, Java 17, 2 CPU, 13,61 GB RAM, драйвер 4g, 24 shuffle-партиции. Все шесть проверок в `transformations_verified` имеют значение `true`: `format_conversion`, `explicit_schema`, `compression`, `partitioning`, `caching`, `dag_explain`.

### Бенчмарки

Сжатие измерено на детерминированной выборке 15% (934 395 строк); уменьшение размера — относительно `none`:

| Кодек | Размер, байт | Снижение | Запись, с | Чтение, с |
|---|---:|---:|---:|---:|
| none | 1 898 933 162 | 0% | 46,56 | 7,42 |
| snappy | 739 467 851 | 61,06% | 44,58 | 9,13 |
| zstd | 404 428 928 | 78,70% | 46,26 | 5,17 |

Кеширование `MEMORY_AND_DISK` на той же доле: 18,44 с без кеша против 9,04 с с кешем, **2,04×**; заполнение кеша отдельно заняло 46,50 с. При фильтре `batch_id = 'batch10'` полное сканирование 6 221 057 строк заняло 29,74 с, чтение выбранной партиции 401 230 строк — 1,82 с, **16,33×**. `PartitionFilters` приведён в [плане Spark](artifacts/spark_etl/spark_dag_explain.txt). Ускорения относятся к измеренным операциям и не включают время материализации кеша.

![Распределения и очистка WikiOmnia](artifacts/spark_etl/eda_distributions.png)

![Сравнение сжатия Parquet](artifacts/spark_etl/compression_benchmark.png)

![Сравнение времени с кешем и без него](artifacts/spark_etl/cache_speedup.png)

### Контракт данных

По [контракту](src/automl_bigdata/contract.py) формируются SFT — 25 000 пар, Eval — 500 вопросов и RAG — 100 000 статей. При `seed = 42` пересечение нормализованных заголовков SFT и Eval равно `title_overlap = 0`, а `eval_title_coverage = 1.0`: все 500 из 500 заголовков Eval присутствуют в RAG. Наличие оценочных статей в поисковом корпусе предусмотрено постановкой; проверка отсутствия утечки относится к заголовкам между SFT и Eval.

## Этап 2 — Qwen2.5-3B-Instruct: LoRA и FAISS RAG

Использована модель `Qwen/Qwen2.5-3B-Instruct`, локальная NVIDIA RTX 3060 с 12 GB VRAM; пик при обучении — 9,04 GiB. BF16 LoRA обучалась на 15 000 парах одну эпоху: `r=16`, `alpha=32`, `dropout=0.05`, 29 933 568 обучаемых параметров (0,96%). Время обучения — 2 689,6 с (около 44,8 мин). Записанная loss: 3,249 на шаге 1 и 1,477 на шаге 450 (epoch 0,96). Подробности — в [журнале обучения](artifacts/qwen_experiment/training_log.json).

Индекс FAISS построен по 100 000 статьям за 873,2 с; задержка поиска p50 — 31,5 мс, p95 — 37,8 мс. Recall@1 = 79,8%, Recall@3 = 89,6%.

### Сравнение качества и задержки

Метрики качества EM, Token F1 и ROUGE-L рассчитаны на всех **500 вопросах** Eval; EM — точное совпадение, Token F1 и ROUGE-L измеряют текстовое сходство. Задержка поиска и задержки одиночного запроса (средняя, p50 и p95) измерены на подвыборке из **40 вопросов** согласно [metrics.json](artifacts/qwen_experiment/metrics.json); batched — среднее время на ответ при пакетной генерации. Время приведено в миллисекундах.

| Вариант | EM | Token F1 | ROUGE-L | Средняя, мс | p50, мс | p95, мс | Batched, мс/ответ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0,0% | 8,07% | 7,96% | 666,17 | 371,31 | 1 797,24 | 240,30 |
| BF16 LoRA | 3,2% | 21,97% | 21,91% | 1 077,06 | 1 091,33 | 1 924,14 | 261,75 |
| Base + RAG | 18,8% | 46,84% | 46,41% | 1 171,69 | 676,79 | 3 422,35 | 642,59 |
| LoRA + RAG | 48,6% | 68,78% | 68,53% | 1 424,70 | 1 166,13 | 2 831,46 | 671,24 |

По [metrics.json](artifacts/qwen_experiment/metrics.json), относительно Base у LoRA + RAG **0/500 регрессий EM** (`base_right_variant_wrong_em = 0`) и 243 новых точных совпадения (`base_wrong_variant_right_em = 243`). У Base нет точных совпадений, поэтому показатель регрессий EM в этом сравнении имеет ограниченную информативность. По Token F1: 403 улучшения, 84 без изменений, 13 снижений; отдельные снижения могут быть существенными для конкретного ответа.

![Качество четырёх вариантов](artifacts/qwen_experiment/charts/metrics_comparison.png)

![Loss обучения LoRA](artifacts/qwen_experiment/charts/lora_training_loss.png)

![Задержка и качество](artifacts/qwen_experiment/charts/latency_vs_quality.png)

![Улучшения и регрессии](artifacts/qwen_experiment/charts/error_regression_breakdown.png)

## Инженерные оговорки и методическая прозрачность

- Доступ к Yandex Cloud / DataSphere во время проекта не был выдан. Spark ETL выполнен в Google Colab на одном вычислительном узле (`local[4]`), LoRA и RAG — локально на NVIDIA RTX 3060 с 12 GB VRAM.
- Бенчмарки сжатия и кеширования выполнены на детерминированных 15% (934 395 строк). Очистка, дедупликация, партиционирование, проверка pruning, EDA и формирование SFT/Eval/RAG использовали полный объём 14,63 GB и 7 327 677 исходных строк.
- Spark выбирает строки с помощью `xxhash64(seed=42)`, отдельный построитель выборок LLM — с помощью MD5 с seed 42. Оба следуют контракту и используют те же 18 исходных файлов и разбиение заголовков без пересечений, но разные алгоритмы выборки не гарантируют совпадения конкретных записей. В LLM-метриках `clean_rows = 7 173 256` — строки после фильтрации; Spark `dedup_rows = 6 221 057` — после дедупликации по ключу вопроса и статьи.
- Исходная WikiOmnia ruT5 содержит редкие строки `GENERATION_ERROR`, которые проходят фильтрацию по длине. Они присутствуют среди примеров в сохранённых метриках и могут влиять на оценку.
- Результаты — сохранённые измерения конкретных запусков, не гарантия идентичных результатов при повторе. Текущие версии кода, зависимостей и параметры среды могут отличаться от использованных в эксперименте.

## Затраты и очистка Colab

| Вариант | Стоимость |
|---|---|
| Фактический запуск: Colab Free и локальная RTX 3060 | 0 ₽ прямых облачных платежей; покупка оборудования и электричество не включены |
| DataProc + DataSphere GPU + Object Storage | Грубый сценарный расчёт: около 800 ₽; не фактический счёт и не подтверждённый тариф |

Иллюстративная оценка 800 ₽ предполагает 10 ч DataProc по 50 ₽/ч, 1 ч GPU по 150 ₽/ч и 50 GB хранения за месяц по 3 ₽/GB. Это условные ставки для понимания порядка расходов; реальная цена зависит от конфигурации, региона, сроков и актуальных тарифов, которые здесь не проверялись. На [снимке](docs/screenshots/05_colab_cleanup_cell.jpg) показана ячейка очистки временных данных в Colab (по итогам запуска занятый объём на диске снижен с 19.3 до 1.3 GB).

## Воспроизведение

Установите Python 3.11+, Java 17 и зависимости из корня репозитория. Для обучения понадобится CUDA-совместимая GPU с поддержкой BF16. Выберите сборку PyTorch, соответствующую установленной CUDA; LLM-зависимости не входят в `pyproject.toml` и устанавливаются отдельно.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,spark]'
ruff check src tests
python -m pytest --tb=short -ra

python -m automl_bigdata.spark.download_wikiomnia --output-dir data/wikiomnia_raw --manifest-path artifacts/spark_etl_repro/download_manifest.json
python -m automl_bigdata.spark.etl_wikiomnia --input-dir data/wikiomnia_raw --output-dir data/wikiomnia_parquet --artifacts-dir artifacts/spark_etl_repro --master 'local[4]' --driver-memory 4g --shuffle-partitions 24 --spark-local-dir spark_tmp
```

Сохранённые результаты находятся в `artifacts/spark_etl/`.

Для LLM установите совместимый с CUDA PyTorch, затем остальные зависимости и запустите эксперимент в новой папке. Без `--splits-dir` построитель LLM загружает исходные batch и создаёт собственные детерминированные выборки. Указаны параметры batch из журнала обучения; выборки, версии пакетов и текущий код могут отличаться от исходного прогона.

```bash
python -m pip install torch transformers peft accelerate sentence-transformers faiss-cpu pandas pyarrow huggingface-hub
python -m automl_bigdata.llm.evaluate --output-dir artifacts/qwen_reproduction --train-batch-size 4 --grad-accum 8 --max-train-samples 15000
```

[Инструкция по локальному и Colab-запуску Spark](docs/spark_etl_local_colab_runbook.md) описывает короткую проверку и очистку. [Ноутбук Spark](notebooks/colab_spark_etl.ipynb) содержит ячейки проверки; его подготовка использует отдельный пакет и параметры, отличающиеся от указанного прогона. [Итоговый ноутбук отчёта](notebooks/final_pipeline_report.ipynb) объединяет результаты.

## Структура репозитория

```text
.
├── README.md
├── pyproject.toml
├── src/automl_bigdata/
│   ├── contract.py
│   ├── spark/                 # загрузка, ETL и графики
│   └── llm/                   # выборки, LoRA, RAG и оценка
├── tests/
├── notebooks/
│   ├── colab_spark_etl.ipynb
│   └── final_pipeline_report.ipynb
├── docs/
│   ├── spark_etl_local_colab_runbook.md
│   └── screenshots/
└── artifacts/
    ├── spark_etl/             # манифест, метрики, план и графики
    └── qwen_experiment/       # метрики, журнал обучения и графики
```

## Скриншоты и материалы

<details>
<summary>Показать шесть скриншотов запуска и результатов</summary>

Загрузка WikiOmnia:
![Загрузка WikiOmnia](docs/screenshots/01_wikiomnia_download.png)

Текстовый физический план Spark (`explain()`) с `PartitionFilters`:
![Текстовый физический план Spark с PartitionFilters](docs/screenshots/02_spark_etl_dag.png)

Партиции Parquet:
![Партиции Parquet](docs/screenshots/03_parquet_partitions.png)

JSON проверки размеров выборок и отсутствия утечки: `title_overlap = 0`, `eval_title_coverage = 1.0`:
![JSON проверки размеров выборок и отсутствия утечки](docs/screenshots/04_charts_and_leakage.png)

Ячейка очистки временных данных в Colab (по итогам запуска занятый объём на диске снижен с 19.3 до 1.3 GB):
![Очистка диска Colab](docs/screenshots/05_colab_cleanup_cell.jpg)

Pull request:
![Pull request](docs/screenshots/06_github_pr.png)

</details>
