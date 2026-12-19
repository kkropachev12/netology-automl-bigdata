# Запуск WikiOmnia ETL на PySpark 3.5

Пайплайн загружает 18 исходных файлов WikiOmnia (`batch3`–`batch20`), очищает записи, удаляет дубликаты и записывает Parquet с партиционированием по `batch_id`. Он также формирует выборки SFT, Eval и RAG, проверяет пересечение заголовков и сохраняет метрики, графики и планы Spark.

## Требования и подготовка

Нужны Python 3.11+, Java 17, доступ к интернету, достаточно оперативной памяти и около 30 ГБ свободного дискового пространства. Для Windows удобно использовать WSL2. В корне клона репозитория:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,spark]'
java -version
python --version
```

В PowerShell окружение активируется командой `.\.venv\Scripts\Activate.ps1`. При необходимости установите `JAVA_HOME` на каталог JDK 17.

## Загрузка и локальный запуск

```bash
python -m automl_bigdata.spark.download_wikiomnia --dry-run
python -m automl_bigdata.spark.download_wikiomnia --output-dir data/wikiomnia_raw --manifest-path artifacts/spark_etl_repro/download_manifest.json
python -m automl_bigdata.spark.download_wikiomnia --output-dir data/wikiomnia_raw --manifest-path artifacts/spark_etl_repro/download_manifest.json --verify-only
python -m automl_bigdata.spark.etl_wikiomnia --input-dir data/wikiomnia_raw --output-dir data/wikiomnia_parquet --artifacts-dir artifacts/spark_etl_repro --master 'local[4]' --driver-memory 4g --shuffle-partitions 24 --spark-local-dir spark_tmp
python -m pytest tests/test_spark_etl.py -rs
```

Полный манифест содержит 18 проверенных файлов общим объёмом 14 634 332 336 байт. Сохранённые результаты находятся в `artifacts/spark_etl/`. Загрузчик пропускает готовые файлы и продолжает незавершённые загрузки. Для короткой проверки добавьте загрузчику `--batches batch3`, а ETL — `--sample-limit 5000 --sft-train-size 500 --eval-test-size 50 --rag-corpus-max-size 2000`. Показатели такого запуска не сопоставимы с полным прогоном.

## Google Colab и зафиксированный прогон

В Colab можно клонировать репозиторий, установить Java 17 и зависимости и выполнить команды выше из корня репозитория. Ноутбук [colab_spark_etl.ipynb](../notebooks/colab_spark_etl.ipynb) содержит дополнительные ячейки проверки и очистки; его текущие ячейки подготовки рассчитаны на отдельный пакет, поэтому команды выше позволяют запустить код непосредственно из репозитория. Параметры в ноутбуке могут отличаться от зафиксированного прогона.

В сохранённом результате использованы Spark 3.5.10, `local[4]`, Java 17, 2 CPU, 13.61 GB RAM, 4g памяти драйвера и 24 shuffle-партиции. Полный ETL занял **3 066,12 с**; исходные 14,63 GB преобразованы в 4,64 GB Parquet с `snappy`. Метрики и графики находятся в [artifacts/spark_etl](../artifacts/spark_etl/); план и pruning — в [spark_dag_explain.txt](../artifacts/spark_etl/spark_dag_explain.txt).

Перед очисткой сохраните нужные артефакты вне временной среды. На [снимке](screenshots/05_colab_cleanup_cell.jpg) показана ячейка очистки временных данных в Colab (по итогам запуска занятый объём на диске снижен с 19.3 до 1.3 GB). В локальном окружении проверяйте пути перед удалением: исходные файлы и Parquet могут понадобиться для повторных запусков.

## Скриншоты

1. [Загрузка WikiOmnia](screenshots/01_wikiomnia_download.png).
2. [Текстовый физический план Spark (`explain()`) с `PartitionFilters`](screenshots/02_spark_etl_dag.png).
3. [Партиции Parquet](screenshots/03_parquet_partitions.png).
4. [JSON проверки размеров выборок и отсутствия утечки: `title_overlap = 0`, `eval_title_coverage = 1.0`](screenshots/04_charts_and_leakage.png).
5. [Ячейка очистки временных данных в Colab (по итогам запуска занятый объём на диске снижен с 19.3 до 1.3 GB)](screenshots/05_colab_cleanup_cell.jpg).
6. [Pull request](screenshots/06_github_pr.png).
