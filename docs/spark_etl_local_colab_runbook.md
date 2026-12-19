# WikiOmnia ETL в Google Colab и на ПК

По критериям проекта допустим один вычислительный узел. Полный набор [RussianNLP/wikiomnia](https://huggingface.co/datasets/RussianNLP/wikiomnia) (Apache-2.0) содержит 18 JSONL-файлов общим размером 14 634 332 336 байт, или 14,63 ГБ. Это превышает порог в 10 ГБ.

В отчёте фиксируются шесть трансформаций Spark 3.5: преобразование JSONL в Parquet, явная схема, сжатие, партиционирование, кэширование и планы выполнения. Для сдачи нужны графики, доказательство очистки диска и PR с коммитами от `@tolstomyshechka`. Ссылки на исходное облачное хранилище и управляемую среду пропущены из-за отсутствия доступа к облачной платформе.

## Вариант A. Google Colab (рекомендуемый)

Локальная установка Java и Spark не нужна. Откройте `notebooks/colab_spark_etl.ipynb` в Colab и выберите среду с CPU. Выполните восемь ячеек по порядку.

1. Проверьте CPU, память и диск. Ячейка установит OpenJDK 17 и PySpark 3.5 и выведет версии.
2. Загрузите `bogdan_spark_etl.zip` в панель «Файлы» или воспользуйтесь диалогом ячейки. Архив распакуется в `/content/bogdan_spark_etl`.
3. При необходимости включите `USE_GOOGLE_DRIVE`. Копия архива отчёта сохранится в `MyDrive/AutoMLproject_Spark_Artifacts`.
4. Скачайте WikiOmnia в `/content/data/wikiomnia_raw`. Для сдачи оставьте `SMOKE_MODE = False` и проверьте итог в манифесте: 18 файлов, 14,63 ГБ. Для короткой проверки используйте `True`, чтобы скачать только `batch3`.
5. Запустите ETL. Используются `local[*]`, 6 ГБ памяти JVM, 64 партиции перемешивания и диск для временных файлов. В коротком режиме читаются до 5000 строк и сокращаются выборки.
6. Проверьте шесть трансформаций, 0% утечки заголовков, 100% покрытия оценки, три графика, партиции и размеры. План Spark сохранён в `spark_dag_explain.txt`.
7. Скачайте `bogdan_spark_results.zip`. В нём шесть файлов отчёта из `/content/artifacts/spark_etl`.
8. Запустите очистку, сделайте скриншот вывода `df` до и после и выберите «Среда выполнения → Отключиться и удалить среду выполнения».

## Вариант B. Локально на Mac, Linux или Windows

Нужны OpenJDK 17, Python 3.11 или новее, около 30 ГБ свободного места и 8–16 ГБ ОЗУ. Укажите установленный JDK в `JAVA_HOME` и добавьте его `bin` в `PATH`. Проверьте `java -version` и `python --version`. Откройте терминал в распакованной папке `bogdan_spark_etl`.

На Windows рекомендуется WSL2 (Ubuntu). Выполняйте команды для Linux в терминале Ubuntu, чтобы избежать проблем с нативными компонентами Hadoop.

~~~sh
python -m venv .venv
~~~

Активируйте окружение на Mac или Linux.

~~~sh
source .venv/bin/activate
~~~

В Windows PowerShell выполните следующую команду.

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Установите зависимости и проверьте план загрузки. Затем скачайте файлы и проверьте их размеры. При повторном запуске загрузчик пропускает готовые файлы и докачивает незавершённые.

~~~sh
python -m pip install "pyspark==3.5.*" matplotlib requests pytest
python spark/download_wikiomnia.py --dry-run
python spark/download_wikiomnia.py --output-dir data/wikiomnia_raw --manifest-path artifacts/spark_etl/download_manifest.json
python spark/download_wikiomnia.py --output-dir data/wikiomnia_raw --manifest-path artifacts/spark_etl/download_manifest.json --verify-only
~~~

Для 8 ГБ ОЗУ используйте следующую команду. Для 16 ГБ задайте `--driver-memory 6g`. Два потока ограничивают число одновременно работающих задач. Во время прогона адрес Spark UI появится в терминале. В разделе Jobs можно открыть DAG нужного задания.

~~~sh
python spark/etl_wikiomnia.py --input-dir data/wikiomnia_raw --output-dir data/wikiomnia_parquet --artifacts-dir artifacts/spark_etl --master "local[2]" --driver-memory 4g --shuffle-partitions 64 --spark-local-dir spark_tmp
python -m pytest tests/test_spark_etl.py -rs
~~~

Для короткой проверки добавьте загрузчику `--batches batch3`, а ETL — `--sample-limit 5000 --sft-train-size 500 --eval-test-size 50 --rag-corpus-max-size 2000`. Полный отчёт используйте для сдачи. При короткой проверке показатель сжатия сравнивает размер входных файлов с результатом для ограниченного числа строк.

Сохраните папку `artifacts/spark_etl` перед очисткой. На Mac или Linux выполните из каталога пакета:

~~~sh
df -h .
rm -rf data/wikiomnia_raw data/wikiomnia_parquet spark_tmp
df -h .
~~~

В Windows PowerShell выполните из каталога пакета:

~~~powershell
Get-PSDrive -Name (Get-Location).Drive.Name
Remove-Item -Recurse -Force data/wikiomnia_raw,data/wikiomnia_parquet,spark_tmp
Get-PSDrive -Name (Get-Location).Drive.Name
~~~

## Скриншоты для `docs/screenshots/`

1. `01_wikiomnia_download.png` — итог загрузки и манифеста с 18 проверенными файлами, 14,63 ГБ и выполненным порогом 10 ГБ.
2. `02_spark_etl_dag.png` — версия PySpark 3.5, вывод этапов ETL и план из `spark_dag_explain.txt` или DAG задания в Spark UI.
3. `03_parquet_partitions.png` — каталоги `batch_id=…`, объёмы JSONL и Parquet и коэффициент сжатия полного прогона.
4. `04_charts_and_leakage.png` — три графика и вывод проверки с 0% утечки заголовков и 100% покрытия оценки.
5. `05_disk_cleanup.png` — объём диска до и после очистки и сообщение об удалении среды Colab или завершённая локальная очистка.
6. `06_github_pr.png` — PR в `main` и вкладка Commits с автором `@tolstomyshechka`.

## Git и Pull Request для `@tolstomyshechka`

Выполните команды в Bash или Git Bash. Укажите абсолютные пути к распакованному пакету, шести файлам отчёта и папке со скриншотами. Для Colab сначала распакуйте `bogdan_spark_results.zip` в папку отчёта. Снимок открытого PR добавьте отдельным коммитом после его создания.

~~~bash
HANDOFF_DIR="$HOME/Downloads/bogdan_spark_etl"
RESULTS_DIR="$HANDOFF_DIR/artifacts/spark_etl"
SCREENSHOTS_DIR="$HOME/Downloads/spark-screenshots"

git clone https://github.com/kkropachev12/netology-automl-bigdata.git
cd netology-automl-bigdata
git switch -c feat/spark-etl-local origin/main
git config user.name
git config user.email
~~~

Убедитесь, что имя соответствует вашему профилю, а почта привязана к аккаунту `@tolstomyshechka`. При необходимости задайте их в этом репозитории. Значения можно взять в настройках своего аккаунта, включая адрес GitHub `noreply`.

~~~bash
git config --local user.name "ИМЯ_В_GITHUB"
git config --local user.email "ПОДТВЕРЖДЁННЫЙ_АДРЕС"
git var GIT_AUTHOR_IDENT

mkdir -p src/automl_bigdata/spark tests notebooks artifacts/spark_etl docs/screenshots
cp "$HANDOFF_DIR"/spark/{__init__,download_wikiomnia,etl_wikiomnia,etl_transforms,etl_charts}.py src/automl_bigdata/spark/
cp "$HANDOFF_DIR/tests/test_spark_etl.py" tests/
cp "$HANDOFF_DIR/notebooks/colab_spark_etl.ipynb" notebooks/
cp "$HANDOFF_DIR/RUNBOOK_BOGDAN_LOCAL_COLAB.md" docs/spark_etl_local_colab_runbook.md
cp "$RESULTS_DIR"/{spark_benchmark_metrics.json,spark_dag_explain.txt,download_manifest.json,compression_benchmark.png,cache_speedup.png,eda_distributions.png} artifacts/spark_etl/
cp "$SCREENSHOTS_DIR"/{01_wikiomnia_download,02_spark_etl_dag,03_parquet_partitions,04_charts_and_leakage,05_disk_cleanup}.png docs/screenshots/
git add src/automl_bigdata/spark tests/test_spark_etl.py notebooks/colab_spark_etl.ipynb artifacts/spark_etl docs/screenshots docs/spark_etl_local_colab_runbook.md
git diff --cached --name-only
git commit -m "Add local WikiOmnia Spark ETL and benchmarks"
git show --no-patch --format='%an <%ae>'
git push -u origin feat/spark-etl-local
gh pr create --base main --head feat/spark-etl-local --title "WikiOmnia ETL на Spark 3.5" --body "Локальный и Colab-прогон, Parquet, метрики и скриншоты."
~~~

Откройте PR в GitHub, проверьте, что коммит связан с `@tolstomyshechka`, и сохраните снимок `06_github_pr.png`. Добавьте его в тот же PR.

~~~bash
cp "$SCREENSHOTS_DIR/06_github_pr.png" docs/screenshots/
git add docs/screenshots/06_github_pr.png
git commit -m "Add Spark ETL pull request screenshot"
git push
~~~

### Что нельзя коммитить

- Сырые JSONL (14,63 ГБ) и любые Parquet-файлы.
- `.env`, токены и ключи.
- `bogdan_spark_etl.zip` и `bogdan_spark_results.zip`.
