# Эмилия Исхакова

Портфолио по аналитике данных, классическому ML и NLP. ФКН ВШЭ, программы «Прикладная математика и информатика» и «Финансовые технологии и анализ данных».

## Проекты из резюме

В описаниях — постановка и результаты исходных работ. Ноутбуки содержат дополнительные эксперименты с сохранёнными графиками, метриками и проверками. Каждый PDF объединяет разбор исходной работы и результаты отдельного прогона.

| Проект | Что можно проверить | Материалы |
| --- | --- | --- |
| [Рекомендации с ItemKNN и CatBoost](projects/recommendations.md) | 1 000 209 рейтингов MovieLens, генерация кандидатов, CatBoostRanker и тест по времени. | [Полный ноутбук](notebooks/classical-ml/itemknn_recommendations.ipynb) · [PDF](reports/recommendations.pdf) |
| [Сервис обучения и инференса моделей](projects/ml-service.md) | REST, реестр артефактов, проверка восстановления и задержки пакетных запросов. | [Полный ноутбук](notebooks/classical-ml/model_serving.ipynb) · [PDF](reports/ml-service.pdf) |
| [Прогноз сальдо на следующий день](projects/balance-forecast.md) | Пять прогнозов, скользящая проверка, календарные признаки и реакция на CUSUM. | [Полный ноутбук](notebooks/classical-ml/balance_forecast.ipynb) · [PDF](reports/balance-forecast.pdf) |
| [Hack&Change и прогноз дохода](projects/income-model.md) | Сквозной WMAE, калибровка и проверка маршрутизации каскада CatBoost. | [Полный ноутбук](notebooks/classical-ml/income_cascade.ipynb) · [PDF](reports/income-model.pdf) |
| [Сессии пользователей Avito](projects/avito-mapreduce.md) | MapReduce, сессионная агрегация, сверка с SQL и разбиение нагрузки. | [Полный ноутбук](notebooks/analytics/avito_sessionization.ipynb) · [PDF](reports/avito-mapreduce.pdf) |
| [Хранилище и когортная аналитика заказов](projects/order-warehouse.md) | Загрузка CDC, Data Vault, срезы на дату и перерасчёт опоздавших событий. | [Полный ноутбук](notebooks/analytics/order_warehouse.ipynb) · [PDF](reports/order-warehouse.pdf) |
| [A/B-тесты и чувствительность метрик](projects/ab-testing.md) | Диагностика SRM, CUPED, бутстрэп, A/A, мощность и MDE. | [Полный ноутбук](notebooks/analytics/ab_cuped.ipynb) · [PDF](reports/ab-testing.pdf) |
| [Диагностика электродвигателей](projects/motor-anomalies.md) | Спектральные признаки, пороги по валидации, тест на новых устройствах. | [Полный ноутбук](notebooks/classical-ml/motor_anomaly_baseline.ipynb) · [PDF](reports/motor-anomalies.pdf) |
| [Обучение агентов с подкреплением](projects/reinforcement-learning.md) | Q-learning, SARSA, планировщик и проверка при смене вероятностей переходов. | [Полный ноутбук](notebooks/classical-ml/rl_policy_benchmark.ipynb) · [PDF](reports/reinforcement-learning.pdf) |
| [Оценка LLM на математике](projects/llm-evaluation.md) | Контроль числового формата, проверка вычислений и парная оценка по задачам. | [Полный ноутбук](notebooks/nlp/llm_evaluation.ipynb) · [PDF](reports/llm-evaluation.pdf) |
| [Классификация токсичных сообщений](projects/toxicity-classification.md) | Словарные и символьные TF-IDF, порог модерации и проверка переноса. | [Полный ноутбук](notebooks/nlp/toxicity_robustness.ipynb) · [PDF](reports/toxicity-classification.pdf) |
| [Сравнение трёх LLM](projects/llm-model-comparison.md) | Воспроизведение исходных баллов и парные тесты на опубликованных оценках. | [Полный ноутбук](notebooks/nlp/ordinal_llm_comparison.ipynb) · [PDF](reports/llm-model-comparison.pdf) |
| [Классификация текстов и языковое моделирование](projects/nlp-practice.md) | Публичный корпус рецензий, BPE, классификация, опечатки и n-граммные модели. | [Полный ноутбук](notebooks/nlp/language_modeling_and_sentiment.ipynb) · [PDF](reports/nlp-practice.pdf) |

## Запуск ноутбуков

Из корня репозитория с Python 3.12:

```bash
python -m pip install -r requirements-notebooks.txt
python -m jupyter lab
```

Откройте ноутбук, выберите ядро Python 3 и выполните **Restart Kernel and Run All**. Для MovieLens, Movie Reviews и сравнения баллов первый запуск загружает публичный файл и проверяет контрольную сумму. Кэш хранится в `.portfolio-data/`. Можно задать другой каталог переменной `PORTFOLIO_DATA_DIR`. Образцы Digits встроены в scikit-learn. Остальные эксперименты генерируют учебные данные локально. В ноутбуках указано, к какому набору относятся метрики.

[Исходные ноутбуки из архивов](notebooks/archive/) · [Источники и наборы данных](DATA_SOURCES.md) · [Темы из архива и локальные примеры](STUDY_NOTES.md) · [Все PDF](reports/)

## Код и готовые отчёты

Три модуля с CSV-входом используют стандартную библиотеку. Отдельный модуль обучает модели для каскада дохода через NumPy и scikit-learn. Ноутбуки показывают работу модулей по шагам.

| Задача | Вход и метрики | Результат примера |
| --- | --- | --- |
| [Анализ A/B-теста](portfolio_lab/experiments.py) | `user,arm,before,converted`. Конверсия, лифт, доверительный интервал, диагностика SRM и CUPED. | 20 000 синтетических наблюдений, снижение оценочной дисперсии на 4,1%. [JSON](examples/results/cuped-demo.json) |
| [Офлайн-оценка рекомендаций](portfolio_lab/recommendations.py) | `user,item,timestamp`. Временное отсечение, Recall@K, NDCG@K, покрытие каталога и причины исключения. | В синтетическом примере Recall@10 вырос с 0,198 у популярности до 0,789 у ItemKNN. [JSON](examples/results/itemknn-demo.json) |
| [Оценка числовых ответов LLM](portfolio_lab/llm_eval.py) | `id,lang,level,expected,baseline,with_tools`. Строгое сравнение чисел, парные изменения, разрезы и интервалы Уилсона. | 12 тестовых строк с заведомо известными ответами. [JSON](examples/results/llm-eval-demo.json) |
| [Сравнение каскада и единой модели](portfolio_lab/income_cascade.py) | Временные сплиты, порог на валидации, WMAE по месяцу и сегменту. | 6 000 синтетических наблюдений. На отложенных месяцах WMAE единого регрессора 22 323,61, мягкого каскада 23 257,14. [JSON](examples/results/income-cascade-demo.json) |

Запуск из корня репозитория

```bash
python -m portfolio_lab.experiments --demo
python -m portfolio_lab.recommendations --demo --cutoff 8 --k 10
python -m portfolio_lab.llm_eval examples/llm/answers.csv
python -m unittest discover -s tests -v
```

Отдельный запуск каскада

```bash
python -m pip install -r requirements-ml.txt
python -m portfolio_lab.income_cascade
```

Для своих данных замените `--demo` на `--observations path.csv` или `--events path.csv --cutoff N` соответственно. В рекомендациях `timestamp` и `cutoff` — целые числа в одной единице времени. В модуле A/B поле `converted` принимает 0 или 1, а `before` содержит измерение до эксперимента.

## Остальные кейсы

- **Аналитика.** [A/B-тесты](projects/ab-testing.md) · [Розничная SQL-база](projects/retail-sql.md) · [Хранилище заказов](projects/order-warehouse.md).
- **Большие данные.** [Обработка 286 млн событий Avito в Hadoop и Spark](projects/avito-mapreduce.md).
- **ML.** [DQN, PPO и SAC](projects/reinforcement-learning.md) · [Прогноз спроса](projects/demand-forecast.md) · [Прогноз солнечной активности](projects/solar-activity.md) · [EM для смесей](projects/em-mixtures.md).
- **NLP.** [Классификация и генерация текста](projects/nlp-practice.md) · [Сравнение трёх языковых моделей по баллам](projects/llm-model-comparison.md) · [QA-ассистент с поиском по документам](projects/rag-assistant.md).
