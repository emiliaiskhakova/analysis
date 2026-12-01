# Эмилия Исхакова

Проекты по аналитике данных, классическому ML и NLP. ФКН ВШЭ, программы «Прикладная математика и информатика» и «Финансовые технологии и анализ данных».

## Избранные проекты по сложности

Сначала идут системы с несколькими этапами моделирования и проверки, затем отдельные модели и анализ экспериментов.

| Проект | Постановка и результат |
| --- | --- |
| [Оценка LLM на математических задачах](projects/llm-evaluation.md) | 80 задач на двух языках. Внешние вычисления, планирование и проверка ответа. На Easy точность выросла с **82,5% до 100%**. Итог — 100% на Medium и 50% на Hard. |
| [Рекомендательные системы](projects/recommendations.md) | Генерация кандидатов, ранжирование и временная валидация. Вклад Эмилии — ItemKNN. Лучший из 100 вариантов общей системы дал **Recall@10 0,3903**. |
| [Hack&Change — кейс Альфа-Банка](projects/income-model.md) | Каскад CatBoost для прогноза дохода. На 15 358 строках внутреннего разбиения классификатор диапазона дал **ROC-AUC 0,8877**. |
| [Прогноз сальдо на следующий день](projects/balance-forecast.md) | 5 моделей, отбор признаков и временная проверка. XGBoost показал **TH-MAE 0,613** против 0,593 у SARIMAX. |
| [Диагностика электродвигателей](projects/motor-anomalies.md) | Три автоэнкодера. На тесте с синтетическими аномалиями F1 для LSTM-AE вырос с **0,801 до 0,910**, ROC-AUC — с 0,774 до 0,915. |
| [Классификация токсичных сообщений](projects/toxicity-classification.md) | 80 000 комментариев. При пороге разметки 0,40 логистическая регрессия дала **ROC-AUC 0,9317** против 0,8505 у дерева. |

## Ноутбуки по направлениям

[Исходные ноутбуки из архивов](notebooks/archive/) включают код Hadoop и Spark, четыре эксперимента по обучению с подкреплением, проекты по NLP, классификации изображений, байесовским методам и A/B-тестам.

| Направление | Ноутбуки |
| --- | --- |
| [Аналитика](notebooks/analytics/) | [Агрегация событий и проверка SQL](notebooks/analytics/partitioned_event_aggregation.ipynb), [A/B-тест и CUPED](notebooks/analytics/ab_cuped.ipynb), [проверка A/A и SRM](notebooks/analytics/aa_sensitivity.ipynb), [SQL и розничная аналитика](notebooks/analytics/retail_sql.ipynb), [байесовский анализ долей](notebooks/analytics/bayes_small_samples.ipynb) |
| [Классический ML](notebooks/classical-ml/) | [Каскад прогноза дохода](notebooks/classical-ml/income_cascade.ipynb), [рекомендации и временной сплит](notebooks/classical-ml/itemknn_recommendations.ipynb), [прогноз сальдо](notebooks/classical-ml/balance_forecast.ipynb), [детекция аномалий](notebooks/classical-ml/motor_anomaly_baseline.ipynb), [оценка 3D-детекций](notebooks/classical-ml/box3d_evaluation.ipynb), [Gridworld](notebooks/classical-ml/gridworld_dynamic_programming.ipynb), [распознавание цифр](notebooks/classical-ml/digits_classification.ipynb), [EM для смесей](notebooks/classical-ml/em_mixtures.ipynb), [ограниченная оптимизация](notebooks/classical-ml/bounded_optimization.ipynb) |
| [NLP и LLM](notebooks/nlp/) | [Точная оценка числовых ответов](notebooks/nlp/llm_evaluation.ipynb), [парное сравнение баллов и поправка Холма](notebooks/nlp/ordinal_llm_comparison.ipynb) |

Ноутбуки используют синтетические данные, а распознавание цифр — открытый набор scikit-learn. Для базовых ноутбуков нужен Python 3.10+. Для каскада, оптимизации и распознавания цифр используйте Python 3.12+ и [зависимости для ML](requirements-ml.txt). Ячейки можно запускать из их папок или из корня репозитория. Результаты сохранены в файлах. Оригиналы и расположение данных собраны в [указателе источников](DATA_SOURCES.md), а связь новых примеров с восемью темами — в [обзоре архива](STUDY_NOTES.md).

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
- **ML.** [DQN, PPO и SAC](projects/reinforcement-learning.md) · [Прогноз спроса](projects/demand-forecast.md) · [Прогноз солнечной активности](projects/solar-activity.md) · [EM для смесей](projects/em-mixtures.md) · [Сервис обучения и инференса](projects/ml-service.md).
- **NLP.** [Классификация и генерация текста](projects/nlp-practice.md) · [Сравнение трёх языковых моделей по баллам](projects/llm-model-comparison.md) · [QA-ассистент с поиском по документам](projects/rag-assistant.md).
