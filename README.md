# Эмилия Исхакова

Проекты по аналитике данных, классическому ML и NLP. ФКН ВШЭ, программы «Прикладная математика и информатика» и «Финансовые технологии и анализ данных».

## Избранные проекты

| Проект | Постановка и результат |
| --- | --- |
| [Классификация токсичных сообщений](projects/toxicity-classification.md) | 80 000 комментариев. На валидации при пороге разметки 0,40 логистическая регрессия дала **ROC-AUC 0,9317** против 0,8505 у дерева. |
| [Рекомендательные системы](projects/recommendations.md) | Вклад Эмилии — сценарий ItemKNN. Лучший вариант общей системы в 100 попытках Optuna дал **Recall@10 0,3903** на валидации. |
| [Диагностика электродвигателей](projects/motor-anomalies.md) | На тесте с синтетическими аномалиями дополнительный слой классификации для LSTM-AE дали **F1 0,910** против 0,801 и ROC-AUC 0,915 против 0,774. |
| [Прогноз сальдо на следующий день](projects/balance-forecast.md) | Пять моделей, отбор признаков и проверка по времени. Лучший вариант XGBoost — **TH-MAE 0,613** против 0,593 у SARIMAX. |
| [Прогноз дохода клиентов](projects/income-model.md) | Каскад CatBoost. На внутреннем разбиении из 15 358 объектов классификатор диапазона дал **ROC-AUC 0,8877**. |
| [Оценка LLM на математических задачах](projects/llm-evaluation.md) | 80 задач на двух языках. На Easy точность выросла с **82,5% до 100%**. Итоговый подход дал 100% на Medium и 50% на Hard. |

## Ноутбуки по направлениям

| Направление | Ноутбуки |
| --- | --- |
| [Аналитика](notebooks/analytics/) | [A/B-тест, SRM и CUPED](notebooks/analytics/ab_cuped.ipynb), [SQL и розничная аналитика](notebooks/analytics/retail_sql.ipynb) |
| [Классический ML](notebooks/classical-ml/) | [Рекомендации и временной сплит](notebooks/classical-ml/itemknn_recommendations.ipynb), [прогноз сальдо](notebooks/classical-ml/balance_forecast.ipynb), [детекция аномалий](notebooks/classical-ml/motor_anomaly_baseline.ipynb), [EM для смесей](notebooks/classical-ml/em_mixtures.ipynb) |
| [NLP и LLM](notebooks/nlp/) | [Точная оценка числовых ответов](notebooks/nlp/llm_evaluation.ipynb), [парное сравнение баллов и поправка Холма](notebooks/nlp/ordinal_llm_comparison.ipynb) |

Примеры используют синтетические данные и Python 3.10+. Для открытия ноутбуков в Jupyter нужно ядро Python. Ячейки можно запускать из их папок или из корня репозитория. Результаты сохранены в файлах. Оригиналы и расположение данных собраны в [указателе источников](DATA_SOURCES.md).

## Код и готовые отчёты

Три модуля используют стандартную библиотеку Python и принимают CSV. Ноутбуки показывают работу тех же модулей на небольших примерах.

| Задача | Вход и метрики | Результат примера |
| --- | --- | --- |
| [Анализ A/B-теста](portfolio_lab/experiments.py) | `user,arm,before,converted`. Конверсия, лифт, доверительный интервал, диагностика SRM и CUPED. | 20 000 синтетических наблюдений, снижение оценочной дисперсии на 4,1%. [JSON](examples/results/cuped-demo.json) |
| [Офлайн-оценка рекомендаций](portfolio_lab/recommendations.py) | `user,item,timestamp`. Временное отсечение, Recall@K, NDCG@K, покрытие каталога и причины исключения. | В синтетическом примере Recall@10 вырос с 0,198 у популярности до 0,789 у ItemKNN. [JSON](examples/results/itemknn-demo.json) |
| [Оценка числовых ответов LLM](portfolio_lab/llm_eval.py) | `id,lang,level,expected,baseline,with_tools`. Строгое сравнение чисел, парные изменения, разрезы и интервалы Уилсона. | 12 тестовых строк с заведомо известными ответами. [JSON](examples/results/llm-eval-demo.json) |

Запуск из корня репозитория

```bash
python -m portfolio_lab.experiments --demo
python -m portfolio_lab.recommendations --demo --cutoff 8 --k 10
python -m portfolio_lab.llm_eval examples/llm/answers.csv
python -m unittest discover -s tests -v
```

Для своих данных замените `--demo` на `--observations path.csv` или `--events path.csv --cutoff N` соответственно. В рекомендациях `timestamp` и `cutoff` — целые числа в одной единице времени. В модуле A/B поле `converted` принимает 0 или 1, а `before` содержит измерение до эксперимента.

## Остальные кейсы

- **Аналитика.** [A/B-тесты](projects/ab-testing.md) · [Розничная SQL-база](projects/retail-sql.md) · [Хранилище заказов](projects/order-warehouse.md).
- **ML.** [Прогноз солнечной активности](projects/solar-activity.md) · [EM для смесей](projects/em-mixtures.md) · [Сервис обучения и инференса](projects/ml-service.md).
- **NLP.** [Сравнение трёх языковых моделей по баллам](projects/llm-model-comparison.md) · [Классификация и генерация текста](projects/nlp-practice.md).
