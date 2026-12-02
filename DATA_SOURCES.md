# Где взять данные и код

## Хранилище данных по заказам

Командный репозиторий доступен в ветке `HW1`. В его `README.md` указан архив `mock_data.zip` размером около 49 МБ. Для запуска оригинала поместите CSV из архива в папку `init-script/sql/mock_data/` командного проекта. [Репозиторий](https://github.com/Airatich/HSE_FTiAD_DWH/tree/HW1) · [Архив с CSV](https://disk.360.yandex.ru/d/5KJFK2Ly0S0Drg)

## Оценка LLM на математических задачах

Таблицы `allproblems1.xlsx` и `allproblems2.xlsx` находятся в репозитории исследования рядом с `agents.ipynb`. Их можно скачать отдельно для разбора исходного бенчмарка. Для [демонстрационного ноутбука](notebooks/nlp/llm_evaluation.ipynb) достаточно CSV из этого портфолио. [Таблица 1](https://github.com/emiliaiskhakova/Research-on-the-Use-of-LLM/blob/main/allproblems1.xlsx) · [Таблица 2](https://github.com/emiliaiskhakova/Research-on-the-Use-of-LLM/blob/main/allproblems2.xlsx) · [Исходный ноутбук](https://github.com/emiliaiskhakova/Research-on-the-Use-of-LLM/blob/main/agents.ipynb)

## Диагностика электродвигателей

В репозитории ВКР находятся `createdatasets (2).ipynb` и ноутбуки экспериментов. Для компактного воспроизведения схемы оценки в портфолио есть [генератор синтетических сигналов](notebooks/classical-ml/motor_anomaly_baseline.ipynb). [Репозиторий ВКР](https://github.com/emiliaiskhakova/vkr)

## Рекомендательные системы

В командном репозитории нужны `data/events.csv`, `data/item_features.csv` и `data/user_features.csv`, а также ноутбуки из корня. Доступ к исходным файлам выдаёт владелец репозитория. В [демонстрации ItemKNN](notebooks/classical-ml/itemknn_recommendations.ipynb) используются сгенерированные истории взаимодействий.

## Примеры в этом портфолио

- [Розничные продажи](examples/retail/) — три синтетических CSV и схема SQLite.
- [Числовые ответы LLM](examples/llm/answers.csv) — вручную составленная фикстура для проверки оценщика.
- [Распознавание цифр](notebooks/classical-ml/digits_classification.ipynb) — открытые изображения, включённые в scikit-learn. Отдельная загрузка файлов не требуется. [Документация набора](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [Агрегация журнала событий](notebooks/analytics/partitioned_event_aggregation.ipynb) — лог генерируется кодом в ноутбуке. Остальные новые примеры перечислены в [обзоре тем архива](STUDY_NOTES.md).
- Наблюдения для A/B-теста, временной ряд, сигналы двигателя и истории взаимодействий генерируются в соответствующих ноутбуках с фиксированными `seed`.

## Дополнительные исходные работы

- [Указатель ноутбуков из архивов](notebooks/archive/) описывает данные для Hadoop, PyTorch, NLP, A/B-тестов и прогноза спроса.

- **Сравнение GigaChat, DeepSeek и YandexGPT.** В репозитории есть ноутбук, `resdata.xlsx` и сборник заданий. [Исходный проект](https://github.com/emiliaiskhakova/LLM-analysis)
- **Токсичность.** В репозитории доступны отдельные ноутбуки отбора данных, дерева и логистической регрессии, SVM и градиентного бустинга. Эксперименты читают подготовленные `train.csv`, `val.csv` и `test.csv`. [Исходный проект](https://github.com/emiliaiskhakova/advb)
- **Доход клиентов.** В репозитории хакатона есть ноутбук построения модели и сохранённые предсказания. [Исходный проект](https://github.com/emiliaiskhakova/-Hack-Change)

## Публичные данные расширенных ноутбуков

- Рекомендации используют 1 000 209 рейтингов MovieLens. Архив загружается при первом запуске и проверяется по SHA-256. [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)
- Ноутбук по тональности и языковому моделированию использует NLTK Movie Reviews. [Корпуса NLTK](https://www.nltk.org/nltk_data/)
- Парное сравнение GigaChat, DeepSeek и YandexGPT заново читает опубликованный файл баллов и проверяет состав трёх исходных разделов. [Таблица оценок](https://github.com/emiliaiskhakova/LLM-analysis/blob/main/resdata.xlsx)
