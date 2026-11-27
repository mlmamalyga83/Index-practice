# RAG-пайплайн: этап индексации

Реализация этапа индексации данных в векторное хранилище для RAG-системы.

## Используемый vector store

Выбран **Qdrant** в режиме local mode (файловое хранилище `data/qdrant_storage/`). Причины выбора:
- Не требует установки отдельного сервера — работает как встраиваемая библиотека
- Поддерживает хранение payload (метаданных) вместе с векторами
- Простой API, хорошо документирован

## Входные данные

Файл `data/embeddings/embeddings.jsonl` — результат предыдущего этапа (чанкование и расчёт эмбеддингов). Каждая строка — JSON:
- `text` — текст чанка
- `embedding` — вектор эмбеддинга (list[float])
- `metadata` — объект с полями: `id`, `document_id`, `source`, `section`, `embedding_model`, `embedding_dimensions`

Пример создания входного файла — см. скрипт `data/embeddings/generate.py` (если есть). Либо выполнить предыдущий этап проекта.

## Как запустить индексацию

```bash
python -m rag_prep.vector_store
```

С собственным конфигом:

```bash
python -m rag_prep.vector_store --config config/vector_store.yaml
```

## Конфигурация

Все параметры вынесены в `config/vector_store.yaml`:

| Параметр | Описание |
|---|---|
| `embeddings_file` | Путь к входному JSONL |
| `collection_name` | Имя коллекции в Qdrant |
| `vector_size` | Размерность эмбеддингов |
| `distance` | Метрика расстояния (Cosine, Dot, Euclid) |
| `batch_size` | Размер батча для загрузки |
| `recreate_collection` | Пересоздавать коллекцию при запуске |
| `qdrant_path` | Путь к файловому хранилищу Qdrant |
| `output_dir` | Папка для артефактов |
| `top_k` | Сколько результатов возвращать при поиске |
| `num_test_queries` | Сколько тестовых запросов выполнять |

## Что делает скрипт

1. Читает и валидирует `embeddings.jsonl`
2. Подключается к Qdrant (local mode)
3. Создаёт или пересоздаёт коллекцию
4. Загружает валидные записи батчами
5. Проверяет корректность индекса (количество, payload, search)
6. Выполняет тестовые поисковые запросы
7. Сохраняет артефакты

## Артефакты после запуска

| Файл | Содержание |
|---|---|
| `data/vector_store/validation.json` | Результат проверки индекса |
| `data/vector_store/search_results.json` | Результаты тестового поиска |
| `data/vector_store/manifest.json` | Информация о запуске |

### Как проверить, что индекс работает корректно

- `validation.json` → `search_possible: true`, количество загруженных точек совпадает с валидными записями
- `search_results.json` → для каждого запроса есть результаты, первый результат имеет `score = 1.0` (поиск по собственному эмбеддингу)
- `manifest.json` → есть run_id, дата, количество записей

## Зависимости

```
qdrant-client>=1.9.0
pyyaml>=6.0
pydantic>=2.0
```

Установка:

```bash
pip install -r requirements.txt
```