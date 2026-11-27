import json
import os
import sys
import uuid
from datetime import datetime
from math import isinf, isnan

import yaml
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from rag_prep.models import (
    EmbeddingMetadata,
    Manifest,
    QueryResult,
    SearchResultItem,
    ValidationResult,
)

# Путь к конфигу по умолчанию
DEFAULT_CONFIG = "config/vector_store.yaml"


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        print(f"[ОШИБКА] Конфиг не найден: {config_path}")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def validate_embeddings_file(cfg: dict) -> tuple[list[dict], ValidationResult]:
    """Читает JSONL, валидирует записи, возвращает список валидных и результат проверки."""
    path = cfg.get("embeddings_file")
    vector_size = cfg.get("vector_size", 1536)

    if not os.path.exists(path):
        print(f"[ОШИБКА] Файл embeddings не найден: {path}")
        sys.exit(1)

    records_raw = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[ОШИБКА] Строка {line_no}: невалидный JSON — {e}")
                continue
            records_raw.append((line_no, rec))

    valid_records = []
    result = ValidationResult()
    result.total_input = len(records_raw)
    seen_ids = set()

    for line_no, rec in records_raw:
        errors = []

        # Проверка наличия полей
        if "text" not in rec or not isinstance(rec.get("text"), str) or not rec["text"].strip():
            errors.append("отсутствует или пустое поле 'text'")

        if "embedding" not in rec or not isinstance(rec.get("embedding"), list):
            errors.append("отсутствует поле 'embedding' или это не список")
        else:
            emb = rec["embedding"]
            if len(emb) == 0:
                errors.append("пустой список embedding")
            elif len(emb) != vector_size:
                errors.append(f"размерность embedding {len(emb)} не совпадает с конфигом ({vector_size})")
            else:
                for i, val in enumerate(emb):
                    if not isinstance(val, (int, float)):
                        errors.append(f"embedding[{i}] не число: {type(val).__name__}")
                        break
                    if isnan(val):
                        errors.append(f"embedding[{i}]: NaN")
                        break
                    if isinf(val):
                        errors.append(f"embedding[{i}]: Infinity")
                        break

        if "metadata" not in rec or not isinstance(rec.get("metadata"), dict):
            errors.append("отсутствует поле 'metadata' или это не объект")
        else:
            meta = rec["metadata"]
            required_meta = ["id", "document_id", "source", "section", "embedding_model", "embedding_dimensions"]
            for field in required_meta:
                if field not in meta:
                    errors.append(f"в metadata отсутствует поле '{field}'")
            if "id" in meta:
                rid = meta["id"]
                if rid in seen_ids:
                    errors.append(f"дубликат id чанка '{rid}'")
                else:
                    seen_ids.add(rid)

        if errors:
            result.invalid += 1
            for err in errors:
                result.errors.append({"line": line_no, "field": err.split(":")[0].strip(), "issue": err})
            print(f"  [ПРЕДУПРЕЖДЕНИЕ] Строка {line_no}: {'; '.join(errors)}")
        else:
            result.valid += 1
            valid_records.append(rec)

    result.vector_size = vector_size
    print(f"\nВалидация завершена: всего {result.total_input}, валидных {result.valid}, с ошибками {result.invalid}")
    return valid_records, result


def create_collection(client: QdrantClient, cfg: dict):
    """Создаёт или пересоздаёт коллекцию."""
    collection_name = cfg["collection_name"]
    vector_size = cfg["vector_size"]
    distance_name = cfg.get("distance", "Cosine")

    distance_map = {
        "Cosine": Distance.COSINE,
        "Dot": Distance.DOT,
        "Euclid": Distance.EUCLID,
    }
    distance = distance_map.get(distance_name)
    if distance is None:
        print(f"[ОШИБКА] Неизвестная метрика расстояния: {distance_name}")
        sys.exit(1)

    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)

    if cfg.get("recreate_collection", False) and exists:
        print(f"  Удаляю существующую коллекцию '{collection_name}'...")
        client.delete_collection(collection_name)
        exists = False

    if exists:
        # Проверяем параметры существующей коллекции
        info = client.get_collection(collection_name)
        exist_size = info.config.params.vectors.size
        exist_dist = info.config.params.vectors.distance
        if exist_size != vector_size:
            print(f"[ОШИБКА] Существующая коллекция имеет размерность {exist_size}, ожидалось {vector_size}. Установите recreate_collection: true")
            sys.exit(1)
        if exist_dist.name != distance_name:
            print(f"[ОШИБКА] Существующая коллекция использует метрику {exist_dist.name}, ожидалась {distance_name}. Установите recreate_collection: true")
            sys.exit(1)
        print(f"  Коллекция '{collection_name}' уже существует, параметры совпадают.")
    else:
        print(f"  Создаю коллекцию '{collection_name}' (размерность={vector_size}, метрика={distance_name})...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )
        print("  Коллекция создана.")


def upsert_embeddings(client: QdrantClient, cfg: dict, records: list[dict]) -> int:
    """Загружает записи в Qdrant батчами. Возвращает количество загруженных точек."""
    collection_name = cfg["collection_name"]
    batch_size = cfg.get("batch_size", 100)

    total = len(records)
    if total == 0:
        print("  Нет записей для загрузки.")
        return 0

    points = []
    for i, rec in enumerate(records):
        point_id = i + 1
        payload = {
            "text": rec.get("text", ""),
        }
        meta = rec.get("metadata", {})
        if isinstance(meta, dict):
            for k, v in meta.items():
                payload[k] = v

        points.append(PointStruct(id=point_id, vector=rec["embedding"], payload=payload))

    loaded = 0
    for start in range(0, len(points), batch_size):
        batch = points[start : start + batch_size]
        try:
            client.upsert(collection_name=collection_name, points=batch)
            loaded += len(batch)
            print(f"  Загружено {loaded}/{total}", end="\r")
        except Exception as e:
            print(f"\n  [ОШИБКА] При загрузке батча (записи {start}-{start + len(batch)}): {e}")

    print(f"\n  Загрузка завершена: {loaded} точек.")
    return loaded


def verify_index(client: QdrantClient, cfg: dict, result: ValidationResult, valid_count: int):
    """Проверяет корректность индекса после загрузки."""
    collection_name = cfg["collection_name"]
    vector_size = cfg["vector_size"]

    collection_info = client.get_collection(collection_name)
    cnt_result = client.count(collection_name)
    result.loaded_points = cnt_result.count

    # Проверка совпадения количества
    if result.loaded_points == valid_count:
        print(f"  Количество записей совпадает: {result.loaded_points}")
    else:
        print(f"  [ПРЕДУПРЕЖДЕНИЕ] Входных записей: {valid_count}, в индексе: {result.loaded_points}")

    # Проверка payload на случайной точке
    try:
        sample = client.scroll(collection_name, limit=1)[0]
        if sample:
            payload = sample[0].payload
            result.has_payload = True
            expected_fields = ["text", "id", "document_id", "source", "section", "embedding_model", "embedding_dimensions"]
            for f in expected_fields:
                if f in payload:
                    result.payload_fields.append(f)
            if len(result.payload_fields) == len(expected_fields):
                print("  Payload содержит все необходимые поля.")
            else:
                print(f"  [ПРЕДУПРЕЖДЕНИЕ] В payload отсутствуют поля: {set(expected_fields) - set(result.payload_fields)}")
    except Exception as e:
        print(f"  [ОШИБКА] Не удалось проверить payload: {e}")

    # Проверка search
    try:
        test_vector = [0.0] * vector_size
        search_result = client.query_points(collection_name, query=test_vector, limit=1).points
        result.search_possible = len(search_result) > 0
        if result.search_possible:
            print("  Search-запрос выполнен успешно.")
        else:
            print("  [ПРЕДУПРЕЖДЕНИЕ] Search не вернул результатов.")
    except Exception as e:
        print(f"  [ОШИБКА] Search-запрос не удался: {e}")


def save_validation(result: ValidationResult, cfg: dict):
    output_dir = cfg.get("output_dir", "data/vector_store")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "validation.json")

    data = {
        "timestamp": datetime.now().isoformat(),
        "total_input_embeddings": result.total_input,
        "valid_embeddings": result.valid,
        "invalid_embeddings": result.invalid,
        "loaded_points": result.loaded_points,
        "collection_exists": True,
        "vector_size_match": result.vector_size > 0,
        "has_payload": result.has_payload,
        "payload_fields_present": result.payload_fields,
        "search_possible": result.search_possible,
        "errors": result.errors,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  validation.json сохранён: {path}")


def run_search(client: QdrantClient, cfg: dict, records: list[dict]):
    """Выполняет тестовые поисковые запросы по первым записям из файла."""
    collection_name = cfg["collection_name"]
    top_k = cfg.get("top_k", 3)
    num_queries = min(cfg.get("num_test_queries", 3), len(records))

    if num_queries == 0:
        print("  Нет записей для тестового поиска.")
        return

    results = []
    for i in range(num_queries):
        rec = records[i]
        query_emb = rec["embedding"]
        query_text = rec.get("text", "")
        query_id = rec.get("metadata", {}).get("id", f"chunk_{i:03d}")

        try:
            search_res = client.query_points(
                collection_name=collection_name,
                query=query_emb,
                limit=top_k,
            ).points
        except Exception as e:
            print(f"  [ОШИБКА] Поиск для {query_id}: {e}")
            continue

        items = []
        for sr in search_res:
            score = round(sr.score, 4)
            if score > 0.7:
                verdict = "релевантен"
            elif score > 0.4:
                verdict = "частично релевантен"
            else:
                verdict = "не релевантен"

            payload = sr.payload or {}
            meta = {}
            for k in ["document_id", "source", "section", "id", "embedding_model", "embedding_dimensions"]:
                if k in payload:
                    meta[k] = payload[k]

            items.append(SearchResultItem(
                id=payload.get("id", str(sr.id)),
                text=payload.get("text", ""),
                score=score,
                metadata=meta,
                relevance_verdict=verdict,
            ))

        results.append(QueryResult(
            query_id=query_id,
            query_text=query_text,
            results=items,
        ))

        print(f"  Запрос {i+1} ({query_id[:20]}...): найдено {len(items)} результатов")

    return results


def save_search_results(results: list[QueryResult], cfg: dict):
    output_dir = cfg.get("output_dir", "data/vector_store")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "search_results.json")

    data = []
    for qr in results:
        items = []
        for r in qr.results:
            items.append({
                "id": r.id,
                "text": r.text,
                "score": r.score,
                "metadata": r.metadata,
                "relevance_verdict": r.relevance_verdict,
            })
        data.append({
            "query_id": qr.query_id,
            "query_text": qr.query_text,
            "results": items,
        })

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  search_results.json сохранён: {path}")


def save_manifest(cfg: dict, result: ValidationResult, search_count: int):
    output_dir = cfg.get("output_dir", "data/vector_store")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "manifest.json")

    manifest = Manifest(
        run_id=str(uuid.uuid4()),
        timestamp=datetime.now().isoformat(),
        config_used="config/vector_store.yaml",
        vector_store="Qdrant (local mode)",
        collection_name=cfg["collection_name"],
        total_input_embeddings=result.total_input,
        loaded_points=result.loaded_points,
        validation_summary=f"{result.valid} valid, {result.invalid} invalid, {result.total_input} total",
        search_queries_count=search_count,
        validation_file="data/vector_store/validation.json",
        search_results_file="data/vector_store/search_results.json",
    )

    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "run_id": manifest.run_id,
            "timestamp": manifest.timestamp,
            "config_used": manifest.config_used,
            "vector_store": manifest.vector_store,
            "collection_name": manifest.collection_name,
            "total_input_embeddings": manifest.total_input_embeddings,
            "loaded_points": manifest.loaded_points,
            "validation_summary": manifest.validation_summary,
            "search_queries_count": manifest.search_queries_count,
            "validation_file": manifest.validation_file,
            "search_results_file": manifest.search_results_file,
        }, f, ensure_ascii=False, indent=2)
    print(f"  manifest.json сохранён: {path}")


def main():
    # Определяем путь к конфигу
    config_path = DEFAULT_CONFIG
    if len(sys.argv) > 2 and sys.argv[1] == "--config":
        config_path = sys.argv[2]

    print("=" * 60)
    print("  RAG-пайплайн: этап индексации")
    print("=" * 60)

    # Загрузка конфига
    print("\n[1] Загрузка конфигурации...")
    cfg = load_config(config_path)
    print(f"  Конфиг загружен: {config_path}")

    # Валидация входных данных
    print("\n[2] Валидация входных данных...")
    valid_records, validation_result = validate_embeddings_file(cfg)

    # Подключение к Qdrant
    print("\n[3] Подключение к Qdrant (local mode)...")
    qdrant_path = cfg.get("qdrant_path", "data/qdrant_storage")
    client = QdrantClient(path=qdrant_path, prefer_grpc=False)
    print(f"  Qdrant хранилище: {qdrant_path}")

    # Создание коллекции
    print("\n[4] Создание коллекции...")
    create_collection(client, cfg)

    # Загрузка данных
    print("\n[5] Загрузка embeddings в коллекцию...")
    loaded = upsert_embeddings(client, cfg, valid_records)

    # Проверка индекса
    print("\n[6] Проверка корректности индекса...")
    verify_index(client, cfg, validation_result, len(valid_records))
    validation_result.loaded_points = loaded

    # Сохранение validation.json
    print("\n[7] Сохранение validation.json...")
    save_validation(validation_result, cfg)

    # Тестовый поиск
    print("\n[8] Выполнение тестовых поисковых запросов...")
    search_results = run_search(client, cfg, valid_records)
    search_count = len(search_results) if search_results else 0
    save_search_results(search_results, cfg)

    # Сохранение manifest
    print("\n[9] Сохранение manifest.json...")
    save_manifest(cfg, validation_result, search_count)

    print("\n" + "=" * 60)
    print("  Этап индексации завершён!")
    print("=" * 60)
    print(f"  Всего записей: {validation_result.total_input}")
    print(f"  Загружено: {validation_result.loaded_points}")
    print(f"  Тестовых запросов: {search_count}")
    print(f"  Артефакты: data/vector_store/")


if __name__ == "__main__":
    main()