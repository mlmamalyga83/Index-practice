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
    EmbeddingRecord,
    Manifest,
    QueryResult,
    SearchResultItem,
    ValidationResult,
)

DEFAULT_CONFIG = "config/vector_store.yaml"


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        print(f"[ОШИБКА] Конфиг не найден: {config_path}")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def validate_config(cfg: dict):
    errors = []

    if cfg is None:
        print("[ОШИБКА] Конфиг пустой (None). Проверьте YAML-файл.")
        sys.exit(1)

    required_fields = ["embeddings_file", "collection_name", "vector_size"]
    for field in required_fields:
        if field not in cfg:
            errors.append(f"отсутствует обязательное поле '{field}'")

    if not isinstance(cfg.get("vector_size"), int) or cfg["vector_size"] <= 0:
        errors.append("vector_size должен быть положительным целым числом")

    batch_size = cfg.get("batch_size", 100)
    if not isinstance(batch_size, int) or batch_size <= 0:
        errors.append("batch_size должен быть положительным целым числом")

    top_k = cfg.get("top_k", 3)
    if not isinstance(top_k, int) or top_k <= 0:
        errors.append("top_k должен быть положительным целым числом")

    num_test_queries = cfg.get("num_test_queries", 3)
    if not isinstance(num_test_queries, int) or num_test_queries < 0:
        errors.append("num_test_queries должен быть неотрицательным целым числом")

    valid_distances = ["Cosine", "Dot", "Euclid"]
    if cfg.get("distance") not in valid_distances:
        errors.append(f"distance должен быть одним из: {', '.join(valid_distances)}")

    if errors:
        print("[ОШИБКА] Невалидный конфиг:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)


def get_distance_enum(distance_name: str) -> Distance:
    mapping = {
        "Cosine": Distance.COSINE,
        "Dot": Distance.DOT,
        "Euclid": Distance.EUCLID,
    }
    d = mapping.get(distance_name)
    if d is None:
        print(f"[ОШИБКА] Неизвестная метрика: {distance_name}")
        sys.exit(1)
    return d


def validate_embeddings_file(cfg: dict) -> tuple[list[EmbeddingRecord], ValidationResult]:
    path = cfg.get("embeddings_file")
    vector_size = cfg.get("vector_size")
    distance_name = cfg.get("distance", "Cosine")

    if not os.path.exists(path):
        print(f"[ОШИБКА] Файл embeddings не найден: {path}")
        sys.exit(1)

    result = ValidationResult()
    result.vector_size = vector_size
    seen_ids = set()
    valid_records = []
    total_lines = 0
    json_error_lines = []

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total_lines += 1

            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                json_error_lines.append(line_no)
                result.invalid += 1
                result.errors.append({
                    "line": line_no,
                    "field": "JSON",
                    "issue": f"невалидный JSON: {e}"
                })
                print(f"  [ПРЕДУПРЕЖДЕНИЕ] Строка {line_no}: невалидный JSON — {e}")
                continue

            if not isinstance(rec, dict):
                result.invalid += 1
                result.errors.append({
                    "line": line_no,
                    "field": "структура",
                    "issue": f"JSON не является объектом (получен {type(rec).__name__})"
                })
                print(f"  [ПРЕДУПРЕЖДЕНИЕ] Строка {line_no}: JSON не является объектом")
                continue

            errors = []

            text = rec.get("text")
            if not text or not isinstance(text, str) or not text.strip():
                errors.append("отсутствует или пустое поле 'text'")

            embedding = rec.get("embedding")
            if not isinstance(embedding, list):
                errors.append("отсутствует поле 'embedding' или это не список")
            else:
                if len(embedding) == 0:
                    errors.append("пустой список embedding")
                elif len(embedding) != vector_size:
                    errors.append(f"размерность embedding {len(embedding)} не совпадает с конфигом ({vector_size})")
                else:
                    all_zero = True
                    for i, val in enumerate(embedding):
                        if type(val) is bool:
                            errors.append(f"embedding[{i}]: булево значение (True/False) не допускается")
                            break
                        if not isinstance(val, (int, float)):
                            errors.append(f"embedding[{i}] не число: {type(val).__name__}")
                            break
                        if isnan(val):
                            errors.append(f"embedding[{i}]: NaN")
                            break
                        if isinf(val):
                            errors.append(f"embedding[{i}]: Infinity")
                            break
                        if val != 0.0:
                            all_zero = False
                    if distance_name == "Cosine" and all_zero and len(embedding) > 0:
                        errors.append("нулевой вектор не допускается для метрики Cosine")

            meta = rec.get("metadata")
            if not isinstance(meta, dict):
                errors.append("отсутствует поле 'metadata' или это не объект")
            else:
                required_meta = ["id", "document_id", "source", "embedding_model", "embedding_dimensions"]
                for field in required_meta:
                    if field not in meta:
                        errors.append(f"в metadata отсутствует поле '{field}'")

                if "id" in meta:
                    rid = meta["id"]
                    if not rid or not isinstance(rid, str) or not rid.strip():
                        errors.append("metadata.id пустой или не строка")

                if "document_id" in meta:
                    if not meta["document_id"] or not isinstance(meta["document_id"], str):
                        errors.append("metadata.document_id пустой или не строка")

                if "source" in meta:
                    if not meta["source"] or not isinstance(meta["source"], str):
                        errors.append("metadata.source пустой или не строка")

                if "embedding_model" in meta:
                    if not meta["embedding_model"] or not isinstance(meta["embedding_model"], str):
                        errors.append("metadata.embedding_model пустой или не строка")

                if "embedding_dimensions" in meta:
                    dims = meta["embedding_dimensions"]
                    if type(dims) is bool:
                        errors.append("metadata.embedding_dimensions не может быть булевым значением")
                    elif not isinstance(dims, int) or dims <= 0:
                        errors.append("metadata.embedding_dimensions должен быть положительным целым числом")
                    elif dims != vector_size:
                        errors.append(f"metadata.embedding_dimensions ({dims}) не совпадает с vector_size ({vector_size})")

                if "section" in meta and meta["section"] is not None:
                    if not isinstance(meta["section"], str):
                        errors.append("metadata.section должен быть строкой")

                rid = meta.get("id")
                if rid and isinstance(rid, str) and rid.strip():
                    if rid in seen_ids:
                        errors.append(f"дубликат id чанка '{rid}'")

            if errors:
                result.invalid += 1
                for err in errors:
                    result.errors.append({"line": line_no, "field": err.split(":")[0].strip(), "issue": err})
                print(f"  [ПРЕДУПРЕЖДЕНИЕ] Строка {line_no}: {'; '.join(errors)}")
            else:
                result.valid += 1
                if isinstance(meta, dict) and "id" in meta:
                    seen_ids.add(meta["id"])

                model_name = meta.get("embedding_model", "")
                if model_name:
                    result.models.add(model_name)

                emb_meta = EmbeddingMetadata(
                    id=meta.get("id", ""),
                    document_id=meta.get("document_id", ""),
                    source=meta.get("source", ""),
                    section=meta.get("section", ""),
                    embedding_model=model_name,
                    embedding_dimensions=meta.get("embedding_dimensions", vector_size),
                )
                record = EmbeddingRecord(
                    text=text,
                    embedding=embedding,
                    metadata=emb_meta,
                    raw_metadata=meta,
                )
                valid_records.append(record)

    if len(result.models) > 1:
        print(f"  [ПРЕДУПРЕЖДЕНИЕ] Используются разные модели эмбеддингов: {', '.join(result.models)}")

    result.total_input = total_lines
    print(f"\nВалидация завершена: всего строк {total_lines}, валидных {result.valid}, с ошибками {result.invalid}")
    return valid_records, result


def create_collection(client: QdrantClient, cfg: dict):
    collection_name = cfg["collection_name"]
    vector_size = cfg["vector_size"]
    distance = get_distance_enum(cfg.get("distance", "Cosine"))

    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)

    if cfg.get("recreate_collection", False) and exists:
        print(f"  Удаляю существующую коллекцию '{collection_name}'...")
        client.delete_collection(collection_name)
        exists = False

    if exists:
        info = client.get_collection(collection_name)
        exist_size = info.config.params.vectors.size
        exist_dist = info.config.params.vectors.distance
        if exist_size != vector_size:
            print(f"[ОШИБКА] Существующая коллекция имеет размерность {exist_size}, ожидалось {vector_size}. Установите recreate_collection: true")
            sys.exit(1)
        if exist_dist != distance:
            print(f"[ОШИБКА] Существующая коллекция использует метрику {exist_dist.name}, ожидалась {distance.name}. Установите recreate_collection: true")
            sys.exit(1)
        print(f"  Коллекция '{collection_name}' уже существует, параметры совпадают.")
    else:
        print(f"  Создаю коллекцию '{collection_name}' (размерность={vector_size}, метрика={distance.name})...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )
        print("  Коллекция создана.")


def upsert_embeddings(client: QdrantClient, cfg: dict, records: list[EmbeddingRecord]) -> int:
    collection_name = cfg["collection_name"]
    batch_size = cfg.get("batch_size", 100)

    if not records:
        print("  Нет записей для загрузки.")
        return 0

    points = []
    for rec in records:
        point_id = uuid.uuid5(uuid.NAMESPACE_DNS, rec.metadata.id).int % (2**63)
        payload = {
            "text": rec.text,
            "metadata": dict(rec.raw_metadata),
        }
        points.append(PointStruct(id=point_id, vector=rec.embedding, payload=payload))

    loaded = 0
    for start in range(0, len(points), batch_size):
        batch = points[start: start + batch_size]
        try:
            client.upsert(collection_name=collection_name, points=batch)
            loaded += len(batch)
            print(f"  Загружено {loaded}/{len(points)}", end="\r")
        except Exception as e:
            print(f"\n  [ОШИБКА] При загрузке батча (записи {start}-{start + len(batch)}): {e}")

    print(f"\n  Загрузка завершена: {loaded} точек.")
    return loaded


def verify_index(client: QdrantClient, cfg: dict, result: ValidationResult, valid_count: int):
    collection_name = cfg["collection_name"]
    vector_size = cfg["vector_size"]

    collection_info = client.get_collection(collection_name)
    actual_size = collection_info.config.params.vectors.size
    result.vector_size_match = (actual_size == vector_size)
    if result.vector_size_match:
        print(f"  Размерность совпадает: {actual_size}")
    else:
        print(f"  [ПРЕДУПРЕЖДЕНИЕ] Размерность в коллекции ({actual_size}) не совпадает с конфигом ({vector_size})")

    cnt_result = client.count(collection_name)
    result.loaded_points = cnt_result.count

    if result.loaded_points == valid_count:
        print(f"  Количество записей совпадает: {result.loaded_points}")
    else:
        print(f"  [ПРЕДУПРЕЖДЕНИЕ] Валидных записей: {valid_count}, в индексе: {result.loaded_points}")

    try:
        sample = client.scroll(collection_name, limit=1, with_vectors=False)[0]
        if sample:
            payload = sample[0].payload
            result.has_payload = True
            expected_fields = ["text", "metadata"]
            for f in expected_fields:
                if f in payload:
                    result.payload_fields.append(f)
                else:
                    result.payload_fields.append(f"{f}:отсутствует")
            if "text" in payload and "metadata" in payload:
                print("  Payload содержит text и metadata.")
            meta_inner = payload.get("metadata", {})
            inner_fields = ["id", "document_id", "source", "embedding_model", "embedding_dimensions"]
            missing = [f for f in inner_fields if f not in meta_inner]
            if missing:
                print(f"  [ПРЕДУПРЕЖДЕНИЕ] В metadata отсутствуют поля: {missing}")
    except Exception as e:
        print(f"  [ОШИБКА] Не удалось проверить payload: {e}")

    try:
        first_embedding = None
        scroll_all = client.scroll(collection_name, limit=1, with_vectors=True)[0]
        if scroll_all:
            first_embedding = scroll_all[0].vector

        if first_embedding:
            search_result = client.query_points(collection_name, query=first_embedding, limit=1).points
            result.search_possible = len(search_result) > 0
            if result.search_possible:
                print("  Search-запрос выполнен успешно (по реальному вектору).")
        else:
            print("  [ПРЕДУПРЕЖДЕНИЕ] Нет точек для тестового поиска в verify_index.")
            result.search_possible = False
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
        "vector_size_match": result.vector_size_match,
        "has_payload": result.has_payload,
        "payload_fields_present": result.payload_fields,
        "search_possible": result.search_possible,
        "errors": result.errors,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  validation.json сохранён: {path}")
    return path


def run_search(client: QdrantClient, cfg: dict, records: list[EmbeddingRecord]) -> list[QueryResult]:
    collection_name = cfg["collection_name"]
    top_k = cfg.get("top_k", 3)
    num_queries = min(cfg.get("num_test_queries", 3), len(records))
    distance_name = cfg.get("distance", "Cosine")

    if num_queries == 0 or not records:
        print("  Нет записей для тестового поиска.")
        return []

    results = []
    for i in range(num_queries):
        rec = records[i]
        query_emb = rec.embedding
        query_text = rec.text
        query_id = rec.metadata.id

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
            verdict = _judge_relevance(score, distance_name)

            payload = sr.payload or {}
            meta_inner = payload.get("metadata", {})
            if not isinstance(meta_inner, dict):
                meta_inner = {}

            chunk_id = meta_inner.get("id", str(sr.id))
            chunk_text = payload.get("text", "")

            items.append(SearchResultItem(
                id=chunk_id,
                text=chunk_text,
                score=score,
                metadata=dict(meta_inner),
                relevance_verdict=verdict,
            ))

        results.append(QueryResult(
            query_id=query_id,
            query_text=query_text,
            results=items,
        ))

        self_match = any(r.id == query_id and r.score > 0.99 for r in items)
        status = "OK" if self_match else "внимание: себя не нашёл"
        print(f"  Запрос {i+1} ({query_id[:20]}...): найдено {len(items)} результатов [{status}]")

    return results


def _judge_relevance(score: float, distance_name: str) -> str:
    if distance_name == "Euclid":
        # Qdrant для Euclid возвращает score = 1/(1+d), где d — евклидово расстояние
        # score > 0.8 => очень близко; 0.5–0.8 => умеренно; < 0.5 => далеко
        if score > 0.8:
            return "релевантен"
        elif score > 0.5:
            return "частично релевантен"
        else:
            return "не релевантен"
    elif distance_name == "Dot":
        # Dot product не нормирован, пороги условные
        if score > 0.5:
            return "релевантен"
        elif score > 0.0:
            return "частично релевантен"
        else:
            return "не релевантен"
    else:
        # Cosine similarity: [-1, 1], > 0.7 — хорошее совпадение
        if score > 0.7:
            return "релевантен"
        elif score > 0.4:
            return "частично релевантен"
        else:
            return "не релевантен"


def save_search_results(results: list[QueryResult], cfg: dict) -> str:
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
    return path


def save_manifest(cfg: dict, result: ValidationResult, search_count: int,
                  validation_path: str, search_path: str, overall_status: str):
    output_dir = cfg.get("output_dir", "data/vector_store")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "manifest.json")

    distance_name = cfg.get("distance", "Cosine")

    manifest = Manifest(
        run_id=str(uuid.uuid4()),
        timestamp=datetime.now().isoformat(),
        config_used=cfg.get("_config_path", "config/vector_store.yaml"),
        vector_store="Qdrant (local mode)",
        collection_name=cfg.get("collection_name", ""),
        total_input_embeddings=result.total_input,
        loaded_points=result.loaded_points,
        validation_summary=f"{result.valid} valid, {result.invalid} invalid, {result.total_input} total",
        search_queries_count=search_count,
        validation_file=validation_path,
        search_results_file=search_path,
        embedding_model="",
        vector_size=result.vector_size,
        distance_metric=distance_name,
        actual_points_in_collection=result.loaded_points,
        overall_status=overall_status,
    )

    meta_models = result.models if hasattr(result, 'models') else set()
    embedding_model_str = ", ".join(sorted(meta_models)) if meta_models else ""
    manifest.embedding_model = embedding_model_str

    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "run_id": manifest.run_id,
            "timestamp": manifest.timestamp,
            "config_used": manifest.config_used,
            "vector_store": manifest.vector_store,
            "collection_name": manifest.collection_name,
            "embedding_model": manifest.embedding_model,
            "total_input_embeddings": manifest.total_input_embeddings,
            "loaded_points": manifest.loaded_points,
            "vector_size": manifest.vector_size,
            "distance_metric": manifest.distance_metric,
            "actual_points_in_collection": manifest.actual_points_in_collection,
            "validation_summary": manifest.validation_summary,
            "search_queries_count": manifest.search_queries_count,
            "overall_status": manifest.overall_status,
            "validation_file": manifest.validation_file,
            "search_results_file": manifest.search_results_file,
        }, f, ensure_ascii=False, indent=2)
    print(f"  manifest.json сохранён: {path}")


def main():
    config_path = DEFAULT_CONFIG
    if len(sys.argv) > 2 and sys.argv[1] == "--config":
        config_path = sys.argv[2]

    print("=" * 60)
    print("  RAG-пайплайн: этап индексации")
    print("=" * 60)

    # 1. Конфиг
    print("\n[1] Загрузка конфигурации...")
    cfg = load_config(config_path)
    cfg["_config_path"] = config_path
    validate_config(cfg)
    print(f"  Конфиг загружен и проверен: {config_path}")

    # 2. Валидация входных данных
    print("\n[2] Валидация входных данных...")
    valid_records, validation_result = validate_embeddings_file(cfg)

    # 3. Подключение к Qdrant
    print("\n[3] Подключение к Qdrant (local mode)...")
    qdrant_path = cfg.get("qdrant_path", "data/qdrant_storage")
    client = QdrantClient(path=qdrant_path, prefer_grpc=False)
    print(f"  Qdrant хранилище: {qdrant_path}")

    # 4. Создание коллекции (только если есть что загружать)
    print("\n[4] Создание коллекции...")
    if validation_result.valid == 0:
        print("  [ПРЕДУПРЕЖДЕНИЕ] Нет валидных записей. Создание коллекции и загрузка пропущены.")
        skip_indexing = True
    else:
        skip_indexing = False

    if not skip_indexing:
        create_collection(client, cfg)

        # 5. Загрузка
        print("\n[5] Загрузка embeddings в коллекцию...")
        loaded = upsert_embeddings(client, cfg, valid_records)

        # 6. Проверка индекса
        print("\n[6] Проверка корректности индекса...")
        verify_index(client, cfg, validation_result, len(valid_records))

    # 7. Сохранение validation.json
    print("\n[7] Сохранение validation.json...")
    val_path = save_validation(validation_result, cfg)

    # 8. Тестовый поиск
    output_dir = cfg.get("output_dir", "data/vector_store")
    if not skip_indexing:
        print("\n[8] Выполнение тестовых поисковых запросов...")
        search_results = run_search(client, cfg, valid_records)
        search_path = save_search_results(search_results, cfg)
        search_count = len(search_results)
    else:
        print("\n[8] Пропущено (нет данных).")
        search_count = 0
        search_path = os.path.join(output_dir, "search_results.json")
        with open(search_path, "w", encoding="utf-8") as f:
            json.dump([], f)

    # 9. Сохранение manifest
    print("\n[9] Сохранение manifest.json...")
    if validation_result.valid > 0 and validation_result.loaded_points > 0 and validation_result.search_possible:
        overall_status = "успешно"
    elif validation_result.valid == 0:
        overall_status = "нет валидных данных"
    else:
        overall_status = "частично (проверьте validation.json)"

    save_manifest(cfg, validation_result, search_count, val_path, search_path, overall_status)

    print("\n" + "=" * 60)
    print("  Этап индексации завершён!")
    print("=" * 60)
    print(f"  Всего строк в файле: {validation_result.total_input}")
    print(f"  Валидных: {validation_result.valid}")
    print(f"  Загружено точек: {validation_result.loaded_points}")
    print(f"  Тестовых запросов: {search_count}")
    print(f"  Статус: {overall_status}")
    print(f"  Артефакты: {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    main()