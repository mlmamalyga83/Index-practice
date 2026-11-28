from dataclasses import dataclass, field
from typing import Any


@dataclass
class EmbeddingMetadata:
    id: str
    document_id: str
    source: str
    section: str
    embedding_model: str
    embedding_dimensions: int


@dataclass
class EmbeddingRecord:
    text: str
    embedding: list[float]
    metadata: EmbeddingMetadata
    raw_metadata: dict = field(default_factory=dict)


@dataclass
class ValidationResult:
    total_input: int = 0
    valid: int = 0
    invalid: int = 0
    errors: list[dict] = field(default_factory=list)
    vector_size: int = 0
    vector_size_match: bool = False
    has_payload: bool = False
    payload_fields: list[str] = field(default_factory=list)
    search_possible: bool = False
    loaded_points: int = 0
    models: set = field(default_factory=set)


@dataclass
class SearchResultItem:
    id: str
    text: str
    score: float
    metadata: dict
    relevance_verdict: str


@dataclass
class QueryResult:
    query_id: str
    query_text: str
    results: list[SearchResultItem]


@dataclass
class Manifest:
    run_id: str
    timestamp: str
    config_used: str
    vector_store: str
    collection_name: str
    total_input_embeddings: int
    loaded_points: int
    validation_summary: str
    search_queries_count: int
    validation_file: str
    search_results_file: str
    embedding_model: str = ""
    vector_size: int = 0
    distance_metric: str = ""
    actual_points_in_collection: int = 0
    overall_status: str = ""