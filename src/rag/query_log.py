"""Journal des requêtes : une ligne JSON par question posée.

Utilisé par `RAG.ask` pour la traçabilité : savoir quels extraits ont mené à quelle réponse,
avec quels modèles. Le texte des extraits n'est pas copié, leur identifiant suffit.
"""

import datetime as dt
from pathlib import Path

from pydantic import BaseModel, Field


class ChunkHit(BaseModel):
    """Un extrait retrouvé."""

    chunk_id: str
    score: float


class QueryRecord(BaseModel):
    """Une question, sa réponse et ce qui l'a produite."""

    asked_at: dt.datetime = Field(default_factory=lambda: dt.datetime.now(dt.UTC))
    question: str
    hits: list[ChunkHit]
    answer: str
    llm_model: str
    embed_model: str
    duration_seconds: float


def log_query(record: QueryRecord, path: Path) -> None:
    """Ajoute une ligne au journal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(record.model_dump_json() + "\n")
