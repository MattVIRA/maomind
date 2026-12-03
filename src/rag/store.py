"""Index vectoriel : garde les chunks et leurs vecteurs, et trouve les plus proches.

Cinquième étape du pipeline. L'index est construit une fois à l'ingestion, sauvegardé, puis
rechargé au démarrage. Deux fichiers : `vectors.npy` (une ligne par chunk) et `chunks.json`
(les chunks dans le même ordre, et le modèle utilisé).

Les vecteurs sont ramenés à une longueur de 1 : la similarité cosinus devient un simple produit
scalaire. Recherche exhaustive avec numpy, suffisante pour quelques milliers de chunks.
"""

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ValidationError

from rag.errors import IndexNotFoundError, InvalidIndexError
from rag.models import Chunk

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.json"


class _ChunksFile(BaseModel):
    """Contenu de `chunks.json`."""

    model: str
    chunks: list[Chunk]


class VectorStore:
    """Chunks et vecteurs, recherchables par similarité."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, model: str) -> None:
        if vectors.ndim != 2 or len(chunks) != len(vectors):
            raise InvalidIndexError("Il faut exactement un vecteur par chunk")
        self.chunks = chunks
        self.model = model
        self._vectors = _normalize(vectors)

    def search(self, query: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Renvoie les `k` chunks les plus proches et leur score, du meilleur au moins bon."""
        if query.shape != self._vectors.shape[1:]:
            raise InvalidIndexError("La question et l'index n'ont pas la même taille de vecteur")
        scores = self._vectors @ _normalize(query)
        best = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]

    def document_chunks(self, document_id: str) -> list[Chunk]:
        """Renvoie tous les chunks d'un document, dans l'ordre du texte."""
        return [chunk for chunk in self.chunks if chunk.document_id == document_id]

    def save(self, directory: Path) -> None:
        """Écrit l'index sur le disque, en remplaçant le précédent."""
        directory.mkdir(parents=True, exist_ok=True)
        content = _ChunksFile(model=self.model, chunks=self.chunks)
        (directory / CHUNKS_FILE).write_text(content.model_dump_json(indent=2), encoding="utf-8")
        np.save(directory / VECTORS_FILE, self._vectors)

    @classmethod
    def load(cls, directory: Path, model: str) -> "VectorStore":
        """Recharge l'index, en refusant celui d'un autre modèle."""
        try:
            raw = (directory / CHUNKS_FILE).read_text(encoding="utf-8")
            vectors = np.load(directory / VECTORS_FILE)
            content = _ChunksFile.model_validate_json(raw)
        except FileNotFoundError as e:
            raise IndexNotFoundError("Index absent : lance d'abord « ingest »") from e
        except (ValidationError, ValueError, EOFError) as e:
            raise InvalidIndexError("Index illisible : relance « ingest »") from e
        # Les vecteurs de deux modèles ne sont pas comparables
        if content.model != model:
            raise InvalidIndexError(
                f"Index construit avec « {content.model} », modèle actuel « {model} » : "
                "relance « ingest »"
            )
        return cls(content.chunks, vectors, model)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Ramène chaque vecteur à une longueur de 1."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    # Un vecteur nul reste nul au lieu de provoquer une division par zéro
    return vectors / np.where(norms == 0, 1, norms)
