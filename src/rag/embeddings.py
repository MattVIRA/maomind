"""Embeddings : transforme des textes en vecteurs qui représentent leur sens.

Quatrième étape du pipeline, utilisée à l'ingestion (chunks) et à la recherche (question).
Passe par une API compatible OpenAI (Ollama par défaut), toujours avec le modèle de `Settings`.

Certains modèles attendent un préfixe différent pour un document et pour une question :
d'où deux méthodes distinctes. Toute panne de l'API lève `EmbeddingError`.
"""

import numpy as np
from openai import OpenAI, OpenAIError

from rag.config import Settings
from rag.errors import EmbeddingError


class Embedder:
    """Client du modèle d'embeddings."""

    def __init__(self, settings: Settings) -> None:
        self.model = settings.embed_model
        self._document_prefix = settings.embed_document_prefix
        self._query_prefix = settings.embed_query_prefix
        self._batch_size = settings.embed_batch_size
        self._client = OpenAI(base_url=settings.embed_base_url, api_key=settings.embed_api_key)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Renvoie une matrice : un vecteur par texte, dans le même ordre."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed([self._document_prefix + text for text in batch]))
        return np.array(vectors, dtype=np.float32)

    def embed_query(self, question: str) -> np.ndarray:
        """Renvoie le vecteur d'une question."""
        return np.array(self._embed([self._query_prefix + question])[0], dtype=np.float32)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Appelle l'API pour un lot de textes."""
        try:
            response = self._client.embeddings.create(model=self.model, input=texts)
        except OpenAIError as e:
            raise EmbeddingError(
                f"Le modèle d'embeddings « {self.model} » ne répond pas (Ollama est-il lancé ?)"
            ) from e
        if len(response.data) != len(texts):
            raise EmbeddingError(f"{len(response.data)} vecteurs reçus pour {len(texts)} textes")
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
