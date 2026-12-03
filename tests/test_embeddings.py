"""Tests des embeddings, avec un faux client : Ollama n'est pas nécessaire."""

from types import SimpleNamespace

import numpy as np
import pytest
from openai import OpenAIError

from rag.config import Settings
from rag.embeddings import Embedder
from rag.errors import EmbeddingError


class FakeClient:
    """Imite `client.embeddings.create` : le vecteur d'un texte contient sa longueur."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.embeddings = self

    def create(self, model: str, input: list[str]) -> SimpleNamespace:
        self.calls.append(input)
        data = [SimpleNamespace(index=i, embedding=[len(t), 1.0]) for i, t in enumerate(input)]
        return SimpleNamespace(data=data[::-1])  # ordre inversé : l'index fait foi


@pytest.fixture
def client() -> FakeClient:
    """Faux client."""
    return FakeClient()


@pytest.fixture
def embedder(client: FakeClient) -> Embedder:
    """Embedder branché sur le faux client."""
    settings = Settings(
        _env_file=None, embed_document_prefix="d:", embed_query_prefix="q:", embed_batch_size=2
    )
    embedder = Embedder(settings)
    embedder._client = client
    return embedder


def test_documents_are_batched_in_order(embedder: Embedder, client: FakeClient) -> None:
    """Les textes sont préfixés, envoyés par lots, et les vecteurs gardent l'ordre."""
    vectors = embedder.embed_documents(["a", "bb", "ccc"])

    assert client.calls == [["d:a", "d:bb"], ["d:ccc"]]
    assert vectors.tolist() == [[3, 1], [4, 1], [5, 1]]
    assert vectors.dtype == np.float32


def test_query_uses_its_own_prefix(embedder: Embedder, client: FakeClient) -> None:
    """La question a son préfixe et donne un seul vecteur."""
    assert embedder.embed_query("abc").shape == (2,)
    assert client.calls == [["q:abc"]]


def test_api_failure(
    embedder: Embedder, client: FakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Une panne devient une erreur métier."""

    def fail(**_: object) -> None:
        raise OpenAIError("panne")

    monkeypatch.setattr(client, "create", fail)
    with pytest.raises(EmbeddingError, match="Ollama"):
        embedder.embed_query("abc")


def test_missing_vector(
    embedder: Embedder, client: FakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Une réponse incomplète est une erreur, pas un décalage silencieux."""
    monkeypatch.setattr(client, "create", lambda **_: SimpleNamespace(data=[]))
    with pytest.raises(EmbeddingError, match="0 vecteurs"):
        embedder.embed_documents(["abc"])
