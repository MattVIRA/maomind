"""Tests de l'index vectoriel, avec de petits vecteurs écrits à la main."""

from pathlib import Path

import numpy as np
import pytest

from rag.errors import IndexNotFoundError, InvalidIndexError
from rag.models import Chunk
from rag.store import CHUNKS_FILE, VECTORS_FILE, VectorStore

MODEL = "modele-test"


@pytest.fixture
def store() -> VectorStore:
    """Trois chunks : à droite, en haut, et entre les deux."""
    chunks = [Chunk(id=name, document_id="doc", text=name) for name in ("right", "up", "between")]
    return VectorStore(chunks, np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32), MODEL)


def test_results_are_sorted(store: VectorStore) -> None:
    """Les résultats vont du plus proche au plus éloigné, avec leur score cosinus."""
    results = store.search(np.array([1, 0]), k=3)

    assert [chunk.id for chunk, _ in results] == ["right", "between", "up"]
    assert [score for _, score in results] == pytest.approx([1, 0.7071, 0], abs=1e-3)


def test_k_limits_results(store: VectorStore) -> None:
    """On ne renvoie jamais plus de `k` résultats, ni plus que l'index."""
    assert len(store.search(np.array([1, 0]), k=2)) == 2
    assert len(store.search(np.array([1, 0]), k=10)) == 3


def test_vector_length_does_not_matter(store: VectorStore) -> None:
    """Seule la direction compte."""
    short = store.search(np.array([1, 0]), k=3)
    long = store.search(np.array([50, 0]), k=3)

    assert [score for _, score in short] == pytest.approx([score for _, score in long])


def test_zero_vector_has_zero_score(store: VectorStore) -> None:
    """Un vecteur nul ne provoque pas de division par zéro."""
    assert [score for _, score in store.search(np.array([0, 0]), k=3)] == [0, 0, 0]


def test_wrong_query_size(store: VectorStore) -> None:
    """Une question d'une autre taille est une erreur claire."""
    with pytest.raises(InvalidIndexError, match="taille"):
        store.search(np.array([1, 0, 0]), k=1)


def test_one_vector_per_chunk_is_required() -> None:
    """Un décalage entre chunks et vecteurs est refusé."""
    with pytest.raises(InvalidIndexError, match="un vecteur par chunk"):
        VectorStore([], np.ones((1, 2)), MODEL)


def test_save_and_load(store: VectorStore, tmp_path: Path) -> None:
    """L'index rechargé donne les mêmes résultats."""
    store.save(tmp_path / "index")
    loaded = VectorStore.load(tmp_path / "index", MODEL)

    assert loaded.chunks == store.chunks
    before = store.search(np.array([1, 0]), k=3)
    after = loaded.search(np.array([1, 0]), k=3)
    assert [chunk for chunk, _ in after] == [chunk for chunk, _ in before]
    assert [score for _, score in after] == pytest.approx([score for _, score in before])


def test_missing_index(tmp_path: Path) -> None:
    """Sans index, l'erreur dit quoi faire."""
    with pytest.raises(IndexNotFoundError, match="ingest"):
        VectorStore.load(tmp_path, MODEL)


def test_other_model_is_refused(store: VectorStore, tmp_path: Path) -> None:
    """Un index d'un autre modèle est refusé."""
    store.save(tmp_path)
    with pytest.raises(InvalidIndexError, match="autre-modele"):
        VectorStore.load(tmp_path, "autre-modele")


@pytest.mark.parametrize("name", [CHUNKS_FILE, VECTORS_FILE])
@pytest.mark.parametrize("content", [b"", b"illisible"])
def test_corrupted_index(store: VectorStore, tmp_path: Path, name: str, content: bytes) -> None:
    """Un fichier abîmé devient une erreur métier."""
    store.save(tmp_path)
    (tmp_path / name).write_bytes(content)

    with pytest.raises(InvalidIndexError, match="illisible"):
        VectorStore.load(tmp_path, MODEL)
