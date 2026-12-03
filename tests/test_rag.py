"""Tests de `RAG.ask`, avec un index écrit à la main, de faux embeddings et un faux LLM."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from rag.config import Settings
from rag.errors import InvalidQuestionError
from rag.models import Chunk
from rag.pipeline import RAG
from rag.store import VectorStore


class FakeEmbedder:
    """Toute question pointe vers la droite."""

    model = "embed-test"

    def embed_query(self, question: str) -> np.ndarray:
        return np.array([1, 0], dtype=np.float32)


class FakeLLM:
    """Retient le prompt reçu."""

    model = "llm-test"
    prompt = ""

    def complete(self, system: str, user: str) -> str:
        self.prompt = user
        return "Une réponse."


def make_chunk(document_id: str, position: int) -> Chunk:
    """Construit un chunk."""
    return Chunk(
        id=f"{document_id}#{position}",
        document_id=document_id,
        text=f"texte {document_id}{position}",
        section=f"SECTION {position}",
        metadata={"title": document_id, "date": "2026-10-14"},
    )


@pytest.fixture
def llm() -> FakeLLM:
    """Faux LLM."""
    return FakeLLM()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Réglages : deux résultats, questions courtes, journal temporaire."""
    return Settings(
        _env_file=None,
        top_k=2,
        max_question_chars=20,
        query_log_path=tmp_path / "logs" / "queries.jsonl",
    )


@pytest.fixture
def rag(settings: Settings, llm: FakeLLM) -> RAG:
    """Index de trois mails ; B1 est le plus proche de la question, puis A0."""
    chunks = [make_chunk(d, p) for d, p in (("A", 0), ("B", 0), ("B", 1), ("C", 0))]
    vectors = np.array([[1, 1], [0, 1], [1, 0], [-1, 0]], dtype=np.float32)
    return RAG(settings, VectorStore(chunks, vectors, "embed-test"), FakeEmbedder(), llm)


def test_answer_has_sources(rag: RAG) -> None:
    """La réponse renvoie les extraits trouvés, du meilleur au moins bon."""
    answer = rag.ask("Pourquoi ?")

    assert answer.answer == "Une réponse."
    assert [(s.title, s.section) for s in answer.sources] == [
        ("B", "SECTION 1"),
        ("A", "SECTION 0"),
    ]
    assert answer.sources[0].score == pytest.approx(1)


def test_llm_receives_whole_mails(rag: RAG, llm: FakeLLM) -> None:
    """Le LLM reçoit les mails entiers, dans l'ordre du texte, sans ceux non trouvés."""
    rag.ask("Pourquoi ?")

    positions = [llm.prompt.index(text) for text in ("texte B0", "texte B1", "texte A0")]
    assert positions == sorted(positions)
    assert "texte C0" not in llm.prompt


def test_mail_found_twice_is_sent_once(settings: Settings, llm: FakeLLM) -> None:
    """Deux extraits du même mail ne le répètent pas."""
    chunks = [make_chunk("A", 0), make_chunk("A", 1)]
    store = VectorStore(chunks, np.ones((2, 2), dtype=np.float32), "embed-test")

    RAG(settings, store, FakeEmbedder(), llm).ask("Pourquoi ?")

    assert llm.prompt.count("texte A0") == 1


@pytest.mark.parametrize("question", ["", "   ", "x" * 21])
def test_invalid_question(rag: RAG, question: str) -> None:
    """Une question vide ou trop longue est refusée."""
    with pytest.raises(InvalidQuestionError):
        rag.ask(question)


def test_queries_are_logged(rag: RAG, settings: Settings) -> None:
    """Chaque question ajoute une ligne au journal."""
    rag.ask("Première ?")
    rag.ask("Seconde ?")

    lines = settings.query_log_path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["question"] for r in records] == ["Première ?", "Seconde ?"]
    assert [hit["chunk_id"] for hit in records[0]["hits"]] == ["B#1", "A#0"]
    assert (records[0]["llm_model"], records[0]["embed_model"]) == ("llm-test", "embed-test")


def test_log_failure_keeps_the_answer(
    rag: RAG, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Un journal inaccessible ne fait pas perdre la réponse."""
    settings.query_log_path.mkdir(parents=True)  # un dossier à la place du fichier

    with caplog.at_level(logging.WARNING):
        assert rag.ask("Pourquoi ?").answer == "Une réponse."

    assert "non journalisée" in caplog.text
