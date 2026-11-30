"""Tests des modèles de données et de la configuration (vérifient que le squelette tient debout)."""

from datetime import date

from rag.config import Settings
from rag.models import Chunk, Document


def test_document_parses_date():
    """Une date ISO en texte devient un objet date."""
    doc = Document(id="1", source="newsletter_strob", title="T", date="2026-10-14", text="x")
    assert doc.date == date(2026, 10, 14)


def test_chunk_to_source():
    """Un chunk produit une source citable avec titre, date et score."""
    chunk = Chunk(
        id="1#0",
        document_id="1",
        text="x",
        section="PANNING :",
        metadata={"title": "Sonner large", "date": "2026-10-14"},
    )
    src = chunk.to_source(score=0.8)
    assert src.title == "Sonner large"
    assert src.date == date(2026, 10, 14)
    assert src.score == 0.8


def test_settings_hide_api_key():
    """La clé API n'apparaît pas quand on affiche la config."""
    settings = Settings(llm_api_key="secret-123", embed_api_key="secret-456")
    assert "secret-123" not in repr(settings)
    assert "secret-456" not in repr(settings)


def test_llm_url_does_not_change_embed_url(monkeypatch):
    """Basculer le LLM ne déplace pas les embeddings."""
    monkeypatch.delenv("EMBED_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.test/v1")
    settings = Settings(_env_file=None)
    assert settings.llm_base_url == "https://llm.test/v1"
    assert settings.embed_base_url == "http://localhost:11434/v1"
