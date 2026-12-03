"""Tests de l'ingestion complète, avec des mails fabriqués et de faux embeddings."""

import logging
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import pytest

from rag.config import Settings
from rag.errors import LoaderError
from rag.pipeline import ingest
from rag.store import VectorStore

ADVICE = "Écoute toujours ton mix en mono."


class FakeEmbedder:
    """Donne un vecteur constant à chaque texte."""

    model = "modele-test"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Réglages de test, index dans un dossier temporaire."""
    return Settings(
        _env_file=None, index_path=tmp_path / "index", min_clean_words=3, min_chunk_words=3
    )


@pytest.fixture
def mails(tmp_path: Path) -> Path:
    """Dossier de mails."""
    directory = tmp_path / "mails"
    directory.mkdir()
    return directory


def write_mail(directory: Path, name: str, *lines: str, signature: str = "Igor") -> None:
    """Écrit un mail ; `name` sert de fichier, d'identifiant et d'objet."""
    message = EmailMessage()
    message["Message-ID"] = f"<{name.split('-')[0]}@example.com>"
    message["Subject"] = name
    html = "".join(f"<p>{line}</p>" for line in ("Hello,", *lines, signature))
    message.set_content(html, subtype="html")
    (directory / f"{name}.eml").write_bytes(message.as_bytes())


def test_ingest_builds_a_loadable_index(mails: Path, settings: Settings) -> None:
    """Les mails utiles sont indexés, la promo est écartée."""
    write_mail(mails, "conseil", ADVICE)
    write_mail(mails, "promo", "Plus que 99 €", ADVICE)

    report = ingest(mails, settings, FakeEmbedder())

    assert (report.loaded, report.indexed, report.chunks) == (2, 1, 1)
    chunks = VectorStore.load(settings.index_path, FakeEmbedder.model).chunks
    assert [chunk.text for chunk in chunks] == [f"[conseil]\n{ADVICE}"]


def test_ingest_twice_gives_the_same_index(mails: Path, settings: Settings) -> None:
    """Relancer l'ingestion ne crée pas de doublons."""
    write_mail(mails, "conseil", ADVICE)

    assert ingest(mails, settings, FakeEmbedder()) == ingest(mails, settings, FakeEmbedder())
    assert len(VectorStore.load(settings.index_path, FakeEmbedder.model).chunks) == 1


def test_same_mail_exported_twice(mails: Path, settings: Settings) -> None:
    """Deux fichiers de même Message-ID comptent pour un mail."""
    write_mail(mails, "conseil", ADVICE)
    write_mail(mails, "conseil-copie", ADVICE)

    assert ingest(mails, settings, FakeEmbedder()).loaded == 1


def test_unexpected_mail_is_skipped(
    mails: Path, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Un mail à la forme inattendue est loggé et n'arrête pas les autres."""
    write_mail(mails, "conseil", ADVICE)
    write_mail(mails, "etrange", ADVICE, signature="Autre")

    with caplog.at_level(logging.WARNING):
        report = ingest(mails, settings, FakeEmbedder())

    assert report.indexed == 1
    assert "etrange" in caplog.text


def test_suspicious_cut_is_logged(
    mails: Path, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Un mail dont presque tout est coupé est signalé, les autres non."""
    write_mail(mails, "conseil", ADVICE)
    write_mail(mails, "coupe", ADVICE, "C'est 99 €", *[ADVICE] * 8)

    with caplog.at_level(logging.WARNING):
        ingest(mails, settings, FakeEmbedder())

    assert [r.getMessage() for r in caplog.records] == [
        "Coupe à vérifier : « coupe » (1 lignes gardées sur 10)"
    ]


def test_empty_directory_keeps_the_previous_index(
    mails: Path, settings: Settings, tmp_path: Path
) -> None:
    """Un dossier vide est une erreur et ne détruit pas l'index existant."""
    write_mail(mails, "conseil", ADVICE)
    ingest(mails, settings, FakeEmbedder())
    empty = tmp_path / "vide"
    empty.mkdir()

    with pytest.raises(LoaderError, match="Aucun contenu"):
        ingest(empty, settings, FakeEmbedder())

    assert len(VectorStore.load(settings.index_path, FakeEmbedder.model).chunks) == 1
