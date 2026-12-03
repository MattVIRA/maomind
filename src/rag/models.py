"""Modèles de données partagés par tout le pipeline.

- `Document` : format commun produit par chaque loader, quelle que soit la source
  (newsletter, Reddit, PDF…). Le reste du pipeline ne connaît que ce format.
- `Chunk` : un morceau de document, l'unité qui est indexée et recherchée.
- `Source` : la référence citée dans une réponse (titre, date, section, score).
- `Answer` : la réponse finale du RAG avec ses sources. Sert aussi de schéma JSON pour l'API.
"""

import datetime as dt  # alias : évite le conflit entre le champ `date` et le type `date`

from pydantic import BaseModel, Field

# Marque les intertitres dans le texte nettoyé : le nettoyage l'écrit, le chunking le lit
HEADING_PREFIX = "## "
BLOCK_SEPARATOR = "\n\n"


class Document(BaseModel):
    """Un document source, avant découpage."""

    id: str  # Message-ID, id du post Reddit, chemin du fichier…
    source: str  # "newsletter_strob", "reddit", "formation"…
    title: str
    date: dt.date | None = None
    url: str | None = None
    text: str
    metadata: dict = Field(default_factory=dict)  # champs propres à la source


class Chunk(BaseModel):
    """Un morceau de document, indexé et recherché."""

    id: str
    document_id: str
    text: str
    section: str | None = None  # intertitre d'origine, si présent
    metadata: dict = Field(default_factory=dict)

    def to_source(self, score: float | None = None) -> "Source":
        """Construit la référence à citer pour ce chunk."""
        return Source(
            document_id=self.document_id,
            title=self.metadata.get("title", ""),
            date=self.metadata.get("date"),
            section=self.section,
            score=score,
        )


class Source(BaseModel):
    """Référence citée dans une réponse."""

    document_id: str
    title: str
    date: dt.date | None = None
    section: str | None = None
    score: float | None = None


class Answer(BaseModel):
    """Réponse du RAG avec les sources utilisées."""

    answer: str
    sources: list[Source] = Field(default_factory=list)
