"""Chunking : découpe un document nettoyé en morceaux à indexer et à rechercher.

Troisième étape du pipeline, commune à toutes les sources : reçoit un `Document` dont le texte
contient des lignes `## INTERTITRE`, renvoie des `Chunk`. On suit les sections du document plutôt
qu'une taille fixe, pour ne pas couper une idée en deux.

Une section trop courte (une accroche d'une phrase, par exemple) est fusionnée avec la suivante,
ou avec la précédente en fin de document. Chaque chunk est préfixé de son titre et de sa section,
car un extrait n'a pas toujours de sens seul. `document_id` permet de retrouver le texte entier.
"""

from typing import NamedTuple

from rag.models import BLOCK_SEPARATOR, HEADING_PREFIX, Chunk, Document


class Section(NamedTuple):
    """Des paragraphes, sous un intertitre éventuel."""

    heading: str | None
    paragraphs: list[str]


def chunk_document(document: Document, min_words: int) -> list[Chunk]:
    """Découpe un document en chunks d'au moins `min_words` mots, si sa longueur le permet."""
    groups = _merge_short(_split_sections(document.text), min_words)
    return [_build_chunk(document, group, position) for position, group in enumerate(groups)]


def _split_sections(text: str) -> list[Section]:
    """Découpe le texte à chaque intertitre, sans les sections vides."""
    sections = [Section(None, [])]
    for block in filter(None, map(str.strip, text.split(BLOCK_SEPARATOR))):
        if block.startswith(HEADING_PREFIX):
            sections.append(Section(block.removeprefix(HEADING_PREFIX), []))
        else:
            sections[-1].paragraphs.append(block)
    return [section for section in sections if section.paragraphs]


def _merge_short(sections: list[Section], min_words: int) -> list[list[Section]]:
    """Regroupe les sections voisines jusqu'à atteindre `min_words`."""
    groups: list[list[Section]] = []
    pending: list[Section] = []
    for section in sections:
        pending.append(section)
        if _word_count(pending) >= min_words:
            groups.append(pending)
            pending = []
    if not pending:
        return groups
    # Le reste est trop court pour former un chunk, sauf s'il est seul
    if not groups:
        return [pending]
    groups[-1].extend(pending)
    return groups


def _word_count(sections: list[Section]) -> int:
    """Compte les mots, hors intertitres."""
    return sum(len(paragraph.split()) for section in sections for paragraph in section.paragraphs)


def _build_chunk(document: Document, group: list[Section], position: int) -> Chunk:
    """Construit le chunk d'un groupe de sections."""
    heading = next((section.heading for section in group if section.heading), None)
    context = f"{document.title} | {heading}" if heading else document.title
    return Chunk(
        id=f"{document.id}#{position}",
        document_id=document.id,
        text=f"[{context}]\n{_render(group, heading)}",
        section=heading,
        metadata={
            "title": document.title,
            # En texte : les métadonnées seront sauvegardées en JSON
            "date": document.date.isoformat() if document.date else None,
            "source": document.source,
        },
    )


def _render(group: list[Section], context_heading: str | None) -> str:
    """Assemble le texte du groupe, sans répéter l'intertitre déjà dans le préfixe."""
    blocks: list[str] = []
    for section in group:
        if section.heading and section.heading != context_heading:
            blocks.append(HEADING_PREFIX + section.heading)
        blocks.extend(section.paragraphs)
    return BLOCK_SEPARATOR.join(blocks)
