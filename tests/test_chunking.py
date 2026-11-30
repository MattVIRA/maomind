"""Tests du chunking : découpage par section, fusion des sections courtes, métadonnées."""

import datetime as dt
import json

from rag.chunking import chunk_document
from rag.models import Chunk, Document

MIN_WORDS = 4
LONG = "Écoute ton mix en mono."  # 5 mots
OTHER = "Baisse le volume pour comparer."  # 5 mots
SHORT = "Une accroche."  # 2 mots


def make_document(*blocks: str, date: dt.date | None = dt.date(2026, 10, 14)) -> Document:
    """Construit un document nettoyé."""
    return Document(
        id="<abc@example.com>",
        source="test",
        title="Un titre",
        date=date,
        text="\n\n".join(blocks),
    )


def chunk(*blocks: str) -> list[Chunk]:
    """Découpe un document fait des blocs donnés."""
    return chunk_document(make_document(*blocks), MIN_WORDS)


def test_one_chunk_per_section() -> None:
    """Chaque section assez longue donne un chunk, dans l'ordre, préfixé de son contexte."""
    chunks = chunk("## UN", LONG, "## DEUX", OTHER)

    assert [c.text for c in chunks] == [f"[Un titre | UN]\n{LONG}", f"[Un titre | DEUX]\n{OTHER}"]
    assert [c.section for c in chunks] == ["UN", "DEUX"]


def test_paragraphs_of_a_section_stay_together() -> None:
    """Les paragraphes d'une même section ne sont pas séparés."""
    chunks = chunk("## UN", LONG, OTHER)

    assert [c.text for c in chunks] == [f"[Un titre | UN]\n{LONG}\n\n{OTHER}"]


def test_section_without_heading() -> None:
    """Sans intertitre, le préfixe ne contient que le titre."""
    (only,) = chunk(LONG)

    assert only.section is None
    assert only.text == f"[Un titre]\n{LONG}"


def test_short_intro_joins_next_section() -> None:
    """Une introduction courte rejoint la section suivante et prend son titre."""
    (only,) = chunk(SHORT, "## UN", LONG)

    assert only.section == "UN"
    assert only.text == f"[Un titre | UN]\n{SHORT}\n\n{LONG}"


def test_short_middle_section_joins_next_section() -> None:
    """Une section courte rejoint la suivante, dont l'intertitre reste dans le texte."""
    chunks = chunk("## UN", LONG, "## DEUX", SHORT, "## TROIS", OTHER)

    assert [c.section for c in chunks] == ["UN", "DEUX"]
    assert chunks[1].text == f"[Un titre | DEUX]\n{SHORT}\n\n## TROIS\n\n{OTHER}"


def test_short_ending_joins_previous_section() -> None:
    """Une fin courte rejoint le chunk précédent, son intertitre reste dans le texte."""
    (only,) = chunk("## UN", LONG, "## FIN", SHORT)

    assert only.section == "UN"
    assert only.text == f"[Un titre | UN]\n{LONG}\n\n## FIN\n\n{SHORT}"


def test_min_words_is_inclusive() -> None:
    """Une section de pile `min_words` mots n'est pas fusionnée."""
    document = make_document("## UN", LONG, "## DEUX", OTHER)

    assert len(chunk_document(document, 5)) == 2
    assert len(chunk_document(document, 6)) == 1


def test_headings_do_not_count_as_words() -> None:
    """Un long intertitre ne sauve pas une section courte."""
    assert len(chunk("## UN TRÈS LONG INTERTITRE", SHORT, "## DEUX", LONG)) == 1


def test_short_document_gives_one_chunk() -> None:
    """Un document trop court n'est pas perdu."""
    assert len(chunk("## UN", SHORT)) == 1


def test_empty_text_gives_no_chunk() -> None:
    """Sans contenu, aucun chunk."""
    assert chunk("") == []
    assert chunk("## UN") == []


def test_ids_are_unique_and_stable() -> None:
    """Deux découpages identiques donnent les mêmes identifiants, tous distincts."""
    first = chunk("## UN", LONG, "## DEUX", OTHER)
    second = chunk("## UN", LONG, "## DEUX", OTHER)

    assert [c.id for c in first] == ["<abc@example.com>#0", "<abc@example.com>#1"]
    assert first == second
    assert {c.document_id for c in first} == {"<abc@example.com>"}


def test_source_keeps_title_date_and_section() -> None:
    """La référence citée est complète, même après un passage en JSON."""
    (only,) = chunk("## UN", LONG)

    source = Chunk.model_validate(json.loads(json.dumps(only.model_dump()))).to_source(0.5)

    assert source.title == "Un titre"
    assert source.date == dt.date(2026, 10, 14)
    assert source.section == "UN"


def test_source_without_date() -> None:
    """La date reste facultative."""
    (only,) = chunk_document(make_document(LONG, date=None), MIN_WORDS)

    assert only.to_source().date is None
