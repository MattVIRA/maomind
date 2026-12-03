"""Tests du nettoyage de la newsletter Strob Studio.

Le HTML est fabriqué à la main, sur le modèle des vrais mails (qui ne sont pas dans git).
"""

import pytest

from rag.cleaning.strob import clean_strob
from rag.errors import CleaningError
from rag.models import Document

ADVICE = "Écoute toujours ton mix en mono."
MIN_WORDS = 3


def heading(text: str) -> str:
    """Construit une ligne en gras."""
    return f"<strong>{text}</strong>"


def make_document(*lines: str, start: str = "Hello,", end: str = "Igor") -> Document:
    """Construit un mail dont le corps contient les lignes données."""
    html = "".join(f"<p>{line}</p>" for line in (start, *lines, end, "PS : réponds-moi."))
    return Document(id="<abc@example.com>", source="test", title="Un titre", text=html)


def clean_text(*lines: str) -> str:
    """Nettoie un mail et renvoie son texte."""
    document = clean_strob(make_document(*lines), MIN_WORDS)
    assert document is not None
    return document.text


def test_keeps_headings_and_paragraphs() -> None:
    """Les intertitres sont marqués, les paragraphes conservés dans l'ordre."""
    text = clean_text("Une introduction.", heading("LE PIÈGE :"), ADVICE)

    assert text == f"Une introduction.\n\n## LE PIÈGE :\n\n{ADVICE}"


@pytest.mark.parametrize(
    "line",
    [
        heading("1. Le temps."),  # gras sans majuscules
        "LE PIÈGE EST ICI",  # majuscules sans gras
        f"{heading('LE PIÈGE')} EST ICI",  # gras partiel
        heading("1 + 1 = 2"),  # aucune lettre
    ],
)
def test_not_a_heading(line: str) -> None:
    """Il faut du gras sur toute la ligne et des majuscules."""
    assert "##" not in clean_text(line, ADVICE)


def test_heading_split_in_several_tags() -> None:
    """Un intertitre réparti sur plusieurs balises est reconnu."""
    assert "## LE PIÈGE :" in clean_text("<strong>LE</strong> <strong>PIÈGE :</strong>", ADVICE)


def test_spaces_are_normalized() -> None:
    """Les espaces insécables et les retours à la ligne deviennent des espaces simples."""
    assert clean_text("Écoute\xa0ton   mix\nen mono.") == "Écoute ton mix en mono."


def test_text_outside_body_is_removed() -> None:
    """La salutation, la signature et la suite disparaissent."""
    assert clean_text("", ADVICE) == ADVICE


def test_promo_cuts_inside_a_section() -> None:
    """Tout ce qui suit la première ligne de promo disparaît."""
    text = clean_text(heading("LE PIÈGE :"), ADVICE, "C'est 99 € ce soir.", "À demain.")

    assert text == f"## LE PIÈGE :\n\n{ADVICE}"


def test_promo_heading_cuts() -> None:
    """Un intertitre promo coupe aussi."""
    assert clean_text(ADVICE, heading("CETTE FORMATION :"), "Elle est complète.") == ADVICE


def test_heading_left_empty_is_removed() -> None:
    """Un intertitre dont toutes les lignes sont coupées disparaît."""
    assert clean_text(ADVICE, heading("CE WEEK-END :"), "Mon pack est là.") == ADVICE


@pytest.mark.parametrize(
    "line",
    [
        "Toutes mes informations sont là.",  # mot qui contient un signal
        "Un packaging soigné.",
        "Je ne l'ai pas appris dans une formation.",  # sens courant, pas une offre
    ],
)
def test_similar_words_do_not_cut(line: str) -> None:
    """Un mot proche d'un signal promo ne coupe pas."""
    assert clean_text(line, ADVICE) == f"{line}\n\n{ADVICE}"


def test_promo_only_mail_is_none() -> None:
    """Un mail entièrement promotionnel ne donne aucun document."""
    assert clean_strob(make_document("Black Friday !", ADVICE), MIN_WORDS) is None


def test_min_words_ignores_headings() -> None:
    """Le seuil est inclusif et ne compte pas les intertitres."""
    document = make_document(heading("UN LONG INTERTITRE"), "Deux mots")

    assert clean_strob(document, 2) is not None
    assert clean_strob(document, 3) is None


@pytest.mark.parametrize("missing", ["start", "end"])
def test_missing_boundary(missing: str) -> None:
    """Sans salutation ou signature, la forme du mail est inconnue."""
    with pytest.raises(CleaningError, match="Un titre"):
        clean_strob(make_document(ADVICE, **{missing: "Autre"}), MIN_WORDS)


def test_original_document_is_unchanged() -> None:
    """Seul le texte de la copie change."""
    document = make_document(ADVICE)
    original = document.model_copy()

    cleaned = clean_strob(document, MIN_WORDS)

    assert document == original
    assert cleaned == original.model_copy(update={"text": ADVICE})
