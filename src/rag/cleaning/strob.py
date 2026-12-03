"""Nettoyage de la newsletter Strob Studio : garde les conseils, retire la promo.

Deuxième étape du pipeline : reçoit un `Document` dont le texte est le HTML brut du loader `.eml`,
renvoie un `Document` au texte propre, ou None si le mail n'est que de la promo. Le texte produit
est découpé en lignes `## INTERTITRE` et en paragraphes, pour que le chunking retrouve les sections.

Les règles s'appuient sur la forme constante de ces mails :
- une ligne de texte = un `<p>` ;
- le contenu se trouve entre « Hello, » et la signature « Igor » ;
- un intertitre est entièrement en gras et en majuscules ;
- après la première ligne de promo, le reste du mail est de la promo.

Dépend de BeautifulSoup. Une forme inattendue lève `CleaningError`.
"""

import logging
import re
from typing import NamedTuple

from bs4 import BeautifulSoup, Tag

from rag.errors import CleaningError
from rag.models import BLOCK_SEPARATOR, HEADING_PREFIX, Document

logger = logging.getLogger(__name__)

GREETING = "Hello,"
SIGNATURE = "Igor"
# Pas 100 % : un intertitre peut contenir un mot en minuscules (« dB », « k-weighting »…)
HEADING_MIN_UPPERCASE_RATIO = 0.8
# En dessous, la coupe est suspecte : un signal promo a pu tomber dans un vrai conseil
LOW_KEPT_RATIO = 0.25

# Expressions propres à la promo : un mot trop courant couperait un vrai conseil
PROMO_PATTERN = re.compile(
    r"€|\b(?:mes|cette) formations?\b|\bascension pro\b|\bblack friday\b|\bcode promo\b"
    r"|\b23h59\b|\bpack\b|\bmon accompagnement\b|\boffre de lancement\b|\bloudness secrets\b"
    r"|\bmastering in the box\b|\bmixage ultimate\b|\bmid side secrets\b",
    re.IGNORECASE,
)


class Paragraph(NamedTuple):
    """Une ligne de texte du mail."""

    text: str
    is_heading: bool


class Section(NamedTuple):
    """Des lignes de texte, sous un intertitre éventuel."""

    heading: str | None
    lines: list[str]


def clean_strob(document: Document, min_words: int) -> Document | None:
    """Renvoie le document nettoyé, ou None s'il reste moins de `min_words` mots."""
    paragraphs = _body(_paragraphs(document.text), document.title)
    kept = _before_promo(paragraphs)
    if len(kept) < LOW_KEPT_RATIO * len(paragraphs):
        logger.warning(
            "Coupe à vérifier : « %s » (%d lignes gardées sur %d)",
            document.title,
            len(kept),
            len(paragraphs),
        )
    sections = _sections(kept)
    if _word_count(sections) < min_words:
        return None
    return document.model_copy(update={"text": _render(sections)})


def _paragraphs(html: str) -> list[Paragraph]:
    """Extrait les lignes non vides du HTML."""
    paragraphs = []
    for tag in BeautifulSoup(html, "html.parser").find_all("p"):
        if text := _normalize(tag.get_text()):
            paragraphs.append(Paragraph(text, _is_heading(tag, text)))
    return paragraphs


def _normalize(text: str) -> str:
    """Réduit tout espace (insécable compris) à un espace simple."""
    return " ".join(text.split())


def _is_heading(tag: Tag, text: str) -> bool:
    """Indique si la ligne est un intertitre : entièrement en gras et en majuscules."""
    bold = "".join(strong.get_text() for strong in tag.find_all("strong"))
    # Sans les espaces : ceux placés entre deux balises ne sont pas en gras
    if "".join(bold.split()) != "".join(text.split()):
        return False
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    return sum(char.isupper() for char in letters) / len(letters) > HEADING_MIN_UPPERCASE_RATIO


def _body(paragraphs: list[Paragraph], title: str) -> list[Paragraph]:
    """Garde les lignes entre la salutation et la signature."""
    texts = [paragraph.text for paragraph in paragraphs]
    try:
        start = texts.index(GREETING) + 1
        end = texts.index(SIGNATURE, start)
    except ValueError as e:
        raise CleaningError(f"« {title} » : « {GREETING} » ou « {SIGNATURE} » introuvable") from e
    return paragraphs[start:end]


def _before_promo(paragraphs: list[Paragraph]) -> list[Paragraph]:
    """Garde les lignes qui précèdent la première ligne de promo."""
    for i, paragraph in enumerate(paragraphs):
        if PROMO_PATTERN.search(paragraph.text):
            return paragraphs[:i]
    return paragraphs


def _sections(paragraphs: list[Paragraph]) -> list[Section]:
    """Groupe les lignes par intertitre, sans les intertitres restés vides."""
    sections = [Section(None, [])]
    for paragraph in paragraphs:
        if paragraph.is_heading:
            sections.append(Section(paragraph.text, []))
        else:
            sections[-1].lines.append(paragraph.text)
    return [section for section in sections if section.lines]


def _word_count(sections: list[Section]) -> int:
    """Compte les mots, hors intertitres."""
    return sum(len(line.split()) for section in sections for line in section.lines)


def _render(sections: list[Section]) -> str:
    """Assemble les sections en texte."""
    blocks = []
    for section in sections:
        if section.heading:
            blocks.append(HEADING_PREFIX + section.heading)
        blocks.extend(section.lines)
    return BLOCK_SEPARATOR.join(blocks)
