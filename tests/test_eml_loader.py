"""Tests du loader `.eml`.

Les mails sont fabriqués à la volée dans un dossier temporaire : les vrais mails contiennent
des données personnelles et ne sont pas dans git.
"""

import datetime as dt
import logging
from email.message import EmailMessage
from pathlib import Path

import pytest

from rag.errors import LoaderError
from rag.loaders.eml import load_eml, load_eml_dir

SOURCE = "newsletter_test"
HTML = "<p>Hello,</p><p><strong>LE PIÈGE :</strong></p><p>Écoute en mono.</p>"


def make_message() -> EmailMessage:
    """Construit un mail HTML valide."""
    message = EmailMessage()
    message["Message-ID"] = "<abc@example.com>"
    message["Subject"] = "Une vérité sur la stéréo"
    message["Date"] = "Wed, 14 Oct 2026 16:01:47 +0000"
    message["From"] = "sender@example.com"
    message["To"] = "recipient@example.com"
    message.set_content(HTML, subtype="html", cte="quoted-printable")
    return message


def write_eml(directory: Path, message: EmailMessage, name: str = "mail.eml") -> Path:
    """Écrit un mail sur le disque et renvoie son chemin."""
    path = directory / name
    path.write_bytes(message.as_bytes())
    return path


def test_load_valid_eml(tmp_path: Path) -> None:
    """Tous les champs sont remplis, accents compris, et le HTML est conservé."""
    document = load_eml(write_eml(tmp_path, make_message()), SOURCE)

    assert document.id == "<abc@example.com>"
    assert document.source == SOURCE
    assert document.title == "Une vérité sur la stéréo"
    assert document.date == dt.date(2026, 10, 14)
    assert document.text.strip() == HTML


def test_html_is_preferred_over_plain_text(tmp_path: Path) -> None:
    """Un mail texte + HTML donne le HTML."""
    message = make_message()
    message.set_content("Version texte")
    message.add_alternative(HTML, subtype="html")

    assert load_eml(write_eml(tmp_path, message), SOURCE).text.strip() == HTML


def test_personal_headers_are_not_kept(tmp_path: Path) -> None:
    """Les adresses de l'expéditeur et du destinataire ne sont pas conservées."""
    document = load_eml(write_eml(tmp_path, make_message()), SOURCE)

    dumped = document.model_dump_json()
    assert "sender@example.com" not in dumped
    assert "recipient@example.com" not in dumped


@pytest.mark.parametrize("header", ["Message-ID", "Subject"])
def test_missing_required_header(tmp_path: Path, header: str) -> None:
    """Un en-tête obligatoire absent est une erreur."""
    message = make_message()
    del message[header]

    with pytest.raises(LoaderError, match=header):
        load_eml(write_eml(tmp_path, message), SOURCE)


def test_missing_date_is_allowed(tmp_path: Path) -> None:
    """La date est facultative."""
    message = make_message()
    del message["Date"]

    assert load_eml(write_eml(tmp_path, message), SOURCE).date is None


def test_unreadable_date_is_none(tmp_path: Path) -> None:
    """Une date illisible ne fait pas échouer le chargement."""
    path = write_eml(tmp_path, make_message())
    path.write_bytes(path.read_bytes().replace(b"Wed, 14 Oct 2026 16:01:47 +0000", b"hier"))

    assert load_eml(path, SOURCE).date is None


def test_missing_html_body(tmp_path: Path) -> None:
    """Un mail sans HTML est une erreur."""
    message = make_message()
    message.set_content("Texte seul")

    with pytest.raises(LoaderError, match="HTML absent"):
        load_eml(write_eml(tmp_path, message), SOURCE)


def test_empty_html_body(tmp_path: Path) -> None:
    """Un corps HTML vide est une erreur."""
    message = make_message()
    message.set_content("", subtype="html")

    with pytest.raises(LoaderError, match="HTML vide"):
        load_eml(write_eml(tmp_path, message), SOURCE)


def test_unknown_charset(tmp_path: Path) -> None:
    """Un encodage inconnu devient une erreur métier."""
    path = write_eml(tmp_path, make_message())
    path.write_bytes(path.read_bytes().replace(b"utf-8", b"inconnu-42"))

    with pytest.raises(LoaderError, match="encodage"):
        load_eml(path, SOURCE)


def test_missing_file(tmp_path: Path) -> None:
    """Un fichier illisible devient une erreur métier."""
    with pytest.raises(LoaderError, match="lecture impossible"):
        load_eml(tmp_path / "absent.eml", SOURCE)


def test_load_dir_skips_invalid_files(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Un fichier invalide est loggé et ignoré, les autres extensions aussi sont ignorées."""
    write_eml(tmp_path, make_message(), "bon.eml")
    (tmp_path / "mauvais.eml").write_bytes(b"pas un mail")
    (tmp_path / "notes.txt").write_text("rien à voir")

    with caplog.at_level(logging.WARNING):
        documents = load_eml_dir(tmp_path, SOURCE)

    assert [d.id for d in documents] == ["<abc@example.com>"]
    assert "mauvais.eml" in caplog.text


def test_load_missing_dir(tmp_path: Path) -> None:
    """Un dossier introuvable est une erreur, pas une liste vide."""
    with pytest.raises(LoaderError, match="Dossier introuvable"):
        load_eml_dir(tmp_path / "absent", SOURCE)
