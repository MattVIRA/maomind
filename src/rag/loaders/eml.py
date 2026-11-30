"""Loader de fichiers `.eml` : un mail brut en entrée, un `Document` en sortie.

Première étape du pipeline. Il lit les en-têtes utiles (identifiant, objet, date) et le corps
HTML décodé, sans le nettoyer : les balises (`<strong>`…) servent ensuite au module `cleaning`
pour repérer les sections. L'expéditeur et le destinataire ne sont pas conservés.

N'utilise que la librairie standard (`email`). Un fichier inexploitable lève `LoaderError` ;
au niveau d'un dossier, il est loggé et ignoré pour ne pas bloquer tout le lot.
"""

import datetime as dt
import logging
from email import message_from_bytes, policy
from email.message import EmailMessage
from pathlib import Path

from rag.errors import LoaderError
from rag.models import Document

logger = logging.getLogger(__name__)


def load_eml(path: Path, source: str) -> Document:
    """Lit un fichier .eml et le convertit en Document."""
    message = _read_message(path)
    return Document(
        id=_required_header(message, "Message-ID", path),
        source=source,
        title=_required_header(message, "Subject", path),
        date=_sent_date(message),
        text=_html_body(message, path),
    )


def load_eml_dir(directory: Path, source: str) -> list[Document]:
    """Charge tous les .eml d'un dossier, en ignorant les fichiers invalides."""
    # Sans ce contrôle, un chemin erroné donnerait une liste vide sans explication
    if not directory.is_dir():
        raise LoaderError(f"Dossier introuvable : {directory}")

    documents = []
    for path in sorted(directory.glob("*.eml")):
        try:
            documents.append(load_eml(path, source))
        except LoaderError as e:
            logger.warning("Mail ignoré : %s", e)
    return documents


def _read_message(path: Path) -> EmailMessage:
    """Lit et parse le fichier."""
    try:
        # En octets : l'encodage du texte est déclaré dans le mail lui-même
        raw = path.read_bytes()
    except OSError as e:
        raise LoaderError(f"{path.name} : lecture impossible") from e
    # policy.default : API moderne, qui décode les en-têtes (accents)
    return message_from_bytes(raw, policy=policy.default)


def _required_header(message: EmailMessage, name: str, path: Path) -> str:
    """Renvoie un en-tête obligatoire, non vide."""
    # Le parseur accepte n'importe quel contenu : c'est ici qu'on rejette un faux mail
    value = str(message.get(name, "")).strip()
    if not value:
        raise LoaderError(f"{path.name} : en-tête {name} absent")
    return value


def _sent_date(message: EmailMessage) -> dt.date | None:
    """Renvoie la date d'envoi, ou None si elle est absente ou illisible."""
    header = message["Date"]
    if header is None or header.datetime is None:
        return None
    return header.datetime.date()


def _html_body(message: EmailMessage, path: Path) -> str:
    """Renvoie le corps HTML décodé."""
    body = message.get_body(preferencelist=("html",))
    if body is None:
        raise LoaderError(f"{path.name} : corps HTML absent")
    try:
        html = body.get_content()
    except LookupError as e:
        raise LoaderError(f"{path.name} : encodage du corps inconnu") from e
    if not html.strip():
        raise LoaderError(f"{path.name} : corps HTML vide")
    return html
