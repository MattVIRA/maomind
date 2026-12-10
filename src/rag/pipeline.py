"""Pipeline : enchaîne les étapes du RAG.

- `ingest` : mails → `Document` → nettoyage → chunks → vecteurs → index sauvegardé.
- `RAG.ask` : question → vecteur → chunks proches → mails entiers → LLM → réponse et sources.
- `RAG.retrieve` : la recherche seule, réutilisée par l'évaluation.

La recherche se fait sur les sections, mais le LLM reçoit les mails entiers (« small-to-big ») :
une section est plus facile à trouver, un mail plus facile à comprendre.

L'index est entièrement reconstruit à chaque ingestion : la relancer ne crée pas de doublons.
Un mail à la forme inattendue est loggé et ignoré, il ne bloque pas les autres.
"""

import logging
import time
from pathlib import Path

from pydantic import BaseModel

from rag.chunking import chunk_document
from rag.cleaning.strob import clean_strob
from rag.config import Settings
from rag.embeddings import Embedder
from rag.errors import CleaningError, InvalidQuestionError, LoaderError
from rag.llm import LLMClient
from rag.loaders.eml import load_eml_dir
from rag.models import Answer, Chunk, Document
from rag.prompt import SYSTEM_PROMPT, build_prompt
from rag.query_log import ChunkHit, QueryRecord, log_query
from rag.store import VectorStore

logger = logging.getLogger(__name__)

NEWSLETTER_SOURCE = "newsletter_strob"


class IngestReport(BaseModel):
    """Bilan d'une ingestion."""

    loaded: int
    indexed: int
    chunks: int


def ingest(path: Path, settings: Settings, embedder: Embedder) -> IngestReport:
    """Construit l'index à partir d'un dossier de mails et le sauvegarde."""
    documents = _unique(load_eml_dir(path, NEWSLETTER_SOURCE))
    cleaned = _clean_all(documents, settings.min_clean_words)
    chunks = _chunk_all(cleaned, settings.min_chunk_words)
    # Un dossier vide ne doit pas remplacer un bon index
    if not chunks:
        raise LoaderError(f"Aucun contenu à indexer dans {path}")

    vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    VectorStore(chunks, vectors, embedder.model).save(settings.index_path)
    return IngestReport(loaded=len(documents), indexed=len(cleaned), chunks=len(chunks))


def _unique(documents: list[Document]) -> list[Document]:
    """Retire les mails exportés plusieurs fois."""
    return list({document.id: document for document in documents}.values())


def _clean_all(documents: list[Document], min_words: int) -> list[Document]:
    """Nettoie les documents, en écartant ceux sans contenu ou à la forme inattendue."""
    cleaned = []
    for document in documents:
        try:
            result = clean_strob(document, min_words)
        except CleaningError as e:
            logger.warning("Mail ignoré : %s", e)
            continue
        if result is None:
            logger.info("Mail sans contenu utile : « %s »", document.title)
        else:
            cleaned.append(result)
    return cleaned


def _chunk_all(documents: list[Document], min_words: int) -> list[Chunk]:
    """Découpe tous les documents."""
    return [chunk for document in documents for chunk in chunk_document(document, min_words)]


class RAG:
    """Répond aux questions à partir de l'index, chargé une seule fois."""

    def __init__(
        self, settings: Settings, store: VectorStore, embedder: Embedder, llm: LLMClient
    ) -> None:
        self._settings = settings
        self._store = store
        self._embedder = embedder
        self._llm = llm

    @classmethod
    def from_settings(cls, settings: Settings) -> "RAG":
        """Charge l'index et prépare les clients."""
        store = VectorStore.load(settings.index_path, settings.embed_model)
        return cls(settings, store, Embedder(settings), LLMClient(settings))

    def ask(self, question: str, log: bool = True) -> Answer:
        """Répond à une question, avec les extraits consultés."""
        start = time.perf_counter()
        question = self._validate(question)
        hits = self.retrieve(question, self._settings.top_k)
        answer = self._llm.complete(SYSTEM_PROMPT, build_prompt(question, self._expand(hits)))
        # L'évaluation n'écrit pas dans le journal, réservé aux vraies questions
        if log:
            self._log(question, hits, answer, time.perf_counter() - start)
        return Answer(answer=answer, sources=[chunk.to_source(score) for chunk, score in hits])

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        """Renvoie les `k` chunks les plus proches et leur score ; tous si `k` vaut None."""
        query = self._embedder.embed_query(self._validate(question))
        return self._store.search(query, len(self._store.chunks) if k is None else k)

    def _validate(self, question: str) -> str:
        """Refuse une question vide ou trop longue."""
        question = question.strip()
        limit = self._settings.max_question_chars
        if not question or len(question) > limit:
            raise InvalidQuestionError(f"La question doit contenir de 1 à {limit} caractères")
        return question

    def _expand(self, hits: list[tuple[Chunk, float]]) -> list[list[Chunk]]:
        """Remplace les extraits par leurs mails entiers, du plus proche au moins proche."""
        document_ids = dict.fromkeys(chunk.document_id for chunk, _ in hits)
        return [self._store.document_chunks(document_id) for document_id in document_ids]

    def _log(
        self, question: str, hits: list[tuple[Chunk, float]], answer: str, duration: float
    ) -> None:
        """Trace la requête."""
        record = QueryRecord(
            question=question,
            hits=[ChunkHit(chunk_id=chunk.id, score=score) for chunk, score in hits],
            answer=answer,
            llm_model=self._llm.model,
            embed_model=self._embedder.model,
            duration_seconds=round(duration, 2),
        )
        try:
            log_query(record, self._settings.query_log_path)
        except OSError:
            # Un journal inaccessible ne doit pas faire perdre la réponse
            logger.warning("Requête non journalisée dans %s", self._settings.query_log_path)
