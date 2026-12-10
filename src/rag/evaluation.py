"""Évaluation : mesure la qualité du RAG sur un jeu de questions fixe (`eval/questions.json`).

Deux niveaux, pour ne pas attendre le LLM à chaque essai :
- la recherche seule, sans LLM, en quelques secondes. À relancer après un changement de
  nettoyage, de chunking ou d'embeddings ;
- les réponses, avec le LLM, en quelques minutes. À relancer après un changement de prompt ou
  de LLM. On ne mesure que les refus ; la justesse des réponses se lit dans le rapport.

Mesures de recherche, pour chaque question qui a une réponse dans le corpus :
- rang du chunk : position du premier chunk d'un bon mail. Le LLM ne reçoit que les mails des
  `k` premiers chunks : hit@k = ce rang est au plus `k` ;
- rang du mail : même position, en comptant chaque mail une seule fois. Sert à hit@1 et au MRR
  (moyenne de 1 / rang), qui suivent la qualité du classement.

Chaque essai produit un rapport JSON horodaté avec ses réglages, pour comparer deux essais.
"""

import datetime as dt
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from rag.config import Settings
from rag.errors import EvalError
from rag.models import Chunk
from rag.pipeline import RAG
from rag.prompt import NO_ANSWER

QuestionType = Literal["direct", "reformulated", "exact_term", "multi_source", "out_of_scope"]

# Réglages recopiés dans le rapport : ceux qui changent les résultats
REPORTED_SETTINGS = {"llm_model", "embed_model", "top_k", "min_clean_words", "min_chunk_words"}


class EvalQuestion(BaseModel):
    """Une question du jeu d'évaluation et sa réponse attendue."""

    id: str
    question: str
    type: QuestionType
    expected_ids: list[str]  # Message-ID des mails qui contiennent la réponse
    expected_answer: str

    @model_validator(mode="after")
    def _check_expected_ids(self) -> "EvalQuestion":
        """Une question hors corpus n'a pas de mail attendu, les autres en ont au moins un."""
        if (self.type == "out_of_scope") != (not self.expected_ids):
            raise ValueError("expected_ids doit être vide si et seulement si type = out_of_scope")
        return self


class RetrievalResult(BaseModel):
    """Résultat de recherche d'une question. Rang None = aucun bon mail dans l'index."""

    id: str
    type: QuestionType
    chunk_rank: int | None
    mail_rank: int | None


class RetrievalScores(BaseModel):
    """Mesures de recherche d'un groupe de questions."""

    count: int
    hit_at_1: int
    hit_at_k: int
    mrr: float


class AnswerResult(BaseModel):
    """Réponse du RAG à une question, et si elle refuse comme attendu."""

    id: str
    type: QuestionType
    question: str
    expected_answer: str
    answer: str
    refused: bool

    @property
    def refusal_ok(self) -> bool:
        """Refuse les questions hors corpus, et seulement elles."""
        return self.refused == (self.type == "out_of_scope")


class EvalReport(BaseModel):
    """Bilan complet d'un essai."""

    created_at: dt.datetime = Field(default_factory=lambda: dt.datetime.now().astimezone())
    settings: dict[str, str | int]
    k: int
    retrieval: list[RetrievalResult]
    scores_by_type: dict[str, RetrievalScores]
    total: RetrievalScores
    answers: list[AnswerResult] | None = None  # None = réponses non évaluées


def load_questions(path: Path) -> list[EvalQuestion]:
    """Lit et valide le jeu de questions."""
    try:
        raw = path.read_text(encoding="utf-8")
        return TypeAdapter(list[EvalQuestion]).validate_json(raw)
    except FileNotFoundError as e:
        raise EvalError(f"Jeu d'évaluation absent : {path}") from e
    except ValidationError as e:
        raise EvalError(f"Jeu d'évaluation invalide ({path}) :\n{e}") from e


def first_rank(document_ids: list[str], expected_ids: list[str]) -> int | None:
    """Position (à partir de 1) du premier bon mail dans la liste, None s'il n'y est pas."""
    expected = set(expected_ids)
    return next((i for i, doc_id in enumerate(document_ids, 1) if doc_id in expected), None)


def rank_question(hits: list[tuple[Chunk, float]], question: EvalQuestion) -> RetrievalResult:
    """Calcule les rangs du premier bon mail, par chunk et par mail distinct."""
    chunk_ids = [chunk.document_id for chunk, _ in hits]
    # dict.fromkeys retire les doublons en gardant l'ordre
    mail_ids = list(dict.fromkeys(chunk_ids))
    return RetrievalResult(
        id=question.id,
        type=question.type,
        chunk_rank=first_rank(chunk_ids, question.expected_ids),
        mail_rank=first_rank(mail_ids, question.expected_ids),
    )


def evaluate_retrieval(rag: RAG, questions: list[EvalQuestion]) -> list[RetrievalResult]:
    """Classe tous les chunks pour chaque question du corpus : on voit aussi où sont les ratés."""
    return [
        rank_question(rag.retrieve(question.question), question)
        for question in questions
        if question.type != "out_of_scope"
    ]


def score(results: list[RetrievalResult], k: int) -> RetrievalScores:
    """Calcule hit@1, hit@k et MRR d'un groupe de questions."""
    return RetrievalScores(
        count=len(results),
        hit_at_1=sum(r.mail_rank == 1 for r in results),
        hit_at_k=sum(r.chunk_rank is not None and r.chunk_rank <= k for r in results),
        mrr=sum(1 / r.mail_rank for r in results if r.mail_rank) / len(results) if results else 0,
    )


def score_by_type(results: list[RetrievalResult], k: int) -> dict[str, RetrievalScores]:
    """Calcule les mesures pour chaque type de question."""
    types = dict.fromkeys(r.type for r in results)
    return {t: score([r for r in results if r.type == t], k) for t in types}


def is_refusal(answer: str) -> bool:
    """La réponse est-elle le refus prévu par le prompt ? Tolère casse, espaces et point final."""
    return _normalize(answer) == _normalize(NO_ANSWER)


def _normalize(text: str) -> str:
    """Met en minuscules, réduit les espaces et retire la ponctuation finale."""
    return " ".join(text.split()).casefold().rstrip(".!")


def evaluate_answers(rag: RAG, questions: list[EvalQuestion]) -> list[AnswerResult]:
    """Pose toutes les questions au RAG, sans les écrire dans le journal des requêtes."""
    results = []
    for question in questions:
        answer = rag.ask(question.question, log=False).answer
        results.append(
            AnswerResult(
                id=question.id,
                type=question.type,
                question=question.question,
                expected_answer=question.expected_answer,
                answer=answer,
                refused=is_refusal(answer),
            )
        )
    return results


def run_eval(rag: RAG, settings: Settings, with_answers: bool) -> EvalReport:
    """Lance l'évaluation complète et construit le rapport."""
    questions = load_questions(settings.eval_questions_path)
    retrieval = evaluate_retrieval(rag, questions)
    return EvalReport(
        settings=settings.model_dump(include=REPORTED_SETTINGS),
        k=settings.top_k,
        retrieval=retrieval,
        scores_by_type=score_by_type(retrieval, settings.top_k),
        total=score(retrieval, settings.top_k),
        answers=evaluate_answers(rag, questions) if with_answers else None,
    )


def save_report(report: EvalReport, directory: Path) -> Path:
    """Écrit le rapport dans un fichier horodaté et renvoie son chemin."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{report.created_at:%Y-%m-%dT%H-%M-%S}.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path
