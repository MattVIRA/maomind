"""Tests de l'évaluation : rangs, mesures, refus, jeu de questions et rapport.

Le RAG est remplacé par un faux qui renvoie des résultats écrits à la main.
"""

import json
from pathlib import Path

import pytest

from rag.config import Settings
from rag.errors import EvalError
from rag.evaluation import (
    EvalQuestion,
    EvalReport,
    RetrievalResult,
    evaluate_answers,
    evaluate_retrieval,
    is_refusal,
    load_questions,
    rank_question,
    run_eval,
    save_report,
    score,
)
from rag.models import Answer, Chunk


def make_hits(*document_ids: str) -> list[tuple[Chunk, float]]:
    """Construit des résultats de recherche, du meilleur au moins bon."""
    return [
        (Chunk(id=f"{doc}#{i}", document_id=doc, text="texte"), 1 - i / 10)
        for i, doc in enumerate(document_ids)
    ]


def make_question(
    qid: str = "q01", type_: str = "direct", expected: list[str] | None = None
) -> EvalQuestion:
    """Construit une question ; par défaut, le bon mail est « B »."""
    expected = ["B"] if expected is None else expected
    return EvalQuestion(
        id=qid, question=f"Question {qid} ?", type=type_, expected_ids=expected, expected_answer="R"
    )


class FakeRAG:
    """Renvoie toujours le même classement, et les réponses prévues par question."""

    def __init__(self, hits: list[tuple[Chunk, float]], answers: dict[str, str]) -> None:
        self.hits = hits
        self.answers = answers
        self.logged: list[bool] = []

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        return self.hits if k is None else self.hits[:k]

    def ask(self, question: str, log: bool = True) -> Answer:
        self.logged.append(log)
        return Answer(answer=self.answers[question], sources=[])


# --- Rangs ---


@pytest.mark.parametrize(
    ("hits", "chunk_rank", "mail_rank"),
    [
        (make_hits("B", "A"), 1, 1),
        (make_hits("A", "C", "B"), 3, 3),
        # Deux chunks de A ne comptent qu'une fois dans le rang par mail
        (make_hits("A", "A", "B"), 3, 2),
        (make_hits("A", "C"), None, None),
    ],
)
def test_ranks(hits: list, chunk_rank: int | None, mail_rank: int | None) -> None:
    """Rang du premier bon mail, par chunk et par mail distinct."""
    result = rank_question(hits, make_question())

    assert (result.chunk_rank, result.mail_rank) == (chunk_rank, mail_rank)


def test_multi_source_takes_first_expected_mail() -> None:
    """Une question multi-source réussit dès qu'un des mails attendus est trouvé."""
    question = make_question(type_="multi_source", expected=["C", "B"])

    assert rank_question(make_hits("A", "B", "C"), question).mail_rank == 2


# --- Mesures ---


def result(chunk_rank: int | None, mail_rank: int | None) -> RetrievalResult:
    """Construit un résultat de recherche."""
    return RetrievalResult(id="q", type="direct", chunk_rank=chunk_rank, mail_rank=mail_rank)


def test_score_computed_by_hand() -> None:
    """hit@k suit le rang du chunk, hit@1 et MRR le rang du mail."""
    results = [result(1, 1), result(2, 2), result(6, 4), result(None, None)]

    scores = score(results, k=5)

    assert (scores.count, scores.hit_at_1, scores.hit_at_k) == (4, 1, 2)
    # MRR = (1 + 1/2 + 1/4 + 0) / 4
    assert scores.mrr == pytest.approx(0.4375)


def test_mail_sent_to_llm_only_if_chunk_in_top_k() -> None:
    """Un mail 2ᵉ en rang par mail mais 6ᵉ en chunks n'est pas envoyé au LLM avec k = 5."""
    assert score([result(6, 2)], k=5).hit_at_k == 0


def test_out_of_scope_questions_are_not_ranked() -> None:
    """Les questions hors corpus n'ont pas de bon mail : exclues des mesures de recherche."""
    questions = [make_question("q01"), make_question("q02", "out_of_scope", [])]

    results = evaluate_retrieval(FakeRAG(make_hits("A", "B"), {}), questions)

    assert [r.id for r in results] == ["q01"]


# --- Refus ---


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Je ne sais pas.", True),
        ("  je ne sais  PAS \n", True),
        ("Je ne sais pas, mais selon le mail « X », il faut compresser.", False),
    ],
)
def test_is_refusal(answer: str, expected: bool) -> None:
    """Seul le refus prévu par le prompt compte comme refus."""
    assert is_refusal(answer) is expected


def test_refusals_are_checked_without_logging() -> None:
    """Refus attendu hors corpus, refus à tort ailleurs ; rien n'est journalisé."""
    questions = [
        make_question("q01"),
        make_question("q02"),
        make_question("q03", "out_of_scope", []),
    ]
    rag = FakeRAG(
        [],
        {
            "Question q01 ?": "Selon le mail « B »…",
            "Question q02 ?": "Je ne sais pas.",
            "Question q03 ?": "Je ne sais pas.",
        },
    )

    results = evaluate_answers(rag, questions)

    assert [(r.refused, r.refusal_ok) for r in results] == [
        (False, True),
        (True, False),
        (True, True),
    ]
    assert rag.logged == [False, False, False]


# --- Jeu de questions ---


def write_questions(path: Path, questions: list[dict]) -> Path:
    """Écrit un jeu de questions."""
    path.write_text(json.dumps(questions), encoding="utf-8")
    return path


def test_load_questions(tmp_path: Path) -> None:
    """Un jeu valide est lu."""
    question = make_question().model_dump()

    assert load_questions(write_questions(tmp_path / "q.json", [question])) == [make_question()]


@pytest.mark.parametrize(
    "change",
    [
        {"type": "directe"},  # faute de frappe dans le type
        {"type": "out_of_scope"},  # hors corpus mais avec un mail attendu
        {"expected_ids": []},  # du corpus mais sans mail attendu
    ],
)
def test_invalid_questions(tmp_path: Path, change: dict) -> None:
    """Un jeu invalide donne une erreur claire."""
    question = make_question().model_dump() | change

    with pytest.raises(EvalError):
        load_questions(write_questions(tmp_path / "q.json", [question]))


def test_missing_questions(tmp_path: Path) -> None:
    """Un jeu absent donne une erreur claire."""
    with pytest.raises(EvalError, match="absent"):
        load_questions(tmp_path / "absent.json")


# --- Rapport ---


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Réglages avec un jeu de deux questions, dont une hors corpus."""
    questions = [make_question("q01"), make_question("q02", "out_of_scope", [])]
    return Settings(
        _env_file=None,
        top_k=2,
        eval_questions_path=write_questions(
            tmp_path / "q.json", [q.model_dump() for q in questions]
        ),
    )


def test_report_without_answers(settings: Settings) -> None:
    """Sans `--answers`, le LLM n'est pas appelé."""
    rag = FakeRAG(make_hits("A", "B"), {})

    report = run_eval(rag, settings, with_answers=False)

    assert (report.k, report.total.hit_at_k, report.answers) == (2, 1, None)
    assert report.scores_by_type["direct"].mrr == pytest.approx(0.5)
    assert report.settings["top_k"] == 2
    assert rag.logged == []


def test_report_saved_and_read_back(settings: Settings, tmp_path: Path) -> None:
    """Le rapport sauvegardé se relit à l'identique."""
    answers = {"Question q01 ?": "Réponse.", "Question q02 ?": "Je ne sais pas."}
    rag = FakeRAG(make_hits("B"), answers)
    report = run_eval(rag, settings, with_answers=True)

    path = save_report(report, tmp_path / "results")

    assert EvalReport.model_validate_json(path.read_text(encoding="utf-8")) == report
