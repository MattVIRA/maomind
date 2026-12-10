"""Point d'entrée en ligne de commande du RAG.

Façade fine au-dessus de la librairie `rag` : chaque commande appelle une fonction
de `src/rag/` et se contente d'afficher le résultat. C'est aussi ici que les erreurs
métier (`RagError`) sont gérées de façon centralisée : message clair et code de sortie 1.

Commandes : ingest, ask, eval (option --answers), reindex (à implémenter).
"""

import logging
import sys
from pathlib import Path
from typing import Annotated

import typer

from rag.config import Settings
from rag.embeddings import Embedder
from rag.errors import RagError
from rag.evaluation import AnswerResult, EvalReport, RetrievalScores, run_eval, save_report
from rag.models import Source
from rag.pipeline import RAG
from rag.pipeline import ingest as run_ingest

app = typer.Typer(help="RAG de production musicale.", no_args_is_help=True)
logger = logging.getLogger("rag")


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(help="Dossier contenant les sources brutes.")],
) -> None:
    """Lit, nettoie, découpe et indexe les sources."""
    settings = Settings()
    report = run_ingest(path, settings, Embedder(settings))
    typer.echo(
        f"{report.indexed} mails indexés sur {report.loaded} ({report.chunks} chunks) "
        f"dans {settings.index_path}/"
    )


@app.command()
def ask(question: Annotated[str, typer.Argument(help="La question à poser.")]) -> None:
    """Pose une question au RAG et affiche la réponse avec ses sources."""
    answer = RAG.from_settings(Settings()).ask(question)
    typer.echo(answer.answer)
    typer.echo("\nExtraits consultés :")
    for source in answer.sources:
        typer.echo(f"- {_format_source(source)}")


def _format_source(source: Source) -> str:
    """Met une source en forme pour l'affichage."""
    parts = [f"« {source.title} »"]
    if source.date:
        parts.append(f"{source.date:%d/%m/%Y}")
    if source.section:
        parts.append(source.section)
    if source.score is not None:
        parts.append(f"score {source.score:.2f}")
    return " | ".join(parts)


@app.command(name="eval")
def evaluate(
    answers: Annotated[
        bool, typer.Option("--answers", help="Évalue aussi les réponses du LLM (plus long).")
    ] = False,
) -> None:
    """Lance le jeu d'évaluation et sauvegarde le rapport."""
    settings = Settings()
    report = run_eval(RAG.from_settings(settings), settings, with_answers=answers)
    _print_retrieval(report)
    if report.answers is not None:
        _print_answers(report.answers)
    typer.echo(f"\nRapport : {save_report(report, settings.eval_results_dir)}")


def _print_retrieval(report: EvalReport) -> None:
    """Affiche les mesures de recherche par type, puis les questions ratées."""
    k = report.k
    typer.echo(f"Recherche : le LLM reçoit les mails des {k} premiers chunks")
    typer.echo(f"{'type':<14}{'n':>3}{'hit@1':>8}{f'hit@{k}':>8}{'MRR':>7}")
    for name, scores in [*report.scores_by_type.items(), ("total", report.total)]:
        typer.echo(_format_scores(name, scores))
    missed = [r for r in report.retrieval if r.chunk_rank is None or r.chunk_rank > k]
    if missed:
        typer.echo(f"\nBon mail hors des {k} premiers chunks :")
    for r in missed:
        typer.echo(f"- {r.id} ({r.type}) : chunk {r.chunk_rank}, mail {r.mail_rank}")


def _format_scores(name: str, scores: RetrievalScores) -> str:
    """Met en forme une ligne du tableau des mesures."""
    n = scores.count
    return (
        f"{name:<14}{n:>3}{f'{scores.hit_at_1}/{n}':>8}"
        f"{f'{scores.hit_at_k}/{n}':>8}{scores.mrr:>7.2f}"
    )


def _print_answers(answers: list[AnswerResult]) -> None:
    """Affiche le bilan des refus ; la justesse se lit dans le rapport."""
    out_of_scope = [a for a in answers if a.type == "out_of_scope"]
    refused_ok = sum(a.refused for a in out_of_scope)
    wrong = [a.id for a in answers if not a.refusal_ok]
    typer.echo(f"\nRéponses : hors corpus refusées {refused_ok}/{len(out_of_scope)}")
    typer.echo(f"Refus manquant ou à tort : {', '.join(wrong) or 'aucun'}")
    typer.echo("Justesse : à lire dans le rapport (answer face à expected_answer)")


@app.command()
def reindex() -> None:
    """Reconstruit tout l'index (après un changement de modèle d'embeddings)."""
    raise NotImplementedError("reindex : phase 7")


def main() -> None:
    """Lance la CLI avec la gestion centralisée des erreurs."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Une ligne par requête HTTP, sans intérêt ici
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    try:
        app(standalone_mode=False)
    except RagError as e:
        typer.secho(f"Erreur : {e}", fg=typer.colors.RED, err=True)
        sys.exit(1)
    except NotImplementedError as e:
        typer.secho(f"Pas encore implémenté ({e})", fg=typer.colors.YELLOW, err=True)
        sys.exit(1)
    except (typer.Abort, KeyboardInterrupt):
        sys.exit(130)
    except typer.Exit as e:
        sys.exit(e.exit_code)


if __name__ == "__main__":
    main()
