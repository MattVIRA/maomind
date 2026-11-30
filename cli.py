"""Point d'entrée en ligne de commande du RAG.

Façade fine au-dessus de la librairie `rag` : chaque commande appelle une fonction
de `src/rag/` et se contente d'afficher le résultat. C'est aussi ici que les erreurs
métier (`RagError`) sont gérées de façon centralisée : message clair et code de sortie 1.

Commandes : ingest, ask, eval, reindex (à implémenter au fil des phases).
"""

import logging
import sys
from pathlib import Path
from typing import Annotated

import typer

from rag.errors import RagError

app = typer.Typer(help="RAG de production musicale.", no_args_is_help=True)
logger = logging.getLogger("rag")


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(help="Dossier contenant les sources brutes.")],
) -> None:
    """Lit, nettoie, découpe et indexe les sources."""
    raise NotImplementedError("ingest : phase 4")


@app.command()
def ask(question: Annotated[str, typer.Argument(help="La question à poser.")]) -> None:
    """Pose une question au RAG et affiche la réponse avec ses sources."""
    raise NotImplementedError("ask : phase 4")


@app.command(name="eval")
def evaluate() -> None:
    """Lance le jeu d'évaluation."""
    raise NotImplementedError("eval : phase 5")


@app.command()
def reindex() -> None:
    """Reconstruit tout l'index (après un changement de modèle d'embeddings)."""
    raise NotImplementedError("reindex : phase 7")


def main() -> None:
    """Lance la CLI avec la gestion centralisée des erreurs."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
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
