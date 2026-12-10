"""Exceptions métier du projet.

Toutes les erreurs prévues héritent de `RagError`. Les points d'entrée (`cli.py`, `api.py`)
n'ont donc qu'un seul type à intercepter pour afficher un message clair, tandis que les vrais
bugs (autres exceptions) remontent normalement.
"""


class RagError(Exception):
    """Erreur de base du RAG."""


class ConfigError(RagError):
    """Configuration absente ou invalide."""


class LoaderError(RagError):
    """Impossible de lire ou parser un fichier source."""


class CleaningError(RagError):
    """La forme du document ne correspond pas aux règles de nettoyage."""


class IndexNotFoundError(RagError):
    """L'index n'existe pas encore : lancer `ingest` d'abord."""


class InvalidIndexError(RagError):
    """L'index est illisible ou incompatible avec la configuration."""


class EmbeddingError(RagError):
    """Échec du calcul des embeddings."""


class InvalidQuestionError(RagError):
    """La question est vide ou trop longue."""


class LLMError(RagError):
    """Échec de l'appel au LLM (serveur injoignable, modèle absent, quota…)."""


class EvalError(RagError):
    """Jeu d'évaluation absent ou invalide."""
