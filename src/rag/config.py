"""Configuration centrale du projet.

Lit les réglages depuis les variables d'environnement et le fichier `.env`
(fournisseur LLM, modèle d'embeddings, chemins, nombre de résultats).
C'est le seul endroit où ces valeurs sont définies : le reste du code reçoit
un objet `Settings` au lieu d'utiliser des valeurs en dur.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Réglages du RAG, chargés depuis `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (API compatible OpenAI : Ollama, OpenRouter, Z.ai…)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = Field(default="ollama", repr=False)  # repr=False : jamais affichée
    llm_model: str = "qwen2.5:7b"
    llm_reasoning_effort: str = ""  # "none" = sans réflexion ; vide = défaut du fournisseur
    llm_temperature: float = Field(default=0, ge=0, le=2)  # 0 = réponses les plus stables

    # Embeddings : toujours en local, même si le LLM est distant
    embed_base_url: str = "http://localhost:11434/v1"
    embed_api_key: str = Field(default="ollama", repr=False)
    # Un seul modèle pour tout le corpus (en changer = réindexer)
    embed_model: str = "nomic-embed-text"
    # Préfixes propres à nomic : à vider pour un modèle qui n'en attend pas (bge-m3…)
    embed_document_prefix: str = "search_document: "
    embed_query_prefix: str = "search_query: "
    embed_batch_size: int = Field(default=32, ge=1)

    # Chemins
    data_dir: Path = Path("data")
    index_path: Path = Path("index")
    query_log_path: Path = Path("logs/queries.jsonl")
    eval_questions_path: Path = Path("eval/questions.json")
    eval_results_dir: Path = Path("eval/results")

    # Nettoyage : en dessous, le document est considéré comme sans contenu utile
    min_clean_words: int = Field(default=30, ge=1)

    # Chunking : une section plus courte est fusionnée avec une voisine
    min_chunk_words: int = Field(default=30, ge=1)

    # Recherche
    top_k: int = Field(default=5, ge=1, le=50)
    max_question_chars: int = Field(default=500, ge=1)
