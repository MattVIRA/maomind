"""Script de vérification des modèles (phase 1).

Envoie « Bonjour » au LLM configuré dans `.env` puis calcule un embedding de test
et affiche sa taille. Sert à vérifier que le fournisseur répond, et que basculer
Ollama ↔ OpenRouter ne demande que de changer `.env`.

Usage : uv run python scripts/check_llm.py
"""

import sys

from openai import OpenAI, OpenAIError, omit

from rag.config import Settings


def main() -> int:
    """Teste le LLM puis les embeddings ; renvoie le code de sortie."""
    settings = Settings()
    llm_client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    # Client séparé : changer de LLM ne doit pas déplacer les embeddings
    embed_client = OpenAI(base_url=settings.embed_base_url, api_key=settings.embed_api_key)
    print(f"LLM : {settings.llm_base_url} | Embeddings : {settings.embed_base_url}")

    try:
        resp = llm_client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": "Bonjour ! Réponds en une phrase."}],
            # Non envoyé si vide : tous les fournisseurs n'acceptent pas ce paramètre
            reasoning_effort=settings.llm_reasoning_effort or omit,
        )
        print(f"LLM ({settings.llm_model}) : {resp.choices[0].message.content}")
    except OpenAIError as e:
        print(f"Échec LLM : {e}", file=sys.stderr)
        return 1

    try:
        emb = embed_client.embeddings.create(
            model=settings.embed_model, input="reverb avant le pan"
        )
        size = len(emb.data[0].embedding)
        print(f"Embedding ({settings.embed_model}) : vecteur de taille {size}")
    except OpenAIError as e:
        print(f"Échec embeddings : {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
