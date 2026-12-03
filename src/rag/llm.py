"""Client LLM : envoie un prompt au modèle et renvoie sa réponse.

Passe par une API compatible OpenAI : Ollama, OpenRouter… Changer de fournisseur ou de modèle
se fait dans `.env`, pas ici. Toute panne de l'API lève `LLMError`.
"""

from openai import OpenAI, OpenAIError, omit

from rag.config import Settings
from rag.errors import LLMError


class LLMClient:
    """Client du modèle de langage."""

    def __init__(self, settings: Settings) -> None:
        self.model = settings.llm_model
        self._temperature = settings.llm_temperature
        self._reasoning_effort = settings.llm_reasoning_effort
        self._client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)

    def complete(self, system: str, user: str) -> str:
        """Renvoie la réponse du modèle."""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=self._temperature,
                # Non envoyé si vide : tous les fournisseurs n'acceptent pas ce paramètre
                reasoning_effort=self._reasoning_effort or omit,
            )
        except OpenAIError as e:
            raise LLMError(f"Le modèle « {self.model} » ne répond pas") from e

        # Certains fournisseurs renvoient une liste vide en cas d'erreur
        answer = (response.choices[0].message.content or "").strip() if response.choices else ""
        if not answer:
            raise LLMError(f"Le modèle « {self.model} » a renvoyé une réponse vide")
        return answer
