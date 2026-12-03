"""Tests du client LLM, avec un faux client."""

from types import SimpleNamespace

import pytest
from openai import OpenAIError, omit

from rag.config import Settings
from rag.errors import LLMError
from rag.llm import LLMClient


class FakeClient:
    """Imite `client.chat.completions.create`."""

    def __init__(self, contents: list[str | None]) -> None:
        self.chat = SimpleNamespace(completions=self)
        self.contents = contents
        self.kwargs: dict = {}

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.kwargs = kwargs
        choices = [SimpleNamespace(message=SimpleNamespace(content=c)) for c in self.contents]
        return SimpleNamespace(choices=choices)


def make_llm(client: FakeClient, reasoning_effort: str = "") -> LLMClient:
    """Construit un LLMClient branché sur le faux client."""
    llm = LLMClient(Settings(_env_file=None, llm_reasoning_effort=reasoning_effort))
    llm._client = client
    return llm


def test_complete_sends_both_messages() -> None:
    """Les consignes et la question partent dans deux messages distincts."""
    client = FakeClient([" Réponse. "])

    assert make_llm(client).complete("consignes", "question") == "Réponse."
    assert [(m["role"], m["content"]) for m in client.kwargs["messages"]] == [
        ("system", "consignes"),
        ("user", "question"),
    ]


@pytest.mark.parametrize(("setting", "sent"), [("", omit), ("none", "none")])
def test_reasoning_effort_is_optional(setting: str, sent: object) -> None:
    """Le paramètre n'est pas envoyé s'il est vide."""
    client = FakeClient(["ok"])
    make_llm(client, setting).complete("s", "u")

    assert client.kwargs["reasoning_effort"] is sent or client.kwargs["reasoning_effort"] == sent


@pytest.mark.parametrize("contents", [[], [None], ["  "]])
def test_empty_answer(contents: list[str | None]) -> None:
    """Une réponse vide est une erreur."""
    with pytest.raises(LLMError, match="vide"):
        make_llm(FakeClient(contents)).complete("s", "u")


def test_api_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Une panne devient une erreur métier."""
    client = FakeClient([])

    def fail(**_: object) -> None:
        raise OpenAIError("panne")

    monkeypatch.setattr(client, "create", fail)
    with pytest.raises(LLMError, match="ne répond pas"):
        make_llm(client).complete("s", "u")
