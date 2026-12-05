"""Cliente da API do Grok, no endpoint compatível com o SDK da OpenAI."""

from __future__ import annotations

from typing import Any, Protocol


class ChatClient(Protocol):
    def complete(self, system: str, user: str) -> str:
        """Devolve o texto gerado."""


class GrokClient:
    """Usa `chat.completions` em https://api.x.ai/v1.

    O identificador do modelo vem de `XAI_MODEL`. O padrão do projeto é
    `grok-4.7`, o modelo indicado na documentação da xAI.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.x.ai/v1",
        client: Any | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("XAI_API_KEY não está definida")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self._client = client

    def complete(self, system: str, user: str) -> str:
        completion = self._openai().chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        content = completion.choices[0].message.content
        return (content or "").strip()

    def _openai(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client
