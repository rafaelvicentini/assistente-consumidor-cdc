"""A geração é simulada. Nenhum teste chama a API do Grok."""

from __future__ import annotations

import numpy as np

from assistente_cdc.assistant import AVISO, responder
from assistente_cdc.config import DEFAULT_BASE_URL, DEFAULT_MODEL, load_settings
from assistente_cdc.llm import GrokClient
from assistente_cdc.models import Artigo
from assistente_cdc.rag.retriever import Retriever


class _FakeChat:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return "O consumidor pode desistir no prazo de sete dias, conforme o Art. 49."


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Choice:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _Completion:
    def __init__(self, content: str) -> None:
        self.choices = [_Choice(content)]


class _Completions:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] | None = None

    def create(self, **kwargs: object) -> _Completion:
        self.kwargs = kwargs
        return _Completion("texto gerado")


class _ChatNamespace:
    def __init__(self) -> None:
        self.completions = _Completions()


class _OpenAIStub:
    def __init__(self) -> None:
        self.chat = _ChatNamespace()


class _FixedEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = {key: np.array(value, dtype=np.float32) for key, value in vectors.items()}

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.vectors[text] for text in texts])


def _retriever() -> Retriever:
    arrependimento = Artigo(
        numero="49",
        rotulo="Art. 49",
        caput="O consumidor pode desistir em 7 dias.",
        texto="Art. 49. O consumidor pode desistir em 7 dias.",
    )
    defeito = Artigo(
        numero="12",
        rotulo="Art. 12",
        caput="Responsabilidade pelo fato do produto.",
        texto="Art. 12. Responsabilidade pelo fato do produto.",
    )
    embedder = _FixedEmbedder(
        {
            arrependimento.texto: [1.0, 0.0],
            defeito.texto: [0.0, 1.0],
            "posso desistir da compra": [1.0, 0.0],
            "habeas corpus prisão preventiva": [0.0, 0.0],
        }
    )
    return Retriever.build([arrependimento, defeito], embedder)


def test_resposta_cita_o_artigo_e_traz_o_aviso() -> None:
    chat = _FakeChat()
    resposta = responder(
        "posso desistir da compra",
        _retriever(),
        chat,
        top_k=2,
        min_score=0.35,
    )

    assert resposta.cobre_o_tema is True
    assert "Art. 49" in resposta.texto
    assert resposta.aviso == AVISO
    assert AVISO in resposta.texto
    assert resposta.citacoes[0].artigo.numero == "49"
    assert len(chat.calls) == 1
    assert "Art. 49" in chat.calls[0][1]
    assert "Art. 12" in chat.calls[0][1]


def test_tema_fora_do_cdc_nao_chama_o_modelo() -> None:
    chat = _FakeChat()
    resposta = responder(
        "habeas corpus prisão preventiva",
        _retriever(),
        chat,
        top_k=2,
        min_score=0.35,
    )

    assert resposta.cobre_o_tema is False
    assert resposta.citacoes == []
    assert "não" in resposta.texto.lower()
    assert "CDC" in resposta.texto
    assert AVISO in resposta.texto
    assert chat.calls == []


def test_sem_chave_informa_os_artigos_e_nao_inventa_parecer() -> None:
    resposta = responder("posso desistir da compra", _retriever(), None, min_score=0.35)
    assert "XAI_API_KEY" in resposta.texto
    assert "Art. 49" in resposta.texto
    assert resposta.citacoes[0].artigo.numero == "49"
    assert AVISO in resposta.texto


def test_cliente_grok_usa_o_modelo_e_a_base_configurados() -> None:
    stub = _OpenAIStub()
    client = GrokClient("chave-de-teste", "grok-4.7", client=stub)
    assert client.complete("sistema", "pergunta") == "texto gerado"
    kwargs = stub.chat.completions.kwargs
    assert kwargs is not None
    assert kwargs["model"] == "grok-4.7"
    messages = kwargs["messages"]
    assert isinstance(messages, list)
    assert messages[0] == {"role": "system", "content": "sistema"}
    assert client.base_url == DEFAULT_BASE_URL


def test_cliente_sem_chave_falha_antes_da_rede() -> None:
    try:
        GrokClient("", DEFAULT_MODEL)
    except ValueError as exc:
        assert "XAI_API_KEY" in str(exc)
    else:
        raise AssertionError("era esperado um erro sem a chave")


def test_configuracao_padrao_aponta_para_o_grok(monkeypatch) -> None:
    for name in (
        "XAI_API_KEY",
        "XAI_MODEL",
        "XAI_BASE_URL",
        "EMBEDDING_MODEL",
        "CDC_MIN_SCORE",
        "CDC_LIMITE_SESSAO",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = load_settings()
    assert settings.xai_api_key is None
    assert settings.xai_model == DEFAULT_MODEL == "grok-4.7"
    assert settings.xai_base_url == "https://api.x.ai/v1"
    assert settings.embedding_model == "intfloat/multilingual-e5-small"
    assert settings.min_score == 0.845
    assert settings.limite_sessao == 8


def test_secrets_tem_prioridade_sobre_o_ambiente(monkeypatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "chave-do-env")
    monkeypatch.setenv("XAI_MODEL", "modelo-env")

    def fake_secret(name: str) -> str | None:
        if name == "XAI_API_KEY":
            return "chave-do-secret"
        return None

    monkeypatch.setattr("assistente_cdc.config._secret_value", fake_secret)
    settings = load_settings()
    assert settings.xai_api_key == "chave-do-secret"
    assert settings.xai_model == "modelo-env"
