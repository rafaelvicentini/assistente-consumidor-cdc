"""Configuração lida do ambiente. A chave da API nunca tem valor padrão."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from assistente_cdc.corpus import artigos_path

DEFAULT_MODEL = "grok-4.7"
DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
# Medido com o e5-small neste corpus: a pergunta dentro do CDC mais fraca
# ficou em 0,852 e a de fora mais alta em 0,839.
DEFAULT_MIN_SCORE = 0.845
DEFAULT_LIMITE_SESSAO = 8


@dataclass(frozen=True)
class Settings:
    xai_api_key: str | None
    xai_model: str
    xai_base_url: str
    top_k: int
    min_score: float
    embedding_model: str
    artigos_path: Path
    limite_sessao: int


def load_settings() -> Settings:
    """Segredos do Streamlit primeiro; se não houver, vale o ambiente ou o `.env`."""

    load_dotenv()
    return Settings(
        xai_api_key=_lookup("XAI_API_KEY"),
        xai_model=_lookup("XAI_MODEL") or DEFAULT_MODEL,
        xai_base_url=_lookup("XAI_BASE_URL") or DEFAULT_BASE_URL,
        top_k=_positive_int(_lookup("CDC_TOP_K"), default=4),
        min_score=_score(_lookup("CDC_MIN_SCORE"), default=DEFAULT_MIN_SCORE),
        embedding_model=_lookup("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        artigos_path=Path(_lookup("CDC_ARTIGOS_PATH") or str(artigos_path())),
        limite_sessao=_positive_int(_lookup("CDC_LIMITE_SESSAO"), default=DEFAULT_LIMITE_SESSAO),
    )


def _lookup(name: str) -> str | None:
    secret = _secret_value(name)
    if secret:
        return secret
    env = os.getenv(name, "").strip()
    return env or None


def _secret_value(name: str) -> str | None:
    try:
        import streamlit as st

        if name not in st.secrets:
            return None
        raw = st.secrets[name]
    except Exception:
        return None
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _positive_int(value: str | None, default: int) -> int:
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _score(value: str | None, default: float) -> float:
    if not value:
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    if parsed < 0 or parsed > 1:
        return default
    return parsed
