"""Configuração lida do ambiente. A chave da API nunca tem valor padrão."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from assistente_cdc.corpus import artigos_path

DEFAULT_MODEL = "grok-4.7"
DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-base"


@dataclass(frozen=True)
class Settings:
    xai_api_key: str | None
    xai_model: str
    xai_base_url: str
    top_k: int
    min_score: float
    embedding_model: str
    artigos_path: Path


def load_settings() -> Settings:
    load_dotenv()
    api_key = os.getenv("XAI_API_KEY", "").strip() or None
    return Settings(
        xai_api_key=api_key,
        xai_model=os.getenv("XAI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        xai_base_url=os.getenv("XAI_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
        top_k=_positive_int(os.getenv("CDC_TOP_K"), default=4),
        min_score=_score(os.getenv("CDC_MIN_SCORE"), default=0.83),
        embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL,
        artigos_path=Path(os.getenv("CDC_ARTIGOS_PATH", str(artigos_path()))),
    )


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
