"""Carrega o JSON de artigos gerado a partir do compilado do Planalto."""

from __future__ import annotations

import json
from pathlib import Path

from assistente_cdc.models import Artigo

FONTE = "Lei nº 8.078, de 11 de setembro de 1990 (Código de Defesa do Consumidor)"
ORIGEM = "https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "data" / "cdc_artigos.json").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return here.parents[1]


def artigos_path() -> Path:
    return repo_root() / "data" / "cdc_artigos.json"


def html_path() -> Path:
    return repo_root() / "data" / "cdc.html"


def load_artigos(path: Path | None = None) -> list[Artigo]:
    payload = json.loads((path or artigos_path()).read_text(encoding="utf-8"))
    raw_articles = payload["artigos"] if isinstance(payload, dict) else payload
    return [Artigo.from_dict(item) for item in raw_articles]


def dump_artigos(artigos: list[Artigo], path: Path | None = None) -> None:
    destination = path or artigos_path()
    payload = {
        "fonte": FONTE,
        "origem": ORIGEM,
        "total": len(artigos),
        "artigos": [artigo.to_dict() for artigo in artigos],
    }
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
