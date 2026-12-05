#!/usr/bin/env python3
"""Grava data/indice a partir do modelo local.

O aplicativo usa esse arquivo pronto e só vetoriza a pergunta. Rode de novo
se mudar o modelo ou o JSON dos artigos.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistente_cdc.config import load_settings  # noqa: E402
from assistente_cdc.corpus import load_artigos  # noqa: E402
from assistente_cdc.rag.embeddings import SentenceTransformerEmbedder  # noqa: E402
from assistente_cdc.rag.retriever import Retriever  # noqa: E402
from assistente_cdc.rag.store import indice_dir  # noqa: E402


def main() -> int:
    settings = load_settings()
    destination = indice_dir()
    manifest = destination / "manifest.json"
    matrix = destination / "embeddings.npy"
    if manifest.exists():
        manifest.unlink()
    if matrix.exists():
        matrix.unlink()
    artigos = load_artigos(settings.artigos_path)
    Retriever.build(
        artigos,
        SentenceTransformerEmbedder(settings.embedding_model),
        indice_dir=destination,
    )
    print(f"índice de {len(artigos)} artigos em {destination} ({settings.embedding_model})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
