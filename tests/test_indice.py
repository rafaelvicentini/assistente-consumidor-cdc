"""O índice em disco evita recalcular os artigos. Não baixa modelo."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from assistente_cdc.config import DEFAULT_EMBEDDING_MODEL
from assistente_cdc.corpus import load_artigos
from assistente_cdc.models import Artigo
from assistente_cdc.rag.retriever import Retriever
from assistente_cdc.rag.store import indice_dir, load_vectors


class _NamedEmbedder:
    def __init__(self, model_name: str = "modelo-teste") -> None:
        self.model_name = model_name
        self.calls = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.embed_documents(texts)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.ones((len(texts), 3), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.ones(3, dtype=np.float32)


def test_segunda_carga_reusa_o_arquivo(tmp_path: Path) -> None:
    artigos = [
        Artigo(numero="1", rotulo="Art. 1", caput="texto", texto="Art. 1. texto"),
        Artigo(numero="2", rotulo="Art. 2", caput="outro", texto="Art. 2. outro"),
    ]
    embedder = _NamedEmbedder()
    Retriever.build(artigos, embedder, indice_dir=tmp_path)
    assert embedder.calls == 1

    de_novo = _NamedEmbedder()
    Retriever.build(artigos, de_novo, indice_dir=tmp_path)
    assert de_novo.calls == 0

    outro_modelo = _NamedEmbedder("outro-modelo")
    Retriever.build(artigos, outro_modelo, indice_dir=tmp_path)
    assert outro_modelo.calls == 1


def test_indice_commitado_acompanha_o_corpus() -> None:
    artigos = load_artigos()
    textos = [artigo.texto for artigo in artigos]
    vectors = load_vectors(DEFAULT_EMBEDDING_MODEL, textos, indice_dir())
    assert vectors is not None
    assert vectors.shape == (130, 384)
    assert np.isfinite(vectors).all()
