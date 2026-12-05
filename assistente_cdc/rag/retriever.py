"""Recupera os artigos do CDC mais próximos da pergunta."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from assistente_cdc.models import Artigo, TrechoRecuperado
from assistente_cdc.rag.index import NumpyIndex
from assistente_cdc.rag.store import load_vectors, save_vectors


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """Devolve uma matriz (n, d) na mesma ordem dos textos."""


class Retriever:
    def __init__(self, artigos: list[Artigo], index: NumpyIndex, embedder: Embedder) -> None:
        self.artigos = artigos
        self.index = index
        self.embedder = embedder

    @classmethod
    def build(
        cls,
        artigos: list[Artigo],
        embedder: Embedder,
        indice_dir: Path | None = None,
    ) -> Retriever:
        if not artigos:
            raise ValueError("a base do CDC está vazia")
        texts = [artigo.texto for artigo in artigos]
        model_name = getattr(embedder, "model_name", None)
        vectors = None
        if indice_dir is not None and isinstance(model_name, str):
            vectors = load_vectors(model_name, texts, indice_dir)
        if vectors is None:
            encode = getattr(embedder, "embed_documents", None)
            vectors = encode(texts) if encode is not None else embedder.embed(texts)
            if indice_dir is not None and isinstance(model_name, str):
                try:
                    save_vectors(model_name, texts, vectors, indice_dir)
                except OSError:
                    pass
        return cls(artigos, NumpyIndex(vectors), embedder)

    def search(self, query: str, k: int = 4) -> list[TrechoRecuperado]:
        query = query.strip()
        if not query:
            return []
        encode_query = getattr(self.embedder, "embed_query", None)
        vector = encode_query(query) if encode_query is not None else self.embedder.embed([query])[0]
        return [
            TrechoRecuperado(artigo=self.artigos[index], score=score)
            for index, score in self.index.search(vector, k)
        ]
