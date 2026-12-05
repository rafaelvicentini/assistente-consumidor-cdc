"""Embeddings locais. O modelo só é importado quando a classe é usada."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from assistente_cdc.corpus import repo_root

_RUBRICAS = ("TÍTULO ", "CAPÍTULO ", "SEÇÃO ", "SUBSEÇÃO ")


def corpo_para_busca(texto: str) -> str:
    """Tira título, capítulo e seção. Essas linhas se repetem e achatam a busca."""

    linhas = [linha for linha in texto.splitlines() if not linha.startswith(_RUBRICAS)]
    corpo = "\n".join(linhas).strip()
    return corpo or texto.strip()


def preparar_texto(texto: str, papel: str, modelo: str) -> str:
    """Monta o texto que entra no modelo.

    A família e5 foi treinada com os prefixos `query:` e `passage:`.
    Sem eles a similaridade deixa de separar assunto.
    """

    if papel == "document":
        texto = corpo_para_busca(texto)
    else:
        texto = texto.strip()
    if "e5" in modelo.lower():
        prefixo = "query" if papel == "query" else "passage"
        return f"{prefixo}: {texto}"
    return texto


class SentenceTransformerEmbedder:
    """Modelo multilíngue local, sem API paga de embeddings.

    O padrão na nuvem é `intfloat/multilingual-e5-small`: o mesmo tipo de
    busca do e5-base, com arquivo de cerca de 470 MB em vez de 1,1 GB.
    O vetor do artigo não inclui a rubrica (título, capítulo, seção), que
    continua visível na resposta.
    """

    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir or (repo_root() / "data" / "cache")
        self._model: object | None = None

    def warmup(self) -> None:
        """Carrega os pesos uma vez. O índice dos artigos pode já estar em disco."""

        self._load_model()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.embed([preparar_texto(text, "document", self.model_name) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([preparar_texto(text, "query", self.model_name)])[0]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        cached = self._read_cache(texts)
        if cached is not None:
            return cached
        vectors = self._encode(texts)
        self._write_cache(texts, vectors)
        return vectors

    def _encode(self, texts: list[str]) -> np.ndarray:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        model = self._load_model()
        vectors = model.encode(  # type: ignore[attr-defined]
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _load_model(self) -> object:
        if self._model is None:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            try:
                import torch

                torch.set_num_threads(1)
            except Exception:
                pass
        return self._model

    def _cache_file(self, texts: list[str]) -> Path:
        digest = hashlib.sha256(self.model_name.encode("utf-8"))
        for text in texts:
            digest.update(b"\0")
            digest.update(text.encode("utf-8"))
        return self.cache_dir / f"{digest.hexdigest()[:16]}.npy"

    def _read_cache(self, texts: list[str]) -> np.ndarray | None:
        path = self._cache_file(texts)
        if not path.exists():
            return None
        vectors = np.load(path)
        if vectors.shape[0] != len(texts):
            return None
        return np.asarray(vectors, dtype=np.float32)

    def _write_cache(self, texts: list[str], vectors: np.ndarray) -> None:
        path = self._cache_file(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
