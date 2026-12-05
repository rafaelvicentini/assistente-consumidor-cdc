"""Índice de embeddings já calculado, para não vetorizar os 130 artigos no boot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from assistente_cdc.corpus import repo_root
from assistente_cdc.rag.embeddings import preparar_texto


def indice_dir() -> Path:
    return repo_root() / "data" / "indice"


def fingerprint(modelo: str, textos: list[str]) -> str:
    """Hash do modelo e do texto que de fato entra no embedding."""

    digest = hashlib.sha256(modelo.encode("utf-8"))
    for texto in textos:
        preparado = preparar_texto(texto, "document", modelo)
        digest.update(b"\0")
        digest.update(preparado.encode("utf-8"))
    return digest.hexdigest()


def load_vectors(modelo: str, textos: list[str], directory: Path) -> np.ndarray | None:
    manifest_path = directory / "manifest.json"
    matrix_path = directory / "embeddings.npy"
    if not manifest_path.is_file() or not matrix_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model") != modelo or manifest.get("sha256") != fingerprint(modelo, textos):
        return None
    vectors = np.load(matrix_path)
    if vectors.ndim != 2 or vectors.shape[0] != len(textos):
        return None
    return np.asarray(vectors, dtype=np.float32)


def save_vectors(modelo: str, textos: list[str], vectors: np.ndarray, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(vectors, dtype=np.float32)
    np.save(directory / "embeddings.npy", matrix)
    manifest = {
        "model": modelo,
        "sha256": fingerprint(modelo, textos),
        "artigos": len(textos),
        "dim": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
