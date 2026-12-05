"""Índice exato em numpy. 130 artigos não pedem um índice aproximado."""

from __future__ import annotations

import numpy as np


class NumpyIndex:
    """Similaridade de cosseno entre vetores já armazenados por linha."""

    def __init__(self, embeddings: np.ndarray) -> None:
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("os embeddings precisam ser uma matriz (n, d)")
        self.embeddings = _normalize_rows(matrix)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.embeddings.size == 0 or k <= 0:
            return []
        vector = _normalize_rows(np.asarray(query, dtype=np.float32).reshape(1, -1))[0]
        if vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError("a consulta e o índice têm dimensões diferentes")
        scores = self.embeddings @ vector
        limit = min(k, scores.shape[0])
        best = np.argpartition(-scores, limit - 1)[:limit]
        ordered = best[np.argsort(-scores[best])]
        return [(int(index), float(scores[index])) for index in ordered]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)
