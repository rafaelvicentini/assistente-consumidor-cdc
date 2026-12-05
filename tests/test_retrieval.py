"""Recuperação sem rede e sem o modelo de embeddings."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np

from assistente_cdc.corpus import load_artigos
from assistente_cdc.rag.embeddings import corpo_para_busca, preparar_texto
from assistente_cdc.rag.index import NumpyIndex
from assistente_cdc.rag.retriever import Retriever

_STOPWORDS = {
    "que",
    "com",
    "para",
    "por",
    "uma",
    "uns",
    "das",
    "dos",
    "nas",
    "nos",
    "como",
    "mais",
    "seu",
    "sua",
    "seus",
    "suas",
    "este",
    "esta",
    "isso",
    "pelo",
    "pela",
    "quando",
    "sobre",
    "entre",
    "apos",
    "após",
}


class OverlapEmbedder:
    """TF-IDF local, só para o teste do ranking.

    O aplicativo usa o MiniLM. Este embedder deixa o teste independente de
    download: a primeira chamada, feita com os artigos, define o vocabulário.
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self._frozen = False

    def embed(self, texts: list[str]) -> np.ndarray:
        tokenized = [self._tokens(text) for text in texts]
        if not self._frozen:
            document_frequency: Counter[str] = Counter()
            for tokens in tokenized:
                document_frequency.update(set(tokens))
            self.vocab = {token: index for index, token in enumerate(document_frequency)}
            total = len(texts)
            self.idf = {
                token: math.log((total + 1) / (frequency + 1)) + 1
                for token, frequency in document_frequency.items()
            }
            self._frozen = True
        width = max(len(self.vocab), 1)
        matrix = np.zeros((len(texts), width), dtype=np.float32)
        for row, tokens in enumerate(tokenized):
            for token, count in Counter(tokens).items():
                column = self.vocab.get(token)
                if column is None:
                    continue
                matrix[row, column] = (1.0 + math.log(count)) * self.idf[token]
        return matrix

    def _tokens(self, text: str) -> list[str]:
        normalized = unicodedata.normalize("NFD", text.lower())
        without_accents = "".join(char for char in normalized if not unicodedata.combining(char))
        return [
            token
            for token in re.findall(r"[a-z0-9]+", without_accents)
            if len(token) > 3 and token not in _STOPWORDS
        ]


def test_e5_recebe_prefixo_e_a_rubrica_sai_do_vetor() -> None:
    bruto = "TÍTULO I Dos Direitos do Consumidor\nCAPÍTULO VI Da Proteção Contratual\nArt. 49. O consumidor pode desistir."
    assert corpo_para_busca(bruto) == "Art. 49. O consumidor pode desistir."
    assert preparar_texto(bruto, "document", "intfloat/multilingual-e5-base").startswith("passage: Art. 49.")
    assert preparar_texto("posso desistir?", "query", "intfloat/multilingual-e5-base") == "query: posso desistir?"
    assert not preparar_texto("Art. 49. texto", "document", "outro-modelo").startswith("passage:")


def test_cosseno_coloca_o_vetor_mais_proximo_primeiro() -> None:
    index = NumpyIndex(
        np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.6, 0.8],
            ],
            dtype=np.float32,
        )
    )
    hits = index.search(np.array([1.0, 0.1], dtype=np.float32), k=2)
    assert [index for index, _score in hits] == [0, 2]
    assert hits[0][1] > hits[1][1]


def test_consulta_vazia_nao_recupera_nada() -> None:
    artigos = load_artigos()[:3]
    retriever = Retriever.build(artigos, OverlapEmbedder())
    assert retriever.search("   ", k=2) == []


def test_temas_classicos_do_cdc_voltam_o_artigo_certo() -> None:
    retriever = Retriever.build(load_artigos(), OverlapEmbedder())

    arrependimento = retriever.search(
        "direito de arrependimento na compra fora do estabelecimento comercial",
        k=3,
    )
    assert arrependimento[0].artigo.numero == "49"
    assert arrependimento[0].score > arrependimento[1].score

    cobranca = retriever.search("cobrança de quantia indevida e repetição do indébito em dobro", k=3)
    assert cobranca[0].artigo.numero == "42"

    vicio = retriever.search(
        "o vício não foi sanado em trinta dias e quero a substituição do produto",
        k=3,
    )
    assert vicio[0].artigo.numero == "18"
    assert vicio[0].artigo.paragrafos[0].incisos[0].rotulo == "I"

    defeito = retriever.search("o produto tem defeito de fabricação e causou dano", k=3)
    assert defeito[0].artigo.numero == "12"
