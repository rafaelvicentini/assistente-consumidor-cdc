"""Lê o CDC compilado do Planalto e separa um registro por artigo.

O HTML oficial marca dispositivo revogado com `<strike>`, `<del>`,
`text-decoration: line-through` ou `<s>`. Esse texto sai do corpus.
O compilado também embrulha o ordinal `º` em `<s>` por um artefato do
FrontPage; esse caso é só um marcador de ordinal e é preservado.

O site do Planalto só completa o download em TLS 1.2.
"""

from __future__ import annotations

import re
import ssl
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from assistente_cdc.models import Alinea, Artigo, Inciso, Paragrafo, render_texto

PLANATO_CDC_URL = "https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm"

_ARTIGO_RE = re.compile(r"^Art\.\s*(\d+(?:-[A-Z])?)\s*[º°]?\s*\.?\s*(.*)$")
_PARAGRAFO_RE = re.compile(r"^(Parágrafo único|§\s*\d+º?)\.?\s*(.*)$", re.IGNORECASE)
_INCISO_RE = re.compile(r"^([IVXLCDM]{1,6})\s*[-–—]\s+(.*)$")
_ALINEA_RE = re.compile(r"^([a-z])\)\s+(.*)$")
_HEADING_RE = re.compile(
    r"^(TÍTULO|TITULO|CAPÍTULO|CAPITULO|SEÇÃO|SECAO|SUBSEÇÃO|SUBSECAO)\b",
    re.IGNORECASE,
)
_EDITORIAL_RE = re.compile(
    r"\s*\((?:Incluído|Incluido|Redação dada|Redacao dada|Vigência|Vigencia|Vide|Regulamento)[^)]*\)",
    re.IGNORECASE,
)
_ORDINAL_S_RE = re.compile(r"^[º°oaª.]*$")


def planalto_ssl_context() -> ssl.SSLContext:
    """Contexto que fala com o Planalto somente em TLS 1.2."""

    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    return context


def read_html(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("cp1252", errors="replace")


def parse_cdc_html(html: str) -> list[Artigo]:
    """Converte o HTML compilado em artigos, sem o texto revogado."""

    soup = BeautifulSoup(html, "html.parser")
    _strip_revoked(soup)
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    paragrafos = [_clean_paragraph(text) for text in _paragraph_texts(soup)]
    return _articles_from_paragraphs([text for text in paragrafos if text])


def parse_cdc_file(path: Path) -> list[Artigo]:
    return parse_cdc_html(read_html(path))


def _strip_revoked(soup: BeautifulSoup) -> None:
    for tag in list(soup.find_all(["strike", "del"])):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        if not isinstance(tag, Tag):
            continue
        style = str(tag.get("style") or "").lower().replace(" ", "")
        if "line-through" in style:
            tag.decompose()
    for tag in list(soup.find_all("s")):
        inner = tag.get_text("", strip=True)
        if _ORDINAL_S_RE.fullmatch(inner or ""):
            tag.unwrap()
        else:
            tag.decompose()


def _paragraph_texts(soup: BeautifulSoup) -> list[str]:
    texts: list[str] = []
    for paragraph in soup.find_all("p"):
        for br in paragraph.find_all("br"):
            br.replace_with(" ")
        texts.append(paragraph.get_text(" ", strip=True))
    return texts


_TRAILING_NOTE_RE = re.compile(r"(?:\s+(?:Vigência|Vigencia|Regulamento))+\s*$", re.IGNORECASE)
_NOTE_ONLY_RE = re.compile(
    r"(?:(?:Regulamento|Vigência|Vigencia|Vide|Mensagem de veto)\s*)+",
    re.IGNORECASE,
)


def _clean_paragraph(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = _EDITORIAL_RE.sub("", text)
    text = _TRAILING_NOTE_RE.sub("", text)
    text = re.sub(r"§\s*(\d+)\s*[oO]\b", r"§ \1º", text)
    text = re.sub(r"(\d)\.\s*°", r"\1º", text)
    text = re.sub(r"(\d)\s*°", r"\1º", text)
    text = re.sub(r"(\d)\s+º", r"\1º", text)
    text = re.sub(r"\s+([;,.])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if _NOTE_ONLY_RE.fullmatch(text):
        return ""
    return text


def _articles_from_paragraphs(paragraphs: list[str]) -> list[Artigo]:
    context: dict[str, str | None] = {"titulo": None, "capitulo": None, "secao": None}
    heading: tuple[str, list[str]] | None = None
    artigos: list[Artigo] = []
    atual: Artigo | None = None
    inciso_atual: Inciso | None = None
    em_citacao = False

    def commit_heading() -> None:
        nonlocal heading
        if heading is None:
            return
        kind, parts = heading
        text = " ".join(part.strip() for part in parts if part.strip())
        heading = None
        if not text:
            return
        if kind == "titulo":
            context["titulo"] = text
            context["capitulo"] = None
            context["secao"] = None
        elif kind == "capitulo":
            context["capitulo"] = text
            context["secao"] = None
        else:
            context["secao"] = text

    def novo_artigo(numero: str, caput: str) -> Artigo:
        nonlocal atual, inciso_atual, em_citacao
        commit_heading()
        if atual is not None:
            atual.texto = render_texto(atual)
            artigos.append(atual)
        atual = Artigo(
            numero=numero,
            rotulo=f"Art. {numero}",
            caput=caput.strip(),
            titulo=context["titulo"],
            capitulo=context["capitulo"],
            secao=context["secao"],
        )
        inciso_atual = None
        em_citacao = False
        return atual

    for text in paragraphs:
        if text.startswith("Brasília,") or text.startswith("Este texto não substitui"):
            break
        if text in {"*", ""}:
            continue

        kind = _heading_kind(text)
        if kind:
            commit_heading()
            heading = (kind, [text])
            em_citacao = False
            continue
        if heading is not None and _is_heading_continuation(text):
            heading[1].append(text)
            continue

        if em_citacao and atual is not None:
            atual.complementos.append(text)
            if _fecha_citacao(text):
                em_citacao = False
            continue
        if _abre_citacao(text) and atual is not None:
            atual.complementos.append(text)
            em_citacao = not _fecha_citacao(text)
            inciso_atual = None
            continue

        artigo_match = _ARTIGO_RE.match(text)
        if artigo_match:
            novo_artigo(artigo_match.group(1), artigo_match.group(2))
            continue
        if atual is None:
            continue

        paragrafo_match = _PARAGRAFO_RE.match(text)
        if paragrafo_match:
            rotulo = _canonical_paragrafo(paragrafo_match.group(1))
            atual.paragrafos.append(Paragrafo(rotulo=rotulo, texto=paragrafo_match.group(2).strip()))
            inciso_atual = None
            continue

        inciso_match = _INCISO_RE.match(text)
        if inciso_match:
            inciso = Inciso(rotulo=inciso_match.group(1), texto=inciso_match.group(2).strip())
            _destino_incisos(atual).append(inciso)
            inciso_atual = inciso
            continue

        alinea_match = _ALINEA_RE.match(text)
        if alinea_match and inciso_atual is not None:
            inciso_atual.alineas.append(
                Alinea(rotulo=alinea_match.group(1), texto=alinea_match.group(2).strip())
            )
            continue

        _append_continuation(atual, inciso_atual, text)

    if atual is not None:
        atual.texto = render_texto(atual)
        artigos.append(atual)
    return artigos


def _heading_kind(text: str) -> str | None:
    match = _HEADING_RE.match(text)
    if not match:
        return None
    word = match.group(1).upper()
    if word.startswith("T"):
        return "titulo"
    if word.startswith("C"):
        return "capitulo"
    return "secao"


def _is_heading_continuation(text: str) -> bool:
    if _HEADING_RE.match(text) or _ARTIGO_RE.match(text):
        return False
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 8:
        return False
    uppercase = sum(1 for char in letters if char.isupper())
    return uppercase / len(letters) >= 0.85


def _abre_citacao(text: str) -> bool:
    return text.startswith(("\"", "“", "«"))


def _fecha_citacao(text: str) -> bool:
    stripped = text.rstrip(".")
    return stripped.endswith(("\"", "”", "»"))


def _canonical_paragrafo(label: str) -> str:
    if label.lower().startswith("par"):
        return "Parágrafo único"
    number = re.search(r"\d+", label)
    if number is None:
        return label.strip()
    return f"§ {number.group(0)}º"


def _destino_incisos(artigo: Artigo) -> list[Inciso]:
    if artigo.paragrafos:
        return artigo.paragrafos[-1].incisos
    return artigo.incisos


def _append_continuation(artigo: Artigo, inciso: Inciso | None, text: str) -> None:
    if inciso is not None and inciso.alineas:
        inciso.alineas[-1].texto = f"{inciso.alineas[-1].texto} {text}".strip()
        return
    if inciso is not None:
        inciso.texto = f"{inciso.texto} {text}".strip()
        return
    if artigo.paragrafos:
        paragrafo = artigo.paragrafos[-1]
        paragrafo.texto = f"{paragrafo.texto} {text}".strip()
        return
    artigo.caput = f"{artigo.caput} {text}".strip()
