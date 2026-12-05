"""Estruturas do CDC usado pelo recuperador e pela interface."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Alinea:
    """Alínea de um inciso (a, b, c...)."""

    rotulo: str
    texto: str


@dataclass
class Inciso:
    """Inciso de um caput ou de um parágrafo."""

    rotulo: str
    texto: str
    alineas: list[Alinea] = field(default_factory=list)


@dataclass
class Paragrafo:
    """Parágrafo de um artigo (parágrafo único ou § n)."""

    rotulo: str
    texto: str
    incisos: list[Inciso] = field(default_factory=list)


@dataclass
class Artigo:
    """Um artigo do CDC, unidade de recuperação (chunk)."""

    numero: str
    rotulo: str
    caput: str
    incisos: list[Inciso] = field(default_factory=list)
    paragrafos: list[Paragrafo] = field(default_factory=list)
    complementos: list[str] = field(default_factory=list)
    titulo: str | None = None
    capitulo: str | None = None
    secao: str | None = None
    texto: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "numero": self.numero,
            "rotulo": self.rotulo,
            "titulo": self.titulo,
            "capitulo": self.capitulo,
            "secao": self.secao,
            "caput": self.caput,
            "incisos": [_inciso_dict(inciso) for inciso in self.incisos],
            "paragrafos": [_paragrafo_dict(paragrafo) for paragrafo in self.paragrafos],
            "complementos": list(self.complementos),
            "texto": self.texto,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Artigo:
        incisos = [_inciso_from(item) for item in _as_list(data.get("incisos"))]
        paragrafos = [_paragrafo_from(item) for item in _as_list(data.get("paragrafos"))]
        complementos = [str(item) for item in _as_list(data.get("complementos"))]
        artigo = cls(
            numero=str(data["numero"]),
            rotulo=str(data.get("rotulo") or f"Art. {data['numero']}"),
            caput=str(data.get("caput") or ""),
            incisos=incisos,
            paragrafos=paragrafos,
            complementos=complementos,
            titulo=_optional_str(data.get("titulo")),
            capitulo=_optional_str(data.get("capitulo")),
            secao=_optional_str(data.get("secao")),
            texto=str(data.get("texto") or ""),
        )
        if not artigo.texto:
            artigo.texto = render_texto(artigo)
        return artigo


@dataclass
class TrechoRecuperado:
    """Artigo devolvido pelo índice, com a similaridade de cosseno."""

    artigo: Artigo
    score: float


@dataclass
class Resposta:
    """Resposta mostrada na interface."""

    pergunta: str
    texto: str
    citacoes: list[TrechoRecuperado]
    cobre_o_tema: bool
    aviso: str


def render_texto(artigo: Artigo) -> str:
    """Monta o texto plano usado no embedding e na citação."""

    linhas: list[str] = []
    for contexto in (artigo.titulo, artigo.capitulo, artigo.secao):
        if contexto:
            linhas.append(contexto)
    linhas.append(f"{artigo.rotulo}. {artigo.caput}".strip())
    linhas.extend(_render_incisos(artigo.incisos))
    for paragrafo in artigo.paragrafos:
        linhas.append(f"{paragrafo.rotulo}. {paragrafo.texto}".strip())
        linhas.extend(_render_incisos(paragrafo.incisos))
    linhas.extend(artigo.complementos)
    return "\n".join(linha for linha in linhas if linha).strip()


def _render_incisos(incisos: list[Inciso]) -> list[str]:
    linhas: list[str] = []
    for inciso in incisos:
        linhas.append(f"{inciso.rotulo} - {inciso.texto}".strip())
        for alinea in inciso.alineas:
            linhas.append(f"{alinea.rotulo}) {alinea.texto}".strip())
    return linhas


def _inciso_dict(inciso: Inciso) -> dict[str, object]:
    return {
        "rotulo": inciso.rotulo,
        "texto": inciso.texto,
        "alineas": [{"rotulo": alinea.rotulo, "texto": alinea.texto} for alinea in inciso.alineas],
    }


def _paragrafo_dict(paragrafo: Paragrafo) -> dict[str, object]:
    return {
        "rotulo": paragrafo.rotulo,
        "texto": paragrafo.texto,
        "incisos": [_inciso_dict(inciso) for inciso in paragrafo.incisos],
    }


def _inciso_from(data: object) -> Inciso:
    item = _as_dict(data)
    return Inciso(
        rotulo=str(item.get("rotulo") or ""),
        texto=str(item.get("texto") or ""),
        alineas=[
            Alinea(rotulo=str(alinea.get("rotulo") or ""), texto=str(alinea.get("texto") or ""))
            for alinea in (_as_dict(raw) for raw in _as_list(item.get("alineas")))
        ],
    )


def _paragrafo_from(data: object) -> Paragrafo:
    item = _as_dict(data)
    return Paragrafo(
        rotulo=str(item.get("rotulo") or ""),
        texto=str(item.get("texto") or ""),
        incisos=[_inciso_from(raw) for raw in _as_list(item.get("incisos"))],
    )


def _as_list(value: object) -> list[object]:
    if isinstance(value, list):
        return value
    return []


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return value
    return {}


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
