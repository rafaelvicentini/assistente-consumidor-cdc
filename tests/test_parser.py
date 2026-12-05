"""O parser não usa rede: lê o HTML local e o recorte de teste."""

from __future__ import annotations

import ssl
from pathlib import Path

from assistente_cdc.corpus import html_path, load_artigos
from assistente_cdc.models import render_texto
from assistente_cdc.parser import parse_cdc_file, parse_cdc_html, planalto_ssl_context

FIXTURE = Path(__file__).parent / "fixtures" / "cdc_mini.html"
ESPERADOS = (
    [str(numero) for numero in range(1, 120)]
    + ["42-A"]
    + [f"54-{letter}" for letter in "ABCDEFG"]
    + [f"104-{letter}" for letter in "ABC"]
)


def test_contexto_ssl_do_planalto_e_tls_12() -> None:
    context = planalto_ssl_context()
    assert context.minimum_version == ssl.TLSVersion.TLSv1_2
    assert context.maximum_version == ssl.TLSVersion.TLSv1_2


def test_remove_texto_riscado_e_preserva_ordinal() -> None:
    artigos = parse_cdc_html(FIXTURE.read_text(encoding="utf-8"))
    por_numero = {artigo.numero: artigo for artigo in artigos}

    assert list(por_numero) == ["1", "2", "3"]
    assert "revogad" not in por_numero["1"].texto.lower()
    assert "Artigo inteiro revogado" not in por_numero["1"].texto

    segundo = por_numero["2"]
    assert segundo.caput == "Parte vigente continua."
    assert "revogada" not in segundo.texto
    assert segundo.paragrafos[0].rotulo == "§ 1º"
    assert segundo.paragrafos[0].texto == "Parágrafo mantido com ordinal."
    assert segundo.paragrafos[0].incisos[0].rotulo == "I"
    assert segundo.paragrafos[0].incisos[0].alineas[0].rotulo == "a"
    assert segundo.titulo == "TÍTULO I Dos Direitos do Consumidor"

    terceiro = por_numero["3"]
    assert terceiro.caput == "Caput com nota."
    assert "Redação" not in terceiro.texto
    assert "Vigência" not in terceiro.texto
    assert terceiro.incisos[0].rotulo == "II"
    assert terceiro.secao == "SEÇÃO I Da Oferta"
    assert "COLLOR" not in terceiro.texto
    assert "Brasília" not in terceiro.texto


def test_corpus_tem_os_130_artigos_do_cdc() -> None:
    artigos = load_artigos()
    numeros = [artigo.numero for artigo in artigos]

    assert len(artigos) == 130
    assert numeros == sorted(ESPERADOS, key=_chave)
    assert len(numeros) == len(set(numeros))


def test_json_bate_com_o_html_local() -> None:
    do_html = parse_cdc_file(html_path())
    do_json = load_artigos()

    assert [artigo.numero for artigo in do_html] == [artigo.numero for artigo in do_json]
    assert [artigo.texto for artigo in do_html] == [artigo.texto for artigo in do_json]
    assert all(artigo.texto == render_texto(artigo) for artigo in do_json)


def test_artigos_de_referencia_conservam_caput_paragrafos_e_incisos() -> None:
    por_numero = {artigo.numero: artigo for artigo in load_artigos()}

    arrependimento = por_numero["49"]
    assert "7 dias" in arrependimento.caput
    assert "fora do estabelecimento" in arrependimento.caput
    assert arrependimento.paragrafos[0].rotulo == "Parágrafo único"
    assert "arrependimento" in arrependimento.paragrafos[0].texto
    assert "Proteção Contratual" in (arrependimento.capitulo or "")

    vicio = por_numero["18"]
    assert "vícios de qualidade ou quantidade" in vicio.caput
    assert [paragrafo.rotulo for paragrafo in vicio.paragrafos] == [
        "§ 1º",
        "§ 2º",
        "§ 3º",
        "§ 4º",
        "§ 5º",
        "§ 6º",
    ]
    assert [inciso.rotulo for inciso in vicio.paragrafos[0].incisos] == ["I", "II", "III"]
    assert "substituição do produto" in vicio.paragrafos[0].incisos[0].texto

    cobranca = por_numero["42"]
    assert "constrangimento" in cobranca.caput
    assert "dobro" in cobranca.paragrafos[0].texto

    politica = por_numero["4"]
    inciso_ii = next(inciso for inciso in politica.incisos if inciso.rotulo == "II")
    assert [alinea.rotulo for alinea in inciso_ii.alineas] == ["a", "b", "c", "d"]

    assert "superendividamento" in por_numero["54-A"].caput.lower()
    assert por_numero["42-A"].secao == "SEÇÃO V Da Cobrança de Dívidas"
    assert "COLLOR" not in por_numero["119"].texto
    assert all("Redação dada" not in artigo.texto for artigo in por_numero.values())


def _chave(numero: str) -> tuple[int, str]:
    base, _, suffix = numero.partition("-")
    return int(base), suffix
