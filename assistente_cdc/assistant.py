"""Junta a recuperação dos artigos e a geração com o Grok."""

from __future__ import annotations

from assistente_cdc.llm import ChatClient
from assistente_cdc.models import Resposta, TrechoRecuperado
from assistente_cdc.rag.retriever import Retriever

AVISO = (
    "Aviso: esta resposta é apenas informativa, foi gerada com o modelo Grok "
    "e não constitui aconselhamento jurídico. Para o seu caso concreto, consulte "
    "um advogado ou um órgão de defesa do consumidor, como o Procon, a Defensoria "
    "Pública ou o Ministério Público."
)

_NAO_COBRE = (
    "Não encontrei no Código de Defesa do Consumidor (Lei nº 8.078/1990) um artigo "
    "que trate diretamente dessa pergunta. O CDC pode não cobrir o tema, ou a "
    "resposta pode depender de outra norma. Não vou inventar um fundamento."
)

_SYSTEM = """Você explica dúvidas de consumo somente com o Código de Defesa do Consumidor \
(Lei nº 8.078/1990). Regras:
- Use apenas os artigos do contexto. Não invente artigo, prazo, súmula ou jurisprudência.
- Cite cada artigo de que você efetivamente usar, no formato "Art. 49" (com o número real).
- Se os artigos não responderem à pergunta, diga com clareza que o CDC não trata desse assunto.
- Escreva em português do Brasil, em linguagem acessível, sem dar parecer sobre um caso concreto.
- Não diga que isto é aconselhamento jurídico. O aplicativo acrescenta o aviso legal."""


def responder(
    pergunta: str,
    retriever: Retriever,
    cliente: ChatClient | None,
    top_k: int = 4,
    min_score: float = 0.845,
) -> Resposta:
    """Responde uma pergunta. Sem artigos próximos o bastante, não chama o modelo."""

    pergunta = pergunta.strip()
    trechos = retriever.search(pergunta, k=top_k) if pergunta else []
    if not trechos or trechos[0].score < min_score:
        return Resposta(
            pergunta=pergunta,
            texto=f"{_NAO_COBRE}\n\n{AVISO}",
            citacoes=[],
            cobre_o_tema=False,
            aviso=AVISO,
        )
    if cliente is None:
        fontes = "; ".join(trecho.artigo.rotulo for trecho in trechos)
        return Resposta(
            pergunta=pergunta,
            texto=(
                "A chave XAI_API_KEY não está definida, então o Grok não foi chamado. "
                f"Estes artigos do CDC tratam do tema: {fontes}.\n\n{AVISO}"
            ),
            citacoes=trechos,
            cobre_o_tema=True,
            aviso=AVISO,
        )
    gerado = cliente.complete(_SYSTEM, _mensagem(pergunta, trechos))
    texto = _com_citacoes(gerado, trechos)
    if AVISO not in texto:
        texto = f"{texto}\n\n{AVISO}"
    return Resposta(
        pergunta=pergunta,
        texto=texto,
        citacoes=trechos,
        cobre_o_tema=True,
        aviso=AVISO,
    )


def _mensagem(pergunta: str, trechos: list[TrechoRecuperado]) -> str:
    blocos = []
    for trecho in trechos:
        corpo = trecho.artigo.texto
        if len(corpo) > 4500:
            corpo = corpo[:4500].rstrip() + "\n[texto do artigo truncado]"
        blocos.append(f"--- {trecho.artigo.rotulo} ---\n{corpo}")
    contexto = "\n\n".join(blocos)
    return f"Contexto do CDC:\n\n{contexto}\n\nPergunta:\n{pergunta}"


def _com_citacoes(gerado: str, trechos: list[TrechoRecuperado]) -> str:
    texto = gerado.strip()
    fontes = "; ".join(trecho.artigo.rotulo for trecho in trechos)
    rodape = f"Base no CDC: {fontes}."
    if rodape not in texto:
        texto = f"{texto}\n\n{rodape}"
    return texto
