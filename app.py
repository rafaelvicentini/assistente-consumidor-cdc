"""Interface em português para perguntar ao CDC."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from assistente_cdc.assistant import responder
from assistente_cdc.config import load_settings
from assistente_cdc.corpus import load_artigos
from assistente_cdc.llm import GrokClient
from assistente_cdc.rag.embeddings import SentenceTransformerEmbedder, corpo_para_busca
from assistente_cdc.rag.retriever import Retriever
from assistente_cdc.rag.store import indice_dir

EXEMPLOS = [
    "Comprei um produto pela internet e me arrependi em cinco dias. Posso desistir?",
    "O produto veio com vício de qualidade. Quais são as alternativas do consumidor?",
    "Fui cobrado a mais na fatura. Tenho direito à devolução em dobro?",
]


def main() -> None:
    st.set_page_config(
        page_title="Assistente do Consumidor",
        page_icon="⚖️",
        layout="wide",
    )
    _css()
    settings = load_settings()

    st.markdown(
        """
        <div class="hero">
          <p class="eyebrow">Lei nº 8.078/1990 · construído com o Grok</p>
          <h1>Assistente do Consumidor</h1>
          <p class="lead">Perguntas de consumo respondidas somente com o Código de Defesa do
          Consumidor. Cada resposta aponta os artigos usados.</p>
        </div>
        <div class="aviso">Esta ferramenta não é consulta jurídica e não substitui um advogado,
        o Procon, a Defensoria Pública ou o Ministério Público.</div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Como esta resposta é feita")
        st.markdown(
            "O texto dos **130 artigos** do CDC é recuperado por similaridade "
            "e enviado ao **Grok**, que só pode usar esse trecho."
        )
        st.caption(f"Modelo de geração: `{settings.xai_model}`")
        st.caption(f"Embeddings locais: `{settings.embedding_model.split('/')[-1]}`")
        st.caption(f"Até {settings.top_k} artigos, com similaridade mínima de {settings.min_score:.1%}.")
        feitas = int(st.session_state.get("consultas_grok", 0))
        st.caption(f"Perguntas ao Grok nesta sessão: {feitas} de {settings.limite_sessao}.")
        if not settings.xai_api_key:
            st.warning("Defina XAI_API_KEY em .streamlit/secrets.toml ou no arquivo .env.")

    if "pergunta" not in st.session_state:
        st.session_state.pergunta = ""

    st.text_area("Qual é a sua dúvida?", key="pergunta", height=120, placeholder=EXEMPLOS[0])
    st.caption("Exemplos")
    columns = st.columns(3)
    for column, exemplo in zip(columns, EXEMPLOS, strict=True):
        with column:
            st.button(
                exemplo,
                on_click=_usar_exemplo,
                args=(exemplo,),
                width="stretch",
                wrap=True,
            )

    consultar = st.button("Consultar o CDC", type="primary") or st.session_state.pop("disparar", False)
    if not consultar:
        return
    pergunta = st.session_state.pergunta.strip()
    if not pergunta:
        st.warning("Escreva uma pergunta para consultar o CDC.")
        return
    if settings.xai_api_key and int(st.session_state.get("consultas_grok", 0)) >= settings.limite_sessao:
        st.warning(
            f"Limite de {settings.limite_sessao} perguntas ao Grok nesta sessão. "
            "Recarregue a página para continuar. O limite protege o crédito da API "
            "quando o aplicativo está aberto ao público."
        )
        return

    with st.spinner("Buscando os artigos e consultando o Grok..."):
        retriever = _retriever(settings.embedding_model, str(settings.artigos_path), str(indice_dir()))
        cliente = (
            GrokClient(settings.xai_api_key, settings.xai_model, settings.xai_base_url)
            if settings.xai_api_key
            else None
        )
        try:
            resposta = responder(
                pergunta,
                retriever,
                cliente,
                top_k=settings.top_k,
                min_score=settings.min_score,
            )
        except Exception as exc:  # erro de rede ou da API; a chave não entra na mensagem
            st.error(f"Não foi possível gerar a resposta com o Grok. {exc}")
            return
        if resposta.cobre_o_tema and settings.xai_api_key:
            st.session_state.consultas_grok = int(st.session_state.get("consultas_grok", 0)) + 1

    st.subheader("Resposta")
    st.markdown(resposta.texto.replace("\n", "\n\n"))
    if not resposta.citacoes:
        return

    st.subheader("Artigos usados")
    for trecho in resposta.citacoes:
        artigo = trecho.artigo
        contexto = " · ".join(parte for parte in (artigo.capitulo, artigo.secao) if parte)
        titulo = f"{artigo.rotulo}  ·  relevância {trecho.score:.0%}"
        with st.expander(titulo):
            if contexto:
                st.caption(contexto)
            st.markdown(corpo_para_busca(artigo.texto).replace("\n", "\n\n"))


def _usar_exemplo(texto: str) -> None:
    st.session_state.pergunta = texto
    st.session_state.disparar = True


@st.cache_resource(show_spinner="Preparando o índice do CDC. Na primeira vez o modelo de embeddings é baixado.")
def _retriever(model_name: str, artigos_path: str, indice: str) -> Retriever:
    artigos = load_artigos(Path(artigos_path))
    embedder = SentenceTransformerEmbedder(model_name)
    retriever = Retriever.build(artigos, embedder, indice_dir=Path(indice))
    embedder.warmup()
    return retriever


def _css() -> None:
    st.markdown(
        """
        <style>
          .hero h1 { margin: 0 0 .2rem 0; letter-spacing: -0.03em; }
          .eyebrow { text-transform: uppercase; letter-spacing: .12em;
                     font-size: .78rem; color: #0B3A4A; margin-bottom: .2rem; }
          .lead { font-size: 1.05rem; color: #24323a; max-width: 42rem; }
          .aviso { background: #F4E8D4; border-left: 4px solid #8A5A12;
                   padding: .8rem 1rem; margin: .5rem 0 1.2rem 0; }
          div[data-testid="stButton"] button { white-space: normal; height: auto;
                   text-align: left; }
        </style>
        """,
        unsafe_allow_html=True,
    )


main()
