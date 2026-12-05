# Assistente do Consumidor (CDC)

## Demo online

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rafaelvicentini-assistente-consumidor-cdc-app-it0ga4.streamlit.app/)

A demo pública está em [rafaelvicentini-assistente-consumidor-cdc-app-it0ga4.streamlit.app](https://rafaelvicentini-assistente-consumidor-cdc-app-it0ga4.streamlit.app/). Cada sessão do navegador pode fazer até 8 perguntas ao Grok.

Assistente que responde dúvidas de consumo **somente com o Código de Defesa do Consumidor** (Lei nº 8.078/1990). A resposta cita o artigo usado, por exemplo `Art. 49`, e diz quando o CDC não trata da pergunta.

A geração é feita com o **Grok**, pela API da xAI. A busca nos artigos roda na sua máquina, com um modelo de embeddings em português, sem API paga de vetores.

Isto não é consulta jurídica. O texto explica o que a lei diz e não substitui advogado, Procon, Defensoria Pública ou Ministério Público.

## Como funciona

Cada artigo vira um bloco só: número, caput, incisos, alíneas e parágrafos. A pergunta é comparada a esses blocos. Os artigos mais próximos entram no prompt do Grok, que responde em português e cita a base. Se nenhum artigo chega na similaridade mínima, o aplicativo não chama o modelo e informa que o CDC não cobre a pergunta.

```mermaid
flowchart TD
    html["data/cdc.html<br/>compilado do Planalto"] --> parser["scripts/parse_cdc.py<br/>remove o texto riscado"]
    parser --> json["data/cdc_artigos.json<br/>130 artigos"]
    json --> emb["e5-small multilíngue<br/>índice já calculado"]
    emb --> idx["Índice numpy<br/>similaridade de cosseno"]
    pergunta["Pergunta no Streamlit"] --> retriever["Recuperador"]
    idx --> retriever
    retriever --> contexto["Artigos citados no prompt"]
    contexto --> grok["API do Grok<br/>https://api.x.ai/v1"]
    grok --> resposta["Resposta com Art. N<br/>e aviso de que não é consulta"]
```

### Por que este índice

O embedding é o [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small), da biblioteca `sentence-transformers`. É um modelo de busca multilíngue, com português. O código acrescenta os prefixos `query:` e `passage:`, do jeito que essa família foi treinada.

O e5-base separa um pouco melhor os temas, mas o arquivo dele tem cerca de 1,1 GB e, somado ao PyTorch, passa fácil do teto de memória do Streamlit Community Cloud (cerca de 2,7 GB). O e5-small ocupa cerca de 470 MB em disco. Nas perguntas de exemplo ele ainda devolve primeiro o Art. 49, o Art. 18, o Art. 42 e o Art. 12. O corte padrão é 0,845: na medição, a pergunta de consumo mais fraca ficou em 0,852 e a pergunta fora do CDC mais alta (habeas corpus) em 0,839. A folga é pequena. Se trocar o modelo, meça de novo o `CDC_MIN_SCORE`.

O MiniLM multilíngue é mais leve ainda, mas neste corpus a nota dele não separa uma pergunta do CDC de uma pergunta fora do tema.

Os 130 vetores já estão em `data/indice/`. Na nuvem a pergunta é a única coisa vetorizada; o processador gratuito não reprocessa a lei a cada boot. Título, capítulo e seção continuam no texto mostrado e no prompt. Eles saem do vetor, porque se repetem em dezenas de artigos.

O índice é uma matriz numpy com similaridade de cosseno. São 130 blocos. Nesse tamanho, a busca exata é simples e não pede FAISS nem Chroma. Para regerar o arquivo depois de mudar a lei:

```bash
python scripts/build_index.py
```

O modelo de geração padrão é `grok-4.7`, o identificador atual na [documentação da xAI](https://docs.x.ai/developers/quickstart). Dá para trocar por `XAI_MODEL` sem mexer no código. O cliente é o SDK da OpenAI apontando para `https://api.x.ai/v1`.

## Base legal

O HTML em `data/cdc.html` é o compilado oficial:

[https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm](https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm)

O Planalto só completa o download em **TLS 1.2**. `scripts/parse_cdc.py` abre a conexão com esse protocolo. O parser descarta dispositivo revogado marcado com `<strike>`, `<del>`, `text-decoration: line-through` ou `<s>`. O ordinal `º` às vezes vem dentro de `<s>` por um artefato do HTML antigo; esse caso é mantido. Notas de atualização (`Redação dada`, `Incluído pela`, `Vigência`) também saem, porque não são o texto da norma.

O JSON tem 130 artigos: 1 a 119, mais 42-A, 54-A a 54-G e 104-A a 104-C.

Para baixar de novo e regenerar:

```bash
python scripts/parse_cdc.py --download
```

Sem `--download`, o script só relê o HTML que já está em `data/`.

## Como rodar

Requer Python 3.12, a mesma versão do `runtime.txt` usado na nuvem.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest
cp .env.example .env
```

O `requirements.txt` pede o PyTorch só de CPU. É a mesma instalação da nuvem e evita a roda com CUDA, que passa de 2 GB. Edite `.env` e coloque a chave em `XAI_API_KEY`. O arquivo `.env` fica de fora do Git. Na nuvem a chave vai em `.streamlit/secrets.toml`, que também fica de fora.

```bash
pytest
streamlit run app.py
```

Na primeira pergunta o modelo de embeddings é baixado (cerca de 470 MB). Os vetores dos artigos já estão no repositório. Sem a chave, a tela ainda mostra os artigos recuperados e avisa que o Grok não foi chamado. Cada sessão do navegador pode fazer até 8 perguntas ao Grok (`CDC_LIMITE_SESSAO`).

## Publicar no Streamlit Community Cloud

O aplicativo público sai do branch `main`, com o arquivo `app.py` na raiz. A versão de Python está em `runtime.txt` (`python-3.12`).

1. Entre em [share.streamlit.io](https://share.streamlit.io) com a conta GitHub.
2. Crie um app apontando para este repositório, branch `main` e arquivo principal `app.py`.
3. Em Advanced settings, confira a versão Python 3.12.
4. Em Secrets, cole o conteúdo de `.streamlit/secrets.toml.example` e troque `XAI_API_KEY` pela chave real. Os nomes são `XAI_API_KEY`, `XAI_MODEL`, `XAI_BASE_URL`, `CDC_TOP_K`, `CDC_MIN_SCORE`, `EMBEDDING_MODEL` e `CDC_LIMITE_SESSAO`.
5. Publique. O primeiro boot baixa o e5-small. As visitas seguintes usam o índice que já está no Git.

Defina um teto de gasto em [console.x.ai](https://console.x.ai). Quem abrir o link público gasta o crédito dessa chave. O limite de 8 perguntas por sessão reduz o estrago, mas não substitui o teto da conta. Não coloque a chave no Git.

Se a lei mudar, rode `python scripts/build_index.py` e suba o `data/indice` novo junto com o JSON.

### Variáveis

| Variável | Padrão | Função |
| --- | --- | --- |
| `XAI_API_KEY` | vazio | chave da API |
| `XAI_MODEL` | `grok-4.7` | modelo de geração |
| `XAI_BASE_URL` | `https://api.x.ai/v1` | endpoint compatível com o cliente OpenAI |
| `CDC_TOP_K` | `4` | artigos enviados ao modelo |
| `CDC_MIN_SCORE` | `0.845` | cosseno mínimo para tratar a pergunta |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | modelo local de embeddings |
| `CDC_LIMITE_SESSAO` | `8` | perguntas ao Grok por sessão do navegador |

## Perguntas para experimentar

- Comprei um produto pela internet e me arrependi em cinco dias. Posso desistir? O ponto de partida é o **Art. 49** (contratação fora do estabelecimento e direito de arrependimento).
- O produto veio com vício de qualidade. Quais são as alternativas do consumidor? O primeiro artigo é o **Art. 18** (troca, restituição do valor ou abatimento do preço).
- Produto com defeito. A palavra que a lei usa em "defeito" leva ao **Art. 12**, sobre o dano causado pelo produto. Não é o mesmo que o vício do art. 18.
- Fui cobrado a mais na fatura. Tenho direito à devolução em dobro? A repetição do indébito está no parágrafo único do **Art. 42**.

## Limitações

- A base é a lei seca do CDC. Não entram jurisprudência, súmulas, decretos regulamentares nem leis vizinhas, como o Marco Civil ou a LGPD.
- O recuperador escolhe artigos por semelhança de texto. Uma pergunta cotidiana pode cair no artigo vizinho. O caso clássico é chamar de defeito o que a lei trata como vício, ou a busca trazer junto o art. 70, que é crime, quando a pessoa só quer saber o que exigir da loja.
- Não calcula prazo a partir de uma data. Os arts. 26 e 27 estão na base, mas não há calendário.
- Não lê contrato, foto de produto nem documento anexado.
- O compilado do Planalto muda. Se a lei for alterada, é preciso baixar o HTML de novo e rodar o parser.
- O limiar de similaridade pode recusar uma pergunta bem feita com outras palavras, ou deixar passar um tema só parecido.
- A resposta pode estar errada mesmo citando um artigo. Confira o texto na própria tela antes de agir.

## Roteiro

- Calculadora dos prazos de decadência e prescrição (arts. 26 e 27), com a data do recebimento ou do conhecimento do dano.
- Revisão de cláusula contratual à luz do art. 51, com o trecho marcado e o inciso correspondente.
- API em FastAPI para a mesma pergunta, ao lado do Streamlit.
- Conjunto de avaliação: perguntas com o artigo esperado, para medir se uma troca de modelo ou de limiar melhorou.
- A publicação no Streamlit Community Cloud está descrita acima. O que falta no roteiro é o que vem depois dela.

## Testes

`pytest` cobre o parser e a recuperação. Não há rede, nem chamada ao Grok: o cliente de geração entra nos testes como um dublê. O modelo de embeddings também não é baixado. O ranking dos testes usa um embedder de palavras só para verificar se a pergunta certa encontra o artigo certo.

## Layout

```
app.py                      interface Streamlit, arquivo principal da nuvem
runtime.txt                 Python 3.12 no Community Cloud
requirements.txt            dependências, com torch só de CPU
assistente_cdc/             parser, corpus, índice, cliente do Grok
scripts/parse_cdc.py        HTML do Planalto para JSON
scripts/build_index.py      regera data/indice
data/cdc.html               compilado oficial
data/cdc_artigos.json       um registro por artigo
data/indice/                embeddings já calculados
tests/                      parser, índice e resposta simulada
```
