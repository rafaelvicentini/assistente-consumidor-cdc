# Assistente do Consumidor (CDC)

Assistente que responde dúvidas de consumo **somente com o Código de Defesa do Consumidor** (Lei nº 8.078/1990). A resposta cita o artigo usado, por exemplo `Art. 49`, e diz quando o CDC não trata da pergunta.

A geração é feita com o **Grok**, pela API da xAI. A busca nos artigos roda na sua máquina, com um modelo de embeddings em português, sem API paga de vetores.

Isto não é consulta jurídica. O texto explica o que a lei diz e não substitui advogado, Procon, Defensoria Pública ou Ministério Público.

## Como funciona

Cada artigo vira um bloco só: número, caput, incisos, alíneas e parágrafos. A pergunta é comparada a esses blocos. Os artigos mais próximos entram no prompt do Grok, que responde em português e cita a base. Se nenhum artigo chega na similaridade mínima, o aplicativo não chama o modelo e informa que o CDC não cobre a pergunta.

```mermaid
flowchart TD
    html["data/cdc.html<br/>compilado do Planalto"] --> parser["scripts/parse_cdc.py<br/>remove o texto riscado"]
    parser --> json["data/cdc_artigos.json<br/>130 artigos"]
    json --> emb["e5-base multilíngue<br/>embeddings locais"]
    emb --> idx["Índice numpy<br/>similaridade de cosseno"]
    pergunta["Pergunta no Streamlit"] --> retriever["Recuperador"]
    idx --> retriever
    retriever --> contexto["Artigos citados no prompt"]
    contexto --> grok["API do Grok<br/>https://api.x.ai/v1"]
    grok --> resposta["Resposta com Art. N<br/>e aviso de que não é consulta"]
```

### Por que este índice

O embedding padrão é o [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base), da biblioteca `sentence-transformers`. É um modelo de busca multilíngue, com português, e roda na máquina. O código acrescenta os prefixos `query:` e `passage:`, do jeito que essa família foi treinada.

O candidato mais leve, `paraphrase-multilingual-MiniLM-L12-v2`, também fala português, mas neste corpus a similaridade fica espremida: uma pergunta sobre habeas corpus pode pontuar tão alto quanto a pergunta cujo artigo é o certo. Aí um corte numérico ou recusa dúvida de consumo, ou responde fora do tema. No e5-base, as perguntas de exemplo caem primeiro no artigo esperado (Art. 49, Art. 42, Art. 12) e perguntas fora do CDC ficam abaixo de cerca de 0,83, que é o corte padrão. Se trocar o modelo, meça de novo o `CDC_MIN_SCORE`.

Título, capítulo e seção continuam no texto mostrado e no prompt. Eles saem do vetor, porque se repetem em dezenas de artigos e deixam tudo parecido.

O índice é uma matriz numpy com similaridade de cosseno. São 130 blocos. Nesse tamanho, a busca exata é simples, previsível e não pede FAISS nem Chroma. Um índice aproximado não muda o resultado e ainda traria uma dependência nativa. O arquivo do e5-base tem cerca de 1,1 GB; o download acontece na primeira pergunta.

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

Requer Python 3.11 ou mais novo.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Edite `.env` e coloque a chave em `XAI_API_KEY`. O arquivo `.env` fica de fora do Git.

```bash
pytest
streamlit run app.py
```

Na primeira pergunta o modelo de embeddings é baixado (cerca de 1,1 GB, fora o PyTorch instalado com o `sentence-transformers`). Os vetores dos artigos ficam em `data/cache/`, que também não entra no Git.

Sem a chave, a tela ainda mostra os artigos recuperados e avisa que o Grok não foi chamado.

### Variáveis

| Variável | Padrão | Função |
| --- | --- | --- |
| `XAI_API_KEY` | vazio | chave da API |
| `XAI_MODEL` | `grok-4.7` | modelo de geração |
| `XAI_BASE_URL` | `https://api.x.ai/v1` | endpoint compatível com o cliente OpenAI |
| `CDC_TOP_K` | `4` | artigos enviados ao modelo |
| `CDC_MIN_SCORE` | `0.83` | cosseno mínimo para tratar a pergunta |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | modelo local de embeddings |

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
- Publicação do aplicativo, com a chave da API só no ambiente do servidor.

## Testes

`pytest` cobre o parser e a recuperação. Não há rede, nem chamada ao Grok: o cliente de geração entra nos testes como um dublê. O modelo de embeddings também não é baixado. O ranking dos testes usa um embedder de palavras só para verificar se a pergunta certa encontra o artigo certo.

## Layout

```
app.py                      interface Streamlit
assistente_cdc/             parser, corpus, índice, cliente do Grok
scripts/parse_cdc.py        HTML do Planalto para JSON
data/cdc.html               compilado oficial
data/cdc_artigos.json       um registro por artigo
tests/                      parser, índice e resposta simulada
```
