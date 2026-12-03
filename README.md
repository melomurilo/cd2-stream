# CD II · Projeto Final · Equipe 2 · STREAM

Projeto final de **FACOM32701 – Ciência de Dados II** (UFU, 2º semestre de 2026): agrupamento em *data streams* com o algoritmo **STREAM** (k-means por blocos com centros ponderados).

> **Pergunta central:** quanto de qualidade se perde, e quanto de memória e tempo se ganha, ao trocar o k-means batch pelo STREAM? As propriedades teóricas do algoritmo se confirmam de forma empírica?

## Equipe (código do grupo: Equipe 2)

| Nome | Matrícula |
| --- | --- |
| Leonardo Rodrigues de Oliveira Saraiva | 12321BSI284 |
| Matheus Nascimento Leite | 12321BSI290 |
| Murilo de Melo Barbosa Santos | 12321BSI245 |
| Vitor Costa Andrade | 12321BSI255 |

## Tema

| Item | Definição |
| --- | --- |
| Algoritmo implementado | STREAM (k-means por blocos com centros ponderados) |
| Referência para validação | River `STREAMKMeans` (ou StreamKM++) |
| Baseline batch | k-means (scikit-learn) |
| Parâmetro do Experimento 2 | tamanho do bloco |

## Estrutura

```text
src/stream_kmeans.py  implementação própria do STREAM (learn_one / predict_one), só numpy
src/facom_stream.py   construção do stream: base, limpeza, ordem de chegada, normalização incremental, impressão digital
src/avaliacao.py      protocolo de avaliação: ARI, pureza, silhueta, SSE_stream/SSE_batch, memória, objetos/s
notebooks/            pipeline completo, executável do início ao fim
resultados/           tabelas e gráficos gerados pelo notebook
docs/                 slides e relatório (PDF)
docs/enunciado/       roteiro oficial do projeto (PDF do professor)
CLAUDE.md             guia do time: regras, checklist completo e pendências
```

> **Time:** antes de pegar qualquer tarefa, leia o [`CLAUDE.md`](CLAUDE.md).

## Bases de dados

- **Real:** Forest Covertype (`sklearn.datasets.fetch_covtype`, 581.012 × 54, 7 classes), baixada automaticamente em `data/`
- **Sintética:** grupos gaussianos (`make_blobs`), com opção de drift na segunda metade

## Impressão digital do stream

SHA-256 dos objetos e rótulos na ordem de chegada (`Stream.impressao_digital` em `src/facom_stream.py`). Covertype, ordem original: `f2b3475f6456439c…` (valor completo gerado pelo notebook).

## Vídeo

Apresentação da parte teórica (Google Drive): https://drive.google.com/file/d/1TcxK5aMIe2-f_pPY2YQv8theAW6I9JK8/view?usp=sharing

## Como reproduzir

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

_Detalhar a ordem de execução quando o notebook estiver pronto._
