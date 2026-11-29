# CD II · Projeto Final · Equipe 2 · STREAM

Projeto final de **FACOM32701 – Ciência de Dados II** (UFU, 2º semestre de 2026): agrupamento em *data streams* com o algoritmo **STREAM** (k-means por blocos com centros ponderados).

> **Pergunta central:** quanto de qualidade se perde, e quanto de memória e tempo se ganha, ao trocar o k-means batch pelo STREAM? As propriedades teóricas do algoritmo se confirmam de forma empírica?

## Equipe (código do grupo: Equipe 2)

| Nome | Matrícula |
| --- | --- |
| _preencher_ | _preencher_ |
| _preencher_ | _preencher_ |
| _preencher_ | _preencher_ |
| _preencher_ | _preencher_ |

## Tema

| Item | Definição |
| --- | --- |
| Algoritmo implementado | STREAM (k-means por blocos com centros ponderados) |
| Referência para validação | River `STREAMKMeans` (ou StreamKM++) |
| Baseline batch | k-means (scikit-learn) |
| Parâmetro do Experimento 2 | tamanho do bloco |

## Estrutura

```text
src/facom_stream.py   implementação própria do STREAM (learn_one / predict_one)
notebooks/            pipeline completo, executável do início ao fim
resultados/           tabelas e gráficos gerados pelo notebook
docs/                 slides e relatório (PDF)
docs/enunciado/       roteiro oficial do projeto (PDF do professor)
CLAUDE.md             guia do time: regras, checklist completo e pendências
```

> **Time:** antes de pegar qualquer tarefa, leia o [`CLAUDE.md`](CLAUDE.md).

## Bases de dados

- **Real:** _definir_ (Covertype, KDD Cup 99 10%, Elec2, Insects ou Gas Sensor Drift)
- **Sintética:** _definir_

## Impressão digital do stream

_preencher_ (aguardando confirmação do que o professor espera neste item)

## Vídeo

_link do YouTube ou Google Drive_

## Como reproduzir

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

_Detalhar a ordem de execução quando o notebook estiver pronto._
