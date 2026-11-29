# CLAUDE.md — Projeto final CD II · Equipe 2 · STREAM

Este arquivo é o guia do time (e do assistente). **Quem for pegar qualquer parte do trabalho lê isto antes.** A fonte da verdade é o roteiro do professor em [`docs/enunciado/ufu_FACOM32701-CDII-Projeto-DataStreams-v3-2s2026-Trabalho-1.pdf`](docs/enunciado/ufu_FACOM32701-CDII-Projeto-DataStreams-v3-2s2026-Trabalho-1.pdf). Se algo aqui divergir do PDF ou de um aviso do professor no Moodle, **vale o professor**, e este arquivo deve ser corrigido.

## Resumo em 30 segundos

| Item | Valor |
| --- | --- |
| Disciplina | FACOM32701 – Ciência de Dados II (UFU), prof. Marcelo Zanchetta do Nascimento |
| Equipe | **Equipe 2** (4 integrantes; grupo deferido no aviso de 16/11/2026) |
| Tema | **Tema 2 — Data Stream Clustering (STREAM)** |
| Algoritmo a implementar | STREAM: k-means por blocos com centros ponderados |
| Referência para validação | River `STREAMKMeans` (ou StreamKM++) |
| Baseline batch | k-means |
| Prazo | **02/12/2026 (qua), 23:59** — aviso do professor de 17/11 (o PDF ainda diz 30/11; vale o aviso) |
| Atraso | de 5 min até 24 h vale **50%**; mais de 24 h **não é aceito** |
| Valor | **10 pontos** (slides 4,0 · vídeo 2,0 · prática 4,0) |
| Arguição | depois da entrega, o professor chama integrantes para explicar e prever efeitos; falta de domínio **reduz a nota de todos os componentes** |

**Pergunta central (o trabalho inteiro responde a ela):** quanto de qualidade se perde, e quanto de memória e tempo se ganha, ao trocar o k-means batch pelo STREAM? As propriedades teóricas do algoritmo se confirmam de forma empírica?

**Conceitos que o roteiro manda explorar no Tema 2:**
- estratégia de dividir e conquistar com centros ponderados;
- razão **SSE_stream / SSE_batch**;
- efeito do **tamanho do bloco** na qualidade e na memória.

## Regras que não podem ser quebradas

1. **Implementação própria em Python/numpy** em `src/stream_kmeans.py`, com `learn_one(x)` e `predict_one(x)` (aprendizado incremental). **É proibido chamar o River (ou qualquer implementação pronta do STREAM) dentro desse código.** O River só aparece no notebook, para comparação.
2. **Nada de resultado inventado.** Todo número, tabela e gráfico do relatório e dos slides sai do notebook e tem que ser reproduzível.
3. **Normalização incremental:** estatísticas atualizadas só com os objetos já vistos, sem usar dados futuros.
4. **Trabalhos iguais = zero** para os dois grupos. Nada de copiar de outra equipe (há outras equipes com o Tema 2).
5. **Vídeo:** 8 a 10 min, todos aparecem com câmera ligada e explicam uma parte técnica; sem voz sintética; mínimo 720p.
6. Idioma: **português do Brasil** em tudo (código voltado ao leitor, notebook, README, relatório, slides).
7. Não versionar credenciais, tokens nem dados pessoais.

## Estrutura do repositório

```text
src/stream_kmeans.py  implementação própria do STREAM (learn_one / predict_one), só numpy
src/facom_stream.py   construção do stream: base, limpeza, ordem, normalização incremental, impressão digital
src/avaliacao.py      protocolo de avaliação (métricas por janela, memória, objetos/s)
notebooks/            pipeline completo da parte prática, executável do início ao fim
resultados/           tabelas e gráficos gerados pelo notebook
docs/enunciado/       roteiro oficial do professor (PDF)
docs/                 slides e relatório finais (PDF)
README.md             o que o professor lê no GitHub (ver seção 10 do checklist)
requirements.txt      dependências
```

## Checklist completo (siga na ordem)

Marque `[x]` ao concluir e faça commit. Entre parênteses, o trecho do roteiro que exige o item.

### 1. Organização
- [ ] Todos os 4 integrantes com acesso de escrita ao repositório (convites enviados em 29/11: matheusnleite, vitorandracosta, leo-saraiva11; cada um precisa aceitar)
- [ ] Divisão de tarefas combinada (cada um explica no vídeo uma parte técnica)
- [x] Ambiente criado (`python -m venv .venv` + `pip install -r requirements.txt`) e `import river` funcionando

### 2. Dados e pré-processamento ("Dados e Pré-processamento")
- [x] Escolher **uma base real** (escolhida: Covertype) (ao menos uma): Forest Covertype (`sklearn.datasets.fetch_covtype`), KDD Cup 99 10% (`fetch_kddcup99`, atenção à redundância), Elec2 (`river.datasets.Elec2`, drift real), Insects (`river.datasets.Insects`, vários tipos de drift) ou Gas Sensor Array Drift (UCI)
- [x] Escolher/gerar **uma base sintética** (`make_blobs`, com opção de drift)
- [x] Verificar valores faltantes e fazer a limpeza (Covertype: 0 faltantes, 0 duplicatas, 0 atributos constantes; falta mostrar no notebook)
- [x] **Justificar a ordem de chegada** dos objetos no stream (ordem original: notebook seção 1.2)
- [x] Normalização **incremental** (só objetos vistos) **e** comparação com o `StandardScaler` ajustado na base inteira (notebook seção 2)

### 3. Análise exploratória e baseline batch ("Análise Exploratória e Baseline Batch")
- [x] Estatísticas descritivas e gráficos de dispersão (notebook seção 3)
- [x] Rodar o **k-means em cada janela** e registrar **silhueta, ARI, SSE e tempo** (é a referência) (dentro de `executar_comparacao`, a cada janela de 10 mil)
- [x] Escolher a métrica de distância (Euclidiana, Manhattan ou Cosseno) **com justificativa** (Euclidiana; notebook seção 3)

### 4. Implementação e validação — Experimento 1 ("Implementação e Validação")
- [x] `src/stream_kmeans.py` completo: buffer do bloco → k-means no bloco → k centros com pesos → reagrupamento ponderado → centros finais
- [x] `learn_one(x)` e `predict_one(x)` funcionando
- [x] Rodar **a nossa versão e a do River no mesmo stream** (notebook seção 4)
- [~] Mostrar que o **ARI das duas fica dentro de uma tolerância** e **explicar as diferenças** (diferenças explicadas no notebook; o ARI entre River e nosso ficou 0,07 na Covertype e 0,78 na sintética, então a tolerância estreita NÃO foi atingida; ver pendências)

### 5. Sensibilidade — Experimento 2 ("Sensibilidade")
- [x] Variar o parâmetro principal: **tamanho do bloco** (m de 100 a 10.000; notebook seção 5)
- [x] Para cada valor, medir **qualidade, memória e tempo**

### 6. Protocolo de avaliação (comum a todos os temas)
- [x] Qualidade externa: **ARI e pureza por janela**
- [x] Qualidade interna: **silhueta por janela** e **SSE_stream / SSE_k-means-batch** na mesma janela
- [x] Recursos: **nº de centros/micro-clusters**, **pico de memória (`tracemalloc`)** e **objetos processados por segundo**

### 7. Slides — 12 slides, PDF ("Conteúdo dos slides")
- [ ] Problema que o STREAM resolve e **por que o k-means batch não atende** ao cenário de streaming
- [ ] **Modelo de stream** adotado (landmark, janela deslizante ou amortecida)
- [ ] **Estrutura** (centros ponderados / coreset) e sua atualização, com **exemplo numérico passo a passo** (ao menos **três objetos chegando**)
- [ ] **Pseudocódigo das fases online e offline**; parâmetros principais e o efeito esperado de cada um
- [ ] **Complexidade de tempo por objeto** e **complexidade de espaço**
- [ ] **Vantagens e limitações** em relação ao k-means, **a partir da leitura do artigo original**

### 8. Vídeo ("Vídeo")
- [ ] Duração entre **8 e 10 minutos** (fora disso perde ponto)
- [ ] **Todos aparecem**, câmera ligada o tempo todo, cada um explica tecnicamente ao menos uma parte
- [ ] Sem voz sintética; não pode ser só slide narrado; imagem nítida, áudio compreensível, **≥ 720p**
- [ ] Publicado no YouTube ou Google Drive, **link no README**

### 9. Relatório técnico — PDF, até 4 páginas sem contar referências ("Relatório Técnico")
- [ ] Introdução e pergunta central
- [ ] Dados: base real
- [ ] Metodologia: implementação, pré-processamento e protocolo de avaliação
- [ ] Resultados dos Experimentos 1 e 2 (tabelas e gráficos em matplotlib, seaborn ou plotly)
- [ ] Discussão: resposta à pergunta central **com números**; a complexidade prevista se confirmou?; justificativa dos parâmetros, das métricas e do tamanho da janela
- [ ] Conclusões e limitações do algoritmo e dos dados

### 10. Repositório GitHub ("No repositório GitHub")
- [x] **Notebook** (ou `.py` modular) com todo o pipeline, **executável do início ao fim** (testar num ambiente limpo) (rodado do início ao fim em 29/11: cerca de 3,5 min e 2 GB de RAM)
- [ ] **Código e dados**, incluindo a implementação e o arquivo **`facom_stream.py`** utilizado
- [ ] **README** com: nome e matrícula dos integrantes · código do grupo (Equipe 2) · **impressão digital do stream** · link do vídeo · roteiro de como reproduzir os resultados

### 11. Entrega no Moodle — só 1 integrante envia ("No Moodle")
- [ ] Slides da parte teórica (PDF)
- [ ] Relatório técnico (PDF, até 4 páginas)
- [ ] Arquivo com o **link do repositório** e o **link do vídeo**
- [ ] Repositório **acessível ao professor** (público ou com o professor convidado) — testar o link deslogado
- [ ] Conferir no Moodle que o status ficou "Enviado para avaliação"

### 12. Preparação para a arguição
- [ ] Cada integrante sabe explicar qualquer parte (não só a sua)
- [ ] Ensaiar "prever antes de rodar": o que acontece com SSE, memória e tempo se o bloco dobrar? E se houver um drift no meio do stream?

## Decisões tomadas

- **Base real: Forest Covertype** (`sklearn.datasets.fetch_covtype`, 581.012 × 54, 7 classes). Motivo: tem rótulos para ARI e pureza, é a base usada no artigo do StreamKM++ e é grande o bastante para a vantagem de memória aparecer. (Murilo, 29/11/2026)
- **Base sintética:** `make_blobs` (grupos gaussianos com rótulo conhecido).
- **`facom_stream.py` é código nosso** (não há arquivo do professor com esse nome). Ele monta o stream: carrega a base, limpa, define a ordem de chegada, faz a normalização incremental e calcula a impressão digital do stream. (Murilo, 29/11/2026)
- **Organização do código:**
  - `src/stream_kmeans.py`: o algoritmo STREAM (`learn_one` / `predict_one`), só numpy;
  - `src/facom_stream.py`: construção do stream e pré-processamento;
  - `src/avaliacao.py`: métricas por janela, memória (`tracemalloc`) e objetos por segundo;
  - `notebooks/`: o pipeline que junta tudo.
- **Inicialização do k-means de cada bloco:** k-means++ com algumas tentativas (`n_init`), ficando com a de menor SSE.

## Pendências e decisões em aberto

- **Referência do River é diferente do STREAM clássico:** o `STREAMKMeans` do River (v0.27) usa um k-means *incremental* (com `halflife` e centros iniciais sorteados de uma gaussiana) e alimenta os centros de cada bloco **sem peso**. No teste com os 60 mil primeiros objetos da Covertype, o ARI do River ficou ≈ 0 (praticamente um grupo só), enquanto o nosso ficou entre −0,03 e 0,15, perto do k-means batch. Diferença já explicada no notebook (seção 4). Opcional se der tempo: testar parâmetros do River (`halflife`, `sigma`, `mu`) para ver se a concordância melhora, e decidir com o time como apresentar a "tolerância" (o roteiro não define um valor).
- **Relatório e slides:** os números finais estão em `resultados/` (CSV e PNG) e nas células "Leitura" e "Conclusões" do notebook.

- **"Impressão digital do stream" (README):** o roteiro não explica. Nossa interpretação: um hash (SHA-256) da sequência de objetos na ordem de chegada, que prova qual stream foi usado e permite reproduzir. Se o professor esclarecer outra coisa, ajustar.
- **Dados no repositório:** o roteiro pede "código e dados". Bases grandes são baixadas pelo sklearn/River no notebook; `data/` está no `.gitignore`. Se for preciso versionar uma amostra ou a base sintética, salvar em um caminho pequeno e documentar no README.
- **Visibilidade:** o repositório começou **privado**. Antes de entregar, torná-lo público ou convidar o professor. O PDF do enunciado e este `CLAUDE.md` estão no repositório para contexto do time; decidir antes da entrega se continuam.

## Convenções de trabalho

- Commits pequenos e com mensagem em português explicando o que mudou.
- Antes de push, rodar o notebook do início ao fim (ou ao menos as células afetadas).
- Gráficos e tabelas finais vão para `resultados/`, gerados pelo notebook — nunca editados à mão.
- Ao concluir um item do checklist, marcar aqui no mesmo commit.
