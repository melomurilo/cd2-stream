"""Protocolo de avaliação comum a todos os temas (roteiro do projeto).

- Qualidade externa: ARI e pureza por janela.
- Qualidade interna: silhueta por janela; razão SSE_stream / SSE_k-means-batch
  na mesma janela.
- Recursos: nº de centros guardados (micro-clusters), pico de memória
  (tracemalloc) e objetos processados por segundo.

O baseline batch é o k-means do scikit-learn rodado em cada janela, com todos
os objetos da janela na memória.
"""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix

from .facom_stream import NormalizadorIncremental


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def pureza(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fração de objetos que pertencem à classe majoritária do seu grupo."""
    m = contingency_matrix(y_true, y_pred)
    return float(m.max(0).sum() / m.sum())


def sse(X: np.ndarray, centros: np.ndarray) -> tuple[float, np.ndarray]:
    """SSE de X em relação aos centros (cada objeto no centro mais próximo)."""
    d2 = ((X[:, None, :] - centros[None, :, :]) ** 2).sum(2)
    rotulos = d2.argmin(1)
    return float(d2[np.arange(len(X)), rotulos].sum()), rotulos


def _silhueta(X, rotulos, seed, amostra=2000):
    if len(np.unique(rotulos)) < 2:
        return np.nan
    return float(silhouette_score(X, rotulos, sample_size=min(amostra, len(X)), random_state=seed))


# ---------------------------------------------------------------------------
# Centros de cada modelo (nosso STREAM ou o do River)
# ---------------------------------------------------------------------------
def centros_de(modelo, d: int) -> np.ndarray:
    if hasattr(modelo, "centers_"):  # nossa implementação
        return modelo.centers_
    # River: centers é {id: {índice_do_atributo: valor}}
    return np.array([[c[j] for j in range(d)] for c in modelo.centers.values()], dtype=float)


def n_centros_guardados(modelo) -> int:
    if hasattr(modelo, "n_stored_centers_"):
        return modelo.n_stored_centers_
    return len(modelo.centers)


# ---------------------------------------------------------------------------
# Execução do stream com avaliação por janela
# ---------------------------------------------------------------------------
def executar(modelo, X: np.ndarray, y: np.ndarray, janela: int = 10_000, k: int = 7,
             normalizar: bool = True, formato: str = "numpy", seed: int = 42,
             baseline: bool = True) -> pd.DataFrame:
    """Passa o stream pelo modelo, objeto a objeto, e avalia ao fim de cada janela.

    formato: "numpy" para a nossa implementação, "dict" para o River.
    normalizar: aplica o normalizador incremental antes do modelo (cada objeto
        é normalizado só com o que já foi visto).
    O tempo medido é só o de learn_one (a avaliação não entra no cálculo de
    objetos por segundo).
    """
    norm = NormalizadorIncremental() if normalizar else None
    d = X.shape[1]
    linhas = []
    buf_X = np.empty((janela, d))
    buf_y = np.empty(janela, dtype=np.int64)
    pos = 0
    t_aprend = 0.0
    for i in range(len(X)):
        x = norm.learn_transform_one(X[i]) if norm else X[i]
        buf_X[pos], buf_y[pos] = x, y[i]
        pos += 1
        entrada = dict(enumerate(x)) if formato == "dict" else x
        t0 = time.perf_counter()
        modelo.learn_one(entrada)
        t_aprend += time.perf_counter() - t0
        if pos == janela or i == len(X) - 1:
            linhas.append(avaliar_janela(modelo, buf_X[:pos], buf_y[:pos], k, seed,
                                         len(linhas), i + 1, t_aprend, baseline))
            pos, t_aprend = 0, 0.0
    return pd.DataFrame(linhas)


def avaliar_janela(modelo, Xw, yw, k, seed, num_janela, vistos, t_aprend, baseline=True) -> dict:
    C = centros_de(modelo, Xw.shape[1])
    sse_s, rot_s = sse(Xw, C)
    linha = {
        "janela": num_janela,
        "objetos_vistos": vistos,
        "ari_stream": adjusted_rand_score(yw, rot_s),
        "pureza_stream": pureza(yw, rot_s),
        "silhueta_stream": _silhueta(Xw, rot_s, seed),
        "sse_stream": sse_s,
        "centros_guardados": n_centros_guardados(modelo),
        "objetos_por_s": len(Xw) / t_aprend if t_aprend > 0 else np.nan,
    }
    if baseline:
        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Xw)
        t_batch = time.perf_counter() - t0
        linha.update({
            "ari_batch": adjusted_rand_score(yw, km.labels_),
            "pureza_batch": pureza(yw, km.labels_),
            "silhueta_batch": _silhueta(Xw, km.labels_, seed),
            "sse_batch": float(km.inertia_),
            "tempo_batch_s": t_batch,
        })
        linha["razao_sse"] = sse_s / km.inertia_ if km.inertia_ > 0 else np.nan
    return linha


def executar_comparacao(modelos: dict, X: np.ndarray, y: np.ndarray, janela: int = 10_000,
                        k: int = 7, seed: int = 42, referencia: str | None = None) -> pd.DataFrame:
    """Passa o MESMO stream por vários modelos ao mesmo tempo e avalia todos por janela.

    modelos: {nome: (modelo, formato)}, formato "numpy" ou "dict" (River).
    X já deve estar normalizado (normalização incremental feita antes, uma vez só).
    O k-means batch de cada janela é calculado uma vez e vale para todos.
    referencia: nome de um modelo; para os demais, calcula também o ARI entre
        a partição dele e a da referência na janela (concordância entre implementações).
    Devolve uma tabela longa: uma linha por (modelo, janela).
    """
    nomes = list(modelos)
    tempo = dict.fromkeys(nomes, 0.0)
    linhas = []
    inicio, num = 0, 0
    for i in range(len(X)):
        x = X[i]
        xd = None
        for nome, (modelo, formato) in modelos.items():
            if formato == "dict":
                xd = xd or dict(enumerate(x))
                entrada = xd
            else:
                entrada = x
            t0 = time.perf_counter()
            modelo.learn_one(entrada)
            tempo[nome] += time.perf_counter() - t0
        if i + 1 - inicio == janela or i == len(X) - 1:
            Xw, yw = X[inicio:i + 1], y[inicio:i + 1]
            t0 = time.perf_counter()
            km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Xw)
            t_batch = time.perf_counter() - t0
            base = {"janela": num, "objetos_vistos": i + 1,
                    "ari_batch": adjusted_rand_score(yw, km.labels_),
                    "pureza_batch": pureza(yw, km.labels_),
                    "silhueta_batch": _silhueta(Xw, km.labels_, seed),
                    "sse_batch": float(km.inertia_), "tempo_batch_s": t_batch}
            rotulos = {}
            for nome, (modelo, _) in modelos.items():
                C = centros_de(modelo, X.shape[1])
                sse_s, rot = sse(Xw, C)
                rotulos[nome] = rot
                linhas.append({**base, "modelo": nome,
                               "ari_stream": adjusted_rand_score(yw, rot),
                               "pureza_stream": pureza(yw, rot),
                               "silhueta_stream": _silhueta(Xw, rot, seed),
                               "sse_stream": sse_s,
                               "razao_sse": sse_s / km.inertia_,
                               "grupos_usados": int(len(np.unique(rot))),
                               "centros_guardados": n_centros_guardados(modelo),
                               "objetos_por_s": len(Xw) / tempo[nome] if tempo[nome] > 0 else np.nan})
            if referencia:
                for linha in linhas[-len(nomes):]:
                    linha["ari_vs_" + referencia] = adjusted_rand_score(rotulos[referencia], rotulos[linha["modelo"]])
            tempo = dict.fromkeys(nomes, 0.0)
            inicio, num = i + 1, num + 1
    return pd.DataFrame(linhas)


def sse_global(modelo, X: np.ndarray) -> float:
    """SSE da base inteira com os centros finais do modelo (em blocos, para caber na memória)."""
    C = centros_de(modelo, X.shape[1])
    return float(sum(sse(X[i:i + 20_000], C)[0] for i in range(0, len(X), 20_000)))


# ---------------------------------------------------------------------------
# Memória
# ---------------------------------------------------------------------------
def pico_memoria_stream(criar_modelo, X: np.ndarray, normalizar: bool = True,
                        formato: str = "numpy") -> dict:
    """Pico de memória (tracemalloc) para aprender o stream inteiro.

    Os dados de entrada já existem antes de começar a medir, então o pico
    reflete o que o modelo (e o normalizador) precisam guardar.
    """
    tracemalloc.start()
    tracemalloc.reset_peak()
    modelo = criar_modelo()
    norm = NormalizadorIncremental() if normalizar else None
    t0 = time.perf_counter()
    for i in range(len(X)):
        x = norm.learn_transform_one(X[i]) if norm else X[i]
        modelo.learn_one(dict(enumerate(x)) if formato == "dict" else x)
    _ = centros_de(modelo, X.shape[1])
    dur = time.perf_counter() - t0
    _, pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"pico_bytes": pico, "tempo_s_com_tracemalloc": dur, "modelo": modelo}


def pico_memoria_batch(X: np.ndarray, k: int = 7, seed: int = 42) -> dict:
    """Pico de memória do k-means batch na base inteira (inclui a cópia dos dados)."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    dados = np.array(X, dtype=np.float64, copy=True)  # o batch precisa de todos os objetos
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(dados)
    dur = time.perf_counter() - t0
    _, pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"pico_bytes": pico, "tempo_s": dur, "sse": float(km.inertia_), "modelo": km}
