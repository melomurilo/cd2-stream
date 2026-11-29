"""Implementação própria do STREAM (k-means por blocos com centros ponderados).

Ideia (Guha et al., 2000/2003; O'Callaghan et al., 2002), na variante com k-means:

1. Fase online: os objetos chegam um a um e vão para um buffer (o bloco atual).
2. Quando o bloco enche (tamanho m = ``chunk_size``), roda-se o k-means no bloco
   e ele é resumido em k centros, cada um com peso = nº de objetos que representa.
   Os objetos do bloco são descartados.
3. Os centros ponderados de vários blocos ficam guardados. Quando passam de
   ``max_centers``, são reagrupados com k-means ponderado em k centros
   (resumo do resumo), e os pesos se somam.
4. Fase offline: quando alguém pede o resultado, roda-se o k-means ponderado
   sobre os centros guardados (e sobre o que estiver no buffer, com peso 1),
   obtendo os k centros finais.

Regra do roteiro: só numpy aqui dentro; é proibido chamar o River (ou qualquer
implementação pronta do STREAM) neste arquivo.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


# ---------------------------------------------------------------------------
# k-means ponderado (Lloyd) com inicialização k-means++
# ---------------------------------------------------------------------------
def _dist2(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Distância euclidiana ao quadrado entre cada linha de X e cada linha de C."""
    # ||x - c||² = ||x||² - 2 x·c + ||c||²  (clip evita negativos por arredondamento)
    d2 = (X * X).sum(1)[:, None] - 2.0 * X @ C.T + (C * C).sum(1)[None, :]
    return np.maximum(d2, 0.0)


def _kmeanspp(X: np.ndarray, w: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Escolhe k centros iniciais: o 1º ao acaso (proporcional ao peso) e os
    seguintes com chance proporcional a peso × distância² ao centro mais próximo."""
    n = X.shape[0]
    first = rng.choice(n, p=w / w.sum())
    centers = [X[first]]
    closest = _dist2(X, X[first][None, :])[:, 0]
    for _ in range(1, k):
        score = w * closest
        total = score.sum()
        if total <= 0:  # todos os pontos já coincidem com algum centro
            idx = rng.choice(n)
        else:
            idx = rng.choice(n, p=score / total)
        centers.append(X[idx])
        closest = np.minimum(closest, _dist2(X, X[idx][None, :])[:, 0])
    return np.array(centers, dtype=float)


def weighted_kmeans(X: np.ndarray, w: np.ndarray, k: int, rng: np.random.Generator,
                    n_init: int = 3, max_iter: int = 100, tol: float = 1e-6):
    """k-means ponderado. Devolve (centros k×d, pesos de cada centro, SSE ponderado).

    Cada ponto i conta como w[i] pontos empilhados no mesmo lugar: a atualização
    usa média ponderada e o SSE multiplica cada distância² pelo peso.
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    if X.shape[0] <= k:  # nada a resumir: cada ponto é o próprio centro
        return X.copy(), w.copy(), 0.0

    best = None
    for _ in range(n_init):
        C = _kmeanspp(X, w, k, rng)
        prev_sse = np.inf
        for _ in range(max_iter):
            d2 = _dist2(X, C)
            labels = d2.argmin(1)
            sse = float((w * d2[np.arange(len(X)), labels]).sum())
            # atualização: média ponderada de cada grupo
            for j in range(k):
                mask = labels == j
                wj = w[mask].sum()
                if wj > 0:
                    C[j] = (w[mask][:, None] * X[mask]).sum(0) / wj
                else:  # grupo vazio: reposiciona no ponto mais mal servido
                    C[j] = X[np.argmax(w * d2.min(1))]
            if prev_sse - sse <= tol * max(prev_sse, 1.0):
                break
            prev_sse = sse
        d2 = _dist2(X, C)
        labels = d2.argmin(1)
        sse = float((w * d2[np.arange(len(X)), labels]).sum())
        if best is None or sse < best[2]:
            weights = np.bincount(labels, weights=w, minlength=k)
            best = (C.copy(), weights, sse)

    C, weights, sse = best
    keep = weights > 0  # descarta centros que não representam ninguém
    return C[keep], weights[keep], sse


# ---------------------------------------------------------------------------
# STREAM
# ---------------------------------------------------------------------------
class StreamKMeans:
    """Agrupamento STREAM com interface incremental (``learn_one`` / ``predict_one``).

    Parâmetros
    ----------
    n_clusters : k, número de grupos.
    chunk_size : m, tamanho do bloco (o parâmetro do Experimento 2).
    max_centers : limite de centros ponderados guardados antes do reagrupamento.
        Padrão: ``chunk_size`` (como no artigo: quando os centros guardados
        enchem um "bloco", eles mesmos são resumidos).
    n_init : tentativas de k-means++ por bloco (fica a de menor SSE).
    ponderado : se False, ignora os pesos ao reagrupar os centros (cada centro
        conta como 1 objeto). Serve só como controle no Experimento 1, para
        mostrar o efeito dos pesos; o STREAM de verdade usa ponderado=True.
    seed : semente do gerador aleatório, para reprodutibilidade.
    """

    def __init__(self, n_clusters: int = 7, chunk_size: int = 1000,
                 max_centers: int | None = None, n_init: int = 3,
                 max_iter: int = 100, ponderado: bool = True, seed: int = 42) -> None:
        if chunk_size <= n_clusters:
            raise ValueError("chunk_size precisa ser maior que n_clusters, senão não há compressão")
        self.n_clusters = n_clusters
        self.chunk_size = chunk_size
        self.max_centers = max(max_centers or chunk_size, 2 * n_clusters)
        self.n_init = n_init
        self.max_iter = max_iter
        self.ponderado = ponderado
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self._buffer: np.ndarray | None = None   # bloco atual (m × d), alocado no 1º objeto
        self._n_buf = 0
        self._centers: np.ndarray | None = None  # centros ponderados guardados
        self._weights = np.empty(0)
        self._final: np.ndarray | None = None    # cache dos centros finais
        self._keys: list | None = None           # ordem dos atributos se x vier como dict

        self.n_seen_ = 0
        self.n_chunks_ = 0
        self.n_reductions_ = 0

    # ------------------------------------------------------------- conversão
    def _to_array(self, x) -> np.ndarray:
        if isinstance(x, Mapping):
            if self._keys is None:
                self._keys = list(x.keys())
            return np.fromiter((x[k] for k in self._keys), dtype=float, count=len(self._keys))
        return np.asarray(x, dtype=float).ravel()

    # ---------------------------------------------------------------- online
    def learn_one(self, x) -> "StreamKMeans":
        """Recebe um objeto; quando o bloco enche, resume-o em k centros com peso."""
        v = self._to_array(x)
        if self._buffer is None:
            self._buffer = np.empty((self.chunk_size, v.size))
            self._centers = np.empty((0, v.size))
        self._buffer[self._n_buf] = v
        self._n_buf += 1
        self.n_seen_ += 1
        self._final = None
        if self._n_buf == self.chunk_size:
            self._process_chunk()
        return self

    def _process_chunk(self) -> None:
        """k-means no bloco cheio -> k centros com pesos; esvazia o buffer."""
        block = self._buffer[: self._n_buf]
        C, W, _ = weighted_kmeans(block, np.ones(len(block)), self.n_clusters, self.rng,
                                  n_init=self.n_init, max_iter=self.max_iter)
        self._centers = np.vstack([self._centers, C])
        self._weights = np.concatenate([self._weights, W])
        self._n_buf = 0
        self.n_chunks_ += 1
        if len(self._weights) > self.max_centers:
            self._reduce()

    def _reduce(self) -> None:
        """Resumo do resumo: reagrupa os centros guardados em k centros ponderados."""
        C, W, _ = weighted_kmeans(self._centers, self._pesos_para_agrupar(self._weights),
                                  self.n_clusters, self.rng,
                                  n_init=self.n_init, max_iter=self.max_iter)
        self._centers, self._weights = C, W
        self.n_reductions_ += 1

    def _pesos_para_agrupar(self, w: np.ndarray) -> np.ndarray:
        return w if self.ponderado else np.ones_like(w)

    # --------------------------------------------------------------- offline
    @property
    def centers_(self) -> np.ndarray:
        """Centros finais: k-means ponderado sobre os centros guardados + buffer."""
        if self._final is None:
            if self._buffer is None:
                raise RuntimeError("nenhum objeto foi visto ainda")
            X = np.vstack([self._centers, self._buffer[: self._n_buf]])
            W = self._pesos_para_agrupar(np.concatenate([self._weights, np.ones(self._n_buf)]))
            C, _, _ = weighted_kmeans(X, W, self.n_clusters, self.rng,
                                      n_init=self.n_init, max_iter=self.max_iter)
            self._final = C
        return self._final

    def predict_one(self, x) -> int:
        """Índice do centro final mais próximo de x."""
        v = self._to_array(x)
        return int(_dist2(v[None, :], self.centers_).argmin())

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Versão vetorizada de predict_one, usada na avaliação por janela."""
        return _dist2(np.asarray(X, dtype=float), self.centers_).argmin(1)

    # -------------------------------------------------------------- recursos
    @property
    def n_stored_centers_(self) -> int:
        """Quantos centros ponderados estão guardados agora (o 'nº de micro-clusters')."""
        return 0 if self._centers is None else len(self._weights)

    @property
    def n_numbers_in_memory_(self) -> int:
        """Números guardados: buffer inteiro + centros (d cada) + pesos."""
        if self._buffer is None:
            return 0
        d = self._buffer.shape[1]
        return self._buffer.size + self.n_stored_centers_ * (d + 1)
