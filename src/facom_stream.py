"""Construção do stream e pré-processamento (código da Equipe 2).

Responsabilidades deste arquivo:
- carregar a base real (Forest Covertype) e gerar a base sintética;
- verificar valores faltantes e fazer a limpeza;
- definir a ordem de chegada dos objetos;
- normalização incremental (estatísticas só com os objetos já vistos);
- calcular a impressão digital do stream (SHA-256 da sequência na ordem de chegada).

O algoritmo de agrupamento fica em ``stream_kmeans.py``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
PASTA_DADOS = RAIZ / "data"  # ignorada pelo Git; o sklearn baixa a base aqui


# ---------------------------------------------------------------------------
# Stream: dados + rótulos + metadados
# ---------------------------------------------------------------------------
@dataclass
class Stream:
    X: np.ndarray          # objetos na ordem de chegada (n × d)
    y: np.ndarray          # rótulos verdadeiros (usados só na avaliação externa)
    nome: str
    ordem: str
    atributos: list[str]

    @property
    def impressao_digital(self) -> str:
        return impressao_digital(self.X, self.y)

    def __len__(self) -> int:
        return len(self.X)

    def __iter__(self):
        """Entrega os objetos um a um, como num stream."""
        for i in range(len(self.X)):
            yield self.X[i], self.y[i]


def impressao_digital(X: np.ndarray, y: np.ndarray) -> str:
    """SHA-256 dos objetos e rótulos na ordem de chegada.

    Qualquer mudança na base, na limpeza ou na ordem muda o valor, então ele
    identifica exatamente qual stream foi usado e permite reproduzir os resultados.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Bases
# ---------------------------------------------------------------------------
def relatorio_limpeza(X: np.ndarray) -> dict:
    """Resumo usado no notebook para justificar a limpeza."""
    return {
        "objetos": int(X.shape[0]),
        "atributos": int(X.shape[1]),
        "valores_faltantes": int(np.isnan(X).sum()),
        "linhas_duplicadas": int(X.shape[0] - np.unique(X, axis=0).shape[0]),
        "atributos_constantes": int((X.std(0) == 0).sum()),
    }


def carregar_covertype(ordem: str = "original", n: int | None = None, seed: int = 42,
                       remover_duplicatas: bool = False) -> Stream:
    """Forest Covertype (581.012 × 54, 7 classes de cobertura florestal).

    ordem:
      - "original": a ordem do arquivo, a mesma usada nos artigos de stream
        clustering (StreamKM++). Os dados vêm agrupados por região, então a
        distribuição muda ao longo do stream (uma forma natural de drift).
      - "embaralhada": permutação aleatória com ``seed`` (cenário sem drift,
        usado como controle).
    n: usa só os n primeiros objetos (após a ordenação), para testes rápidos.
    """
    from sklearn.datasets import fetch_covtype

    PASTA_DADOS.mkdir(exist_ok=True)
    base = fetch_covtype(data_home=str(PASTA_DADOS))
    X = base.data.astype(np.float64)
    y = base.target.astype(np.int64) - 1  # classes 1..7 -> 0..6
    nomes = list(getattr(base, "feature_names", [f"x{i}" for i in range(X.shape[1])]))

    # limpeza: a base não tem faltantes; removemos linhas com NaN por segurança
    ok = ~np.isnan(X).any(1)
    X, y = X[ok], y[ok]
    if remover_duplicatas:
        _, idx = np.unique(X, axis=0, return_index=True)
        idx.sort()
        X, y = X[idx], y[idx]

    X, y = _ordenar(X, y, ordem, seed)
    if n is not None:
        X, y = X[:n], y[:n]
    return Stream(X, y, "covertype", ordem, nomes)


def gerar_sintetica(n: int = 50_000, k: int = 5, d: int = 10, seed: int = 42,
                    drift: bool = False, ordem: str = "embaralhada") -> Stream:
    """Grupos gaussianos (make_blobs) com rótulos conhecidos.

    drift=True: na segunda metade do stream os centros dos grupos se deslocam,
    para observar como o modelo landmark do STREAM reage a concept drift.
    """
    from sklearn.datasets import make_blobs

    rng = np.random.default_rng(seed)
    centros = rng.uniform(-10, 10, size=(k, d))
    X, y = make_blobs(n_samples=n, centers=centros, cluster_std=1.5, random_state=seed)
    X, y = _ordenar(X.astype(np.float64), y.astype(np.int64), ordem, seed)
    if drift:
        metade = n // 2
        deslocamento = rng.uniform(-6, 6, size=(k, d))
        X[metade:] += deslocamento[y[metade:]]
    nome = "sintetica_drift" if drift else "sintetica"
    return Stream(X, y, nome, ordem, [f"x{i}" for i in range(d)])


def _ordenar(X, y, ordem, seed):
    if ordem == "original":
        return X, y
    if ordem == "embaralhada":
        p = np.random.default_rng(seed).permutation(len(X))
        return X[p], y[p]
    raise ValueError("ordem deve ser 'original' ou 'embaralhada'")


# ---------------------------------------------------------------------------
# Normalização incremental (Welford)
# ---------------------------------------------------------------------------
class NormalizadorIncremental:
    """z-score com média e variância atualizadas a cada objeto (algoritmo de Welford).

    Só usa os objetos já vistos (inclusive o atual), nunca dados futuros.
    Custo O(d) por objeto e memória O(d): três vetores (contagem, média, M2).
    """

    def __init__(self) -> None:
        self.n = 0
        self.media: np.ndarray | None = None
        self._m2: np.ndarray | None = None

    def learn_one(self, x: np.ndarray) -> "NormalizadorIncremental":
        x = np.asarray(x, dtype=float)
        if self.media is None:
            self.media = np.zeros_like(x)
            self._m2 = np.zeros_like(x)
        self.n += 1
        delta = x - self.media
        self.media += delta / self.n
        self._m2 += delta * (x - self.media)
        return self

    @property
    def desvio(self) -> np.ndarray:
        if self.n < 2:
            return np.ones_like(self.media)
        s = np.sqrt(self._m2 / self.n)
        return np.where(s > 0, s, 1.0)  # atributo constante até agora: não divide por zero

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.media) / self.desvio

    def learn_transform_one(self, x: np.ndarray) -> np.ndarray:
        return self.learn_one(x).transform_one(x)


def normalizar_incremental(X: np.ndarray) -> np.ndarray:
    """Aplica o normalizador incremental à sequência inteira, na ordem de chegada.

    Cada linha i é normalizada com as estatísticas dos objetos 0..i. É o que o
    modelo vê ao receber o objeto i no stream.
    """
    norm = NormalizadorIncremental()
    return np.array([norm.learn_transform_one(x) for x in X])


def normalizar_base_inteira(X: np.ndarray) -> np.ndarray:
    """StandardScaler ajustado na base inteira (usa dados do futuro): só para comparação."""
    from sklearn.preprocessing import StandardScaler

    return StandardScaler().fit_transform(X)
