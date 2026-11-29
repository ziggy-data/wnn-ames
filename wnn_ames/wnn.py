# wnn-ames/wnn_ames/wnn.py
"""Wrappers fail-fast para RegressionWisard (ReW) e ClusRegressionWisard (CReW)
da wisardpkg (branch develop, 2.0.0a7, commit c51b395).

Comportamentos da biblioteca que motivam este codigo (verificados no fonte
C++ e empiricamente; detalhes no README):

1. Mapeamento aleatorio semeado por time(NULL): dois modelos criados no mesmo
   segundo saem identicos. Aqui o mapeamento e gerado com numpy e passado
   via `mapping=`, o que torna tudo reprodutivel. No CReW o mesmo mapeamento
   vai para todas as ReWs internas (a biblioteca ja faz isso na pratica).
2. Sem nenhuma RAM votando, todas as medias devolvem exatamente 0.0. Como o
   alvo e log(preco) ~ 10-13.5, 0.0 identifica "sem voto" sem ambiguidade.
   Politica configuravel: substituir pela media do treino (contabilizado) ou
   abortar.
3. Median() devolve NaN quando alguma RAM nao viu o endereco e tem erro de
   indice (mediana de [25, 20, 10] sai 25). GeometricMean() multiplica as
   medias das RAMs e estoura para inf com ~285+ RAMs quando y ~ 12. As duas
   ficam fora; ExponentialMean() comeca a soma em 1 (vies desprezivel aqui).
4. Endereco e unsigned long long: tupla > 64 bits estoura em silencio.
5. ClusRegressionWisard nao libera as ReWs internas (de poucos MB a ~250 MB
   vazados por modelo, conforme bits e limite). Por isso cada tarefa da CReW
   roda num processo novo (run.py).
"""
from __future__ import annotations

import base64
import json
from typing import Callable

import numpy as np

try:
    import wisardpkg as wp
except ImportError as exc:  # pragma: no cover - mensagem de instalacao
    raise ImportError(
        "wisardpkg nao instalado. Veja o README (pip install --no-build-isolation "
        "git+https://github.com/IAZero/wisardpkg.git@develop)."
    ) from exc

MAX_ADDRESS_BITS = 64

MEANS: dict[str, Callable[[], object]] = {
    "simples": wp.SimpleMean,              # soma dos y / soma dos contadores (ponderada)
    "potencia2": lambda: wp.PowerMean(2),  # media quadratica das medias por RAM
    "harmonica": wp.HarmonicMean,
    "exponencial": wp.ExponentialMean,     # log da media de exp(media por RAM)
}
UNSUPPORTED_MEANS = {
    "mediana": "Median() da wisardpkg devolve NaN se alguma RAM nao votou e tem erro de indice",
    "geometrica": "GeometricMean() multiplica as medias e estoura (inf) com centenas de RAMs",
}

NO_VOTE_POLICIES = ("media_treino", "erro")


class NoVoteError(RuntimeError):
    """Amostra sem voto de nenhuma RAM com a politica sem_voto = 'erro'."""


def make_mean(name: str):
    if name in UNSUPPORTED_MEANS:
        raise ValueError(f"media '{name}' nao suportada: {UNSUPPORTED_MEANS[name]}")
    if name not in MEANS:
        raise ValueError(f"media desconhecida '{name}'; use uma de {sorted(MEANS)}")
    return MEANS[name]()


def make_mapping(n_bits: int, address_size: int, rng: np.random.Generator) -> list[int]:
    """Mesmo esquema da biblioteca (completeAddressing): todos os bits uma vez,
    mais posicoes aleatorias para completar a ultima RAM, tudo embaralhado."""
    falta = (-n_bits) % address_size
    extra = rng.integers(0, n_bits, size=falta)
    return rng.permutation(np.concatenate([np.arange(n_bits), extra])).astype(int).tolist()


def check_binary(B) -> np.ndarray:
    B = np.asarray(B)
    if B.ndim != 2 or B.shape[0] == 0:
        raise ValueError(f"entrada binaria precisa ser matriz 2D nao vazia, veio forma {B.shape}")
    if B.dtype.kind not in "biu":
        raise ValueError(f"entrada binaria precisa ser inteira/bool, veio {B.dtype}")
    if B.size and (B.min() < 0 or B.max() > 1):
        # BinInput guarda bits: valor 2 viraria 0 e 3 ligaria o bit vizinho, sem erro
        raise ValueError("entrada binaria contem valores diferentes de 0/1")
    return B.astype(np.int8, copy=False)


def check_address_size(address_size: int, n_bits: int) -> None:
    if not (2 <= address_size <= MAX_ADDRESS_BITS):
        raise ValueError(f"tupla precisa estar entre 2 e {MAX_ADDRESS_BITS} (enderecos de 64 bits); "
                         f"veio {address_size}")
    if address_size > n_bits:
        raise ValueError(f"tupla ({address_size}) maior que o numero de bits da entrada ({n_bits})")


def _pack_rows(B: np.ndarray) -> list[str]:
    """Linhas no formato serializado do BinInput: base64( [bits de enchimento] + bits empacotados,
    mais significativo primeiro ). Cerca de 40x mais rapido que converter lista de listas de int
    (2340 x 18 mil bits: 0,05 s contra 2,1 s) e gera exatamente a mesma entrada."""
    enchimento = bytes([(-B.shape[1]) % 8])
    empacotado = np.packbits(B.astype(np.uint8, copy=False), axis=1, bitorder="big")
    return [base64.b64encode(enchimento + linha.tobytes()).decode("ascii") for linha in empacotado]


def _dataset(B: np.ndarray, y: np.ndarray | None = None):
    linhas = _pack_rows(B)
    return wp.DataSet(linhas, [float(v) for v in y]) if y is not None else wp.DataSet(linhas)


class _WNNRegressorBase:
    no_vote: str
    model_ = None

    def _finish_fit(self, B: np.ndarray, y: np.ndarray, mean: str) -> None:
        self.y_mean_ = float(np.mean(y))
        self.n_bits_ = int(B.shape[1])
        self.mean_ = mean
        self.last_no_vote_ = 0
        self.last_n_ = 0

    def _check_fit_inputs(self, B, y):
        B = check_binary(B)
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(B):
            raise ValueError("y precisa ser 1D com o mesmo numero de linhas de B")
        if not np.all(np.isfinite(y)) or np.any(y <= 0):
            # y <= 0 tornaria 0.0 ambiguo (sem voto x predicao legitima)
            raise ValueError("alvo precisa ser finito e positivo (use log(preco))")
        if self.no_vote not in NO_VOTE_POLICIES:
            raise ValueError(f"politica sem_voto desconhecida '{self.no_vote}'")
        return B, y

    def predict(self, B, mean: str | None = None) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("modelo usado antes do fit()")
        B = check_binary(B)
        if B.shape[1] != self.n_bits_:
            raise ValueError(f"entrada com {B.shape[1]} bits; o modelo foi treinado com {self.n_bits_}")
        if mean is not None and mean != self.mean_:
            self.model_.setMeanFunc(make_mean(mean))
            self.mean_ = mean
        p = np.asarray(self.model_.predict(_dataset(B)), dtype=float)
        if not np.all(np.isfinite(p)):
            raise FloatingPointError(
                f"predicao nao finita ({int((~np.isfinite(p)).sum())} de {len(p)}) com media '{self.mean_}'")
        sem_voto = p == 0.0
        self.last_no_vote_ = int(sem_voto.sum())
        self.last_n_ = len(p)
        if self.last_no_vote_:
            if self.no_vote == "erro":
                raise NoVoteError(f"{self.last_no_vote_} de {len(p)} amostras sem voto de nenhuma RAM")
            p[sem_voto] = self.y_mean_
        return p

    def size_bytes(self) -> int:
        """Tamanho do modelo serializado pela propria biblioteca (JSON com as RAMs em base64)."""
        return len(self.model_.json())

    def memory_bytes(self) -> int:
        """Estimativa de memoria da biblioteca (getsizeof)."""
        return int(self.model_.getsizeof())


class ReWRegressor(_WNNRegressorBase):
    """Regression WiSARD com mapeamento reprodutivel."""

    def __init__(self, address_size: int, mean: str = "simples", seed: int = 0, no_vote: str = "media_treino"):
        self.address_size = int(address_size)
        self.mean = mean
        self.seed = int(seed)
        self.no_vote = no_vote

    def fit(self, B, y) -> "ReWRegressor":
        B, y = self._check_fit_inputs(B, y)
        check_address_size(self.address_size, B.shape[1])
        mapping = make_mapping(B.shape[1], self.address_size, np.random.default_rng(self.seed))
        self.model_ = wp.RegressionWisard(self.address_size, mapping=mapping, mean=make_mean(self.mean))
        self.model_.train(_dataset(B, y))
        self.n_rams_ = len(mapping) // self.address_size
        self._finish_fit(B, y, self.mean)
        return self

    def describe(self) -> dict:
        return {"n_bits": self.n_bits_, "n_rams": self.n_rams_}


class CReWRegressor(_WNNRegressorBase):
    """ClusRegression WiSARD com mapeamento reprodutivel (o mesmo em todas as ReWs internas)."""

    def __init__(self, address_size: int, min_score: float, threshold: int, limit: int,
                 mean: str = "simples", seed: int = 0, no_vote: str = "media_treino"):
        self.address_size = int(address_size)
        self.min_score = float(min_score)
        self.threshold = int(threshold)
        self.limit = int(limit)
        self.mean = mean
        self.seed = int(seed)
        self.no_vote = no_vote

    def fit(self, B, y) -> "CReWRegressor":
        B, y = self._check_fit_inputs(B, y)
        check_address_size(self.address_size, B.shape[1])
        if not (0.0 <= self.min_score <= 1.0):
            raise ValueError(f"min_score precisa estar em [0, 1], veio {self.min_score}")
        if self.threshold < 1 or self.limit < 1:
            raise ValueError("threshold e limite precisam ser >= 1")
        mapping = make_mapping(B.shape[1], self.address_size, np.random.default_rng(self.seed))
        self.model_ = wp.ClusRegressionWisard(self.address_size, self.min_score, self.threshold, self.limit,
                                              mapping=mapping, mean=make_mean(self.mean))
        self.model_.train(_dataset(B, y))
        self.n_rams_ = len(mapping) // self.address_size
        self._finish_fit(B, y, self.mean)
        return self

    def describe(self) -> dict:
        dados = json.loads(self.model_.json())["data"]
        tamanhos = sorted((int(d["numberOfTrainings"]) for d in dados), reverse=True)
        return {"n_bits": self.n_bits_, "n_rams": self.n_rams_, "n_rews": len(tamanhos),
                "exemplos_por_rew": tamanhos}
