# wnn-ames/wnn_ames/extensoes.py
"""Extensoes da ReW que o artigo (Lusquino Filho et al., Neurocomputing 2020) e a tese do primeiro
autor deixam como trabalhos futuros, montadas sobre a ReW em numpy (rew.py). A peca central e a
predicao leave-one-out exata da ReW, que sai dos mesmos votos sem retreinar:

- ReWCalibrada: calibracao da saida (isotonica ou linear) ajustada nas predicoes leave-one-out do
  treino. Ataca o encolhimento das previsoes para o centro sem nenhum treino extra.
- ReWResiduo: a ReW acumula nas RAMs o residuo de um Ridge (predicoes fora da amostra, 5 folds), e a
  predicao e Ridge + lambda * ReW, com lambda estimado no leave-one-out. E uma "nova politica para o
  y parcial": a RAM guarda o que o modelo linear nao explicou, em vez do preco.
- ReWBoost: boosting de ReWs. Cada estagio (mapeamento proprio) aprende o residuo leave-one-out dos
  anteriores, com encolhimento eta; a predicao com os m primeiros estagios sai do mesmo treino.

Os residuos tem sinal, entao ReWResiduo e ReWBoost so aceitam medias que fazem sentido com sinal.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold

from .rew import ReWNumpy, check_mean

SIGNED_MEANS = ("simples", "aritmetica", "mediana", "aparada10", "aparada25")
CALIBRACOES = ("isotonica", "linear")


def _semente(seed: int, *partes: int) -> int:
    return int(np.random.SeedSequence([int(seed), *map(int, partes)]).generate_state(1)[0])


def _check_signed(medias) -> list[str]:
    medias = [check_mean(m) for m in medias]
    ruins = [m for m in medias if m not in SIGNED_MEANS]
    if ruins:
        raise ValueError(f"medias {ruins} nao servem para alvo com sinal (residuos); use {list(SIGNED_MEANS)}")
    if not medias:
        raise ValueError("lista de medias vazia")
    return medias


class _ComReW:
    """Repasse de last_no_vote_, last_n_, tamanho e descricao para a ReW (ou ReWs) internas."""
    rew_: ReWNumpy

    @property
    def last_no_vote_(self) -> int:
        return self.rew_.last_no_vote_

    @property
    def last_n_(self) -> int:
        return self.rew_.last_n_

    def size_bytes(self) -> int:
        return self.rew_.size_bytes()

    def memory_bytes(self) -> int:
        return self.size_bytes()

    def describe(self) -> dict:
        return self.rew_.describe()


class ReWCalibrada(_ComReW):
    """ReW seguida de uma calibracao ajustada nas predicoes leave-one-out do treino, uma por media."""

    def __init__(self, address_size: int, medias, metodo: str = "isotonica", seed: int = 0,
                 no_vote: str = "media_treino"):
        if metodo not in CALIBRACOES:
            raise ValueError(f"calibracao desconhecida '{metodo}'; use {CALIBRACOES}")
        self.address_size = int(address_size)
        self.medias = [check_mean(m) for m in medias]
        if not self.medias:
            raise ValueError("lista de medias vazia")
        self.metodo = metodo
        self.seed = int(seed)
        self.no_vote = no_vote

    def fit(self, B, y) -> "ReWCalibrada":
        y = np.asarray(y, dtype=float)
        self.rew_ = ReWNumpy(self.address_size, mean=self.medias[0], seed=self.seed, no_vote=self.no_vote).fit(B, y)
        C, S = self.rew_.votes_loo(B, y)
        self.calibradores_ = {}
        self.inclinacoes_ = {}
        for m in self.medias:
            loo = self.rew_.predict_from_votes(C, S, mean=m, contar=False)
            if self.metodo == "isotonica":
                cal = IsotonicRegression(out_of_bounds="clip").fit(loo, y)
            else:
                cal = LinearRegression().fit(loo[:, None], y)
            self.calibradores_[m] = cal
            self.inclinacoes_[m] = float(LinearRegression().fit(loo[:, None], y).coef_[0])
        return self

    def predict(self, B, mean: str | None = None) -> np.ndarray:
        m = mean or self.medias[0]
        if m not in self.calibradores_:
            raise ValueError(f"media '{m}' nao foi calibrada no fit (medias: {self.medias})")
        p = self.rew_.predict(B, mean=m)
        cal = self.calibradores_[m]
        return np.asarray(cal.predict(p) if self.metodo == "isotonica" else cal.predict(p[:, None]), dtype=float)

    def describe(self) -> dict:
        return {**self.rew_.describe(), "inclinacao_loo": self.inclinacoes_}


class ReWResiduo(_ComReW):
    """Ridge + lambda * ReW treinada nos residuos fora da amostra do Ridge."""

    def __init__(self, address_size: int, medias, alphas, seed: int = 0, folds_oof: int = 5,
                 no_vote: str = "media_treino"):
        self.address_size = int(address_size)
        self.medias = _check_signed(medias)
        self.alphas = [float(a) for a in alphas]
        self.seed = int(seed)
        self.folds_oof = int(folds_oof)
        self.no_vote = no_vote

    def fit(self, Z, B, y) -> "ReWResiduo":
        Z, y = np.asarray(Z, dtype=float), np.asarray(y, dtype=float)
        if len(Z) != len(y) or len(np.asarray(B)) != len(y):
            raise ValueError("Z, B e y precisam ter o mesmo numero de linhas")
        oof = np.full(len(y), np.nan)
        kf = KFold(self.folds_oof, shuffle=True, random_state=_semente(self.seed, 1))
        for tr, va in kf.split(Z):
            oof[va] = RidgeCV(alphas=self.alphas).fit(Z[tr], y[tr]).predict(Z[va])
        self.ridge_ = RidgeCV(alphas=self.alphas).fit(Z, y)
        r = y - oof
        self.rew_ = ReWNumpy(self.address_size, mean=self.medias[0], seed=self.seed, no_vote=self.no_vote).fit(B, r)
        C, S = self.rew_.votes_loo(B, r)
        self.lambdas_ = {}
        for m in self.medias:
            q = self.rew_.predict_from_votes(C, S, mean=m, contar=False)
            den = float(q @ q)
            self.lambdas_[m] = float(np.clip(r @ q / den, 0.0, 2.0)) if den > 0 else 0.0
        return self

    def predict(self, Z, B, mean: str | None = None) -> np.ndarray:
        m = mean or self.medias[0]
        if m not in self.lambdas_:
            raise ValueError(f"media '{m}' nao foi ajustada no fit (medias: {self.medias})")
        return self.ridge_.predict(np.asarray(Z, dtype=float)) + self.lambdas_[m] * self.rew_.predict(B, mean=m)

    def size_bytes(self) -> int:
        return self.rew_.size_bytes() + int(self.ridge_.coef_.nbytes)

    def describe(self) -> dict:
        return {**self.rew_.describe(), "lambda": self.lambdas_, "alpha_ridge": float(self.ridge_.alpha_)}


class ReWBoost(_ComReW):
    """Boosting de ReWs: F_m = F_{m-1} + eta * ReW_m, cada ReW_m treinada no residuo leave-one-out."""

    def __init__(self, address_size: int, estagios: int, eta: float, mean: str = "simples", seed: int = 0,
                 no_vote: str = "media_treino"):
        if estagios < 1:
            raise ValueError("estagios precisa ser >= 1")
        if not (0.0 < eta <= 1.0):
            raise ValueError(f"eta precisa estar em (0, 1], veio {eta}")
        self.address_size = int(address_size)
        self.estagios = int(estagios)
        self.eta = float(eta)
        self.mean = _check_signed([mean])[0]
        self.seed = int(seed)
        self.no_vote = no_vote

    def fit(self, B, y) -> "ReWBoost":
        y = np.asarray(y, dtype=float)
        self.f0_ = float(np.mean(y))
        F = np.full(len(y), self.f0_)
        self.estagios_: list[ReWNumpy] = []
        self.rmse_loo_ = []
        for m in range(self.estagios):
            r = y - F
            rew = ReWNumpy(self.address_size, mean=self.mean, seed=_semente(self.seed, 2, m),
                           no_vote=self.no_vote).fit(B, r)
            F = F + self.eta * rew.predict_loo(B, r)
            self.estagios_.append(rew)
            self.rmse_loo_.append(float(np.sqrt(np.mean((y - F) ** 2))))
        self.rew_ = self.estagios_[0]
        return self

    def predict(self, B, estagios: int | None = None) -> np.ndarray:
        m = self.estagios if estagios is None else int(estagios)
        if not (1 <= m <= len(self.estagios_)):
            raise ValueError(f"estagios precisa estar entre 1 e {len(self.estagios_)}, veio {m}")
        p = np.full(np.asarray(B).shape[0], self.f0_)
        sem = 0
        for rew in self.estagios_[:m]:
            p += self.eta * rew.predict(B)
            sem = max(sem, rew.last_no_vote_)
        self._last_no_vote = sem
        return p

    @property
    def last_no_vote_(self) -> int:
        return getattr(self, "_last_no_vote", 0)

    def size_bytes(self) -> int:
        return sum(r.size_bytes() for r in self.estagios_)

    def describe(self) -> dict:
        return {**self.estagios_[0].describe(), "estagios": len(self.estagios_), "rmse_loo": self.rmse_loo_}
