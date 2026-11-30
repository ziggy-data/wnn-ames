# wnn-ames/wnn_ames/binarize.py
"""Binarizacao das entradas para as redes sem peso.

Cada variavel numerica (inclusive as ordinais) vira `bits` posicoes:

- termometro_linear:  limiares igualmente espacados entre o minimo e o maximo
  do treino: t_k = min + k (max - min) / (bits + 1), k = 1..bits;
- termometro_quantis: limiares nos quantis k / (bits + 1) do treino, que
  acompanham a distribuicao (cauda longa nao comprime os bits);
- onehot_quantis:     os mesmos limiares por quantis, mas a variavel acende
  UM bit so (a faixa onde cai), em bits + 1 posicoes.

Bit k do termometro = 1 se x > t_k. Fora da faixa do treino, satura.
Indicadores de ausencia e one-hot das categoricas entram como estao (1 bit cada).

Termometro ajustado por variavel (importancia = gamma > 0): o mesmo total de bits (bits x numero de
variaveis numericas) e dividido em proporcao a |Spearman(x, y)| ** gamma, com um minimo por variavel
(bits_por_importancia). Com gamma = 0 todas recebem `bits`, como antes. O artigo da ReW usou o mesmo
numero de bits para todas as variaveis e cita o ajuste por variavel como trabalho futuro.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .preprocess import Blocks

ENCODINGS = ("termometro_linear", "termometro_quantis", "onehot_quantis")


def bits_por_importancia(Xn: np.ndarray, y: np.ndarray, total: int, minimo: int, expoente: float = 1.0) -> np.ndarray:
    """Divide `total` bits entre as variaveis: `minimo` para cada uma e o resto proporcional a
    |Spearman(x, y)| ** expoente, com arredondamento pelos maiores restos (soma exatamente `total`)."""
    p = Xn.shape[1]
    if total < minimo * p:
        raise ValueError(f"total de bits ({total}) menor que o minimo por variavel x {p} variaveis")
    rho = np.zeros(p)
    for j in range(p):
        if np.ptp(Xn[:, j]) > 0:
            rho[j] = abs(spearmanr(Xn[:, j], y).statistic)
    if not np.all(np.isfinite(rho)) or rho.sum() <= 0:
        raise ValueError("importancias invalidas (Spearman nao finito ou todas zero)")
    peso = rho ** expoente
    cota = (total - minimo * p) * peso / peso.sum()
    bits = np.floor(cota).astype(int)
    falta = (total - minimo * p) - bits.sum()
    bits[np.argsort(-(cota - bits))[:falta]] += 1
    bits += minimo
    if bits.sum() != total:
        raise AssertionError("divisao de bits inconsistente")
    return bits


class Binarizer:
    def __init__(self, encoding: str, bits: int, importancia: float = 0.0):
        if encoding not in ENCODINGS:
            raise ValueError(f"codificacao desconhecida '{encoding}'; use uma de {ENCODINGS}")
        if not isinstance(bits, (int, np.integer)) or isinstance(bits, bool) or bits < 1:
            raise ValueError(f"bits precisa ser inteiro >= 1, veio {bits!r}")
        importancia = float(importancia)
        if not np.isfinite(importancia) or importancia < 0:
            raise ValueError(f"importancia precisa ser >= 0, veio {importancia!r}")
        if importancia > 0 and encoding == "onehot_quantis":
            raise ValueError("bits por importancia so valem para os termometros")
        self.encoding = encoding
        self.bits = int(bits)
        self.importancia = importancia

    def fit(self, blocks: Blocks, y: np.ndarray | None = None) -> "Binarizer":
        Xn = np.asarray(blocks.num, dtype=float)
        if Xn.ndim != 2 or not np.all(np.isfinite(Xn)):
            raise ValueError("Binarizer.fit espera matriz 2D finita (impute antes)")
        self.n_ind_ = blocks.ind.shape[1]
        self.n_cat_ = blocks.cat.shape[1]
        if self.importancia > 0:
            return self._fit_por_variavel(Xn, y)
        self.bits_por_variavel_ = None
        k = np.arange(1, self.bits + 1) / (self.bits + 1)
        if self.encoding == "termometro_linear":
            lo, hi = Xn.min(axis=0), Xn.max(axis=0)
            self.thresholds_ = lo[:, None] + (hi - lo)[:, None] * k[None, :]
        else:
            self.thresholds_ = np.quantile(Xn, k, axis=0).T  # (p, bits), crescente por linha
        self.n_num_ = Xn.shape[1]
        bits_por_var = self.bits + 1 if self.encoding == "onehot_quantis" else self.bits
        self.n_bits_ = self.n_num_ * bits_por_var + self.n_ind_ + self.n_cat_
        return self

    def _fit_por_variavel(self, Xn: np.ndarray, y) -> "Binarizer":
        if y is None:
            raise ValueError("importancia > 0 precisa do alvo no fit (Binarizer.fit(blocos, y))")
        y = np.asarray(y, dtype=float)
        if y.shape != (Xn.shape[0],) or not np.all(np.isfinite(y)):
            raise ValueError("alvo do Binarizer precisa ser 1D, finito, com uma linha por amostra")
        self.n_num_ = Xn.shape[1]
        minimo = max(1, self.bits // 32)                     # 512 bits/variavel -> minimo de 16
        self.bits_por_variavel_ = bits_por_importancia(Xn, y, self.bits * self.n_num_, minimo, self.importancia)
        limiares = []
        for j, b in enumerate(self.bits_por_variavel_):
            k = np.arange(1, b + 1) / (b + 1)
            if self.encoding == "termometro_linear":
                lo, hi = Xn[:, j].min(), Xn[:, j].max()
                limiares.append(lo + (hi - lo) * k)
            else:
                limiares.append(np.quantile(Xn[:, j], k))
        self.thresholds_ = limiares                          # lista: um vetor de limiares por variavel
        self.n_bits_ = int(self.bits_por_variavel_.sum()) + self.n_ind_ + self.n_cat_
        return self

    def transform(self, blocks: Blocks) -> np.ndarray:
        if not hasattr(self, "thresholds_"):
            raise RuntimeError("Binarizer usado antes do fit()")
        Xn = np.asarray(blocks.num, dtype=float)
        if Xn.shape[1] != self.n_num_ or blocks.ind.shape[1] != self.n_ind_ or blocks.cat.shape[1] != self.n_cat_:
            raise ValueError("blocos com formato diferente do usado no fit()")
        if not np.all(np.isfinite(Xn)):
            raise ValueError("Binarizer.transform recebeu valores nao finitos")
        n = Xn.shape[0]
        if self.bits_por_variavel_ is not None:
            num_bits = np.hstack([Xn[:, j][:, None] > t[None, :] for j, t in enumerate(self.thresholds_)])
            B = np.hstack([num_bits, blocks.ind, blocks.cat]).astype(np.uint8)
            if B.shape[1] != self.n_bits_:
                raise AssertionError("numero de bits inconsistente")
            return B
        acima = Xn[:, :, None] > self.thresholds_[None, :, :]            # (N, p, bits)
        if self.encoding == "onehot_quantis":
            faixa = acima.sum(axis=2)                                      # 0..bits
            num_bits = (faixa[:, :, None] == np.arange(self.bits + 1)[None, None, :]).reshape(n, -1)
        else:
            num_bits = acima.reshape(n, -1)
        B = np.hstack([num_bits, blocks.ind, blocks.cat]).astype(np.uint8)
        if B.shape[1] != self.n_bits_:
            raise AssertionError("numero de bits inconsistente")  # protecao contra regressao no codigo
        return B
