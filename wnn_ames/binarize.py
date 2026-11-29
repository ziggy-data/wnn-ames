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
"""
from __future__ import annotations

import numpy as np

from .preprocess import Blocks

ENCODINGS = ("termometro_linear", "termometro_quantis", "onehot_quantis")


class Binarizer:
    def __init__(self, encoding: str, bits: int):
        if encoding not in ENCODINGS:
            raise ValueError(f"codificacao desconhecida '{encoding}'; use uma de {ENCODINGS}")
        if not isinstance(bits, (int, np.integer)) or isinstance(bits, bool) or bits < 1:
            raise ValueError(f"bits precisa ser inteiro >= 1, veio {bits!r}")
        self.encoding = encoding
        self.bits = int(bits)

    def fit(self, blocks: Blocks) -> "Binarizer":
        Xn = np.asarray(blocks.num, dtype=float)
        if Xn.ndim != 2 or not np.all(np.isfinite(Xn)):
            raise ValueError("Binarizer.fit espera matriz 2D finita (impute antes)")
        k = np.arange(1, self.bits + 1) / (self.bits + 1)
        if self.encoding == "termometro_linear":
            lo, hi = Xn.min(axis=0), Xn.max(axis=0)
            self.thresholds_ = lo[:, None] + (hi - lo)[:, None] * k[None, :]
        else:
            self.thresholds_ = np.quantile(Xn, k, axis=0).T  # (p, bits), crescente por linha
        self.n_num_ = Xn.shape[1]
        self.n_ind_ = blocks.ind.shape[1]
        self.n_cat_ = blocks.cat.shape[1]
        bits_por_var = self.bits + 1 if self.encoding == "onehot_quantis" else self.bits
        self.n_bits_ = self.n_num_ * bits_por_var + self.n_ind_ + self.n_cat_
        return self

    def transform(self, blocks: Blocks) -> np.ndarray:
        if not hasattr(self, "thresholds_"):
            raise RuntimeError("Binarizer usado antes do fit()")
        Xn = np.asarray(blocks.num, dtype=float)
        if Xn.shape[1] != self.n_num_ or blocks.ind.shape[1] != self.n_ind_ or blocks.cat.shape[1] != self.n_cat_:
            raise ValueError("blocos com formato diferente do usado no fit()")
        if not np.all(np.isfinite(Xn)):
            raise ValueError("Binarizer.transform recebeu valores nao finitos")
        acima = Xn[:, :, None] > self.thresholds_[None, :, :]            # (N, p, bits)
        n = Xn.shape[0]
        if self.encoding == "onehot_quantis":
            faixa = acima.sum(axis=2)                                      # 0..bits
            num_bits = (faixa[:, :, None] == np.arange(self.bits + 1)[None, None, :]).reshape(n, -1)
        else:
            num_bits = acima.reshape(n, -1)
        B = np.hstack([num_bits, blocks.ind, blocks.cat]).astype(np.uint8)
        if B.shape[1] != self.n_bits_:
            raise AssertionError("numero de bits inconsistente")  # protecao contra regressao no codigo
        return B
