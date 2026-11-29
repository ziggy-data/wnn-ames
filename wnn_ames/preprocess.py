# wnn-ames/wnn_ames/preprocess.py
"""Pre-processamento tabular comum a TODOS os modelos.

Tudo e ajustado so com os dados de treino de cada fold (sem vazamento):
- numericas: imputacao pela mediana + indicador de ausencia para colunas
  que tinham NaN no treino;
- categoricas: NaN vira o nivel "None" e entra no one-hot; nivel nunca visto
  no treino vira linha so de zeros.

Os modelos com peso recebem [numericas padronizadas | indicadores | one-hot].
As WNNs recebem os mesmos blocos, mas as numericas passam pelo Binarizer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass
class Blocks:
    num: np.ndarray       # (N, p) numericas imputadas, escala original
    ind: np.ndarray       # (N, q) indicadores de ausencia 0/1
    cat: np.ndarray       # (N, m) one-hot 0/1


class AmesPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, numeric: list[str], categorical: list[str]):
        self.numeric = numeric
        self.categorical = categorical

    # --- ajuste -----------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None):
        self._check_columns(X)
        Xn = X[self.numeric].to_numpy(dtype=float)
        todos_nan = np.isnan(Xn).all(axis=0)
        if todos_nan.any():
            cols = [c for c, t in zip(self.numeric, todos_nan, strict=True) if t]
            raise ValueError(f"colunas numericas sem nenhum valor no treino deste fold: {cols}")
        self.medians_ = np.nanmedian(Xn, axis=0)
        self.indicator_idx_ = np.flatnonzero(np.isnan(Xn).any(axis=0))
        cheio = np.where(np.isnan(Xn), self.medians_, Xn)
        self.mean_ = cheio.mean(axis=0)
        escala = cheio.std(axis=0)
        escala[escala == 0] = 1.0
        self.scale_ = escala
        self.levels_ = {
            c: sorted(X[c].fillna("None").astype(str).unique().tolist()) for c in self.categorical
        }
        return self

    # --- transformacao ------------------------------------------------------
    def transform_blocks(self, X: pd.DataFrame) -> Blocks:
        self._check_fitted()
        self._check_columns(X)
        Xn = X[self.numeric].to_numpy(dtype=float)
        nan = np.isnan(Xn)
        num = np.where(nan, self.medians_, Xn)
        ind = nan[:, self.indicator_idx_].astype(np.uint8)
        partes = []
        for c in self.categorical:
            valores = X[c].fillna("None").astype(str).to_numpy()
            niveis = np.asarray(self.levels_[c], dtype=object)
            partes.append((valores[:, None] == niveis[None, :]).astype(np.uint8))
        cat = np.hstack(partes) if partes else np.zeros((len(X), 0), dtype=np.uint8)
        if not np.all(np.isfinite(num)):
            raise ValueError("valores nao finitos nas numericas depois da imputacao")
        return Blocks(num=num, ind=ind, cat=cat)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        b = self.transform_blocks(X)
        return np.hstack([(b.num - self.mean_) / self.scale_, b.ind, b.cat]).astype(np.float64)

    def feature_names(self) -> list[str]:
        self._check_fitted()
        nomes = list(self.numeric)
        nomes += [f"ausente_{self.numeric[i]}" for i in self.indicator_idx_]
        nomes += [f"{c}={v}" for c in self.categorical for v in self.levels_[c]]
        return nomes

    # --- checagens ----------------------------------------------------------
    def _check_columns(self, X: pd.DataFrame) -> None:
        faltando = [c for c in (*self.numeric, *self.categorical) if c not in X.columns]
        if faltando:
            raise ValueError(f"colunas faltando na entrada: {faltando}")

    def _check_fitted(self) -> None:
        if not hasattr(self, "medians_"):
            raise RuntimeError("AmesPreprocessor usado antes do fit()")
