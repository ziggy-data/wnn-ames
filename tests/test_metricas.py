# wnn-ames/tests/test_metricas.py
"""Metricas do protocolo num caso feito a mao."""
import math

import numpy as np
import pytest

from wnn_ames.protocol import metrics


def test_metricas_num_caso_conhecido():
    y = np.log(np.array([100_000.0, 200_000.0, 300_000.0, 400_000.0]))
    p = y + np.array([0.1, -0.1, 0.2, 0.0])
    m = metrics(y, p)
    assert m["rmse"] == pytest.approx(math.sqrt((0.01 + 0.01 + 0.04) / 4))
    assert m["mae"] == pytest.approx(0.1)
    assert m["vies"] == pytest.approx(0.05)                      # > 0: superestima
    assert m["medae"] == pytest.approx(0.1)                      # mediana de [0,1 0,1 0,2 0]
    preco, preco_p = np.exp(y), np.exp(p)
    assert m["vies_usd"] == pytest.approx(np.mean(preco_p - preco))
    assert m["mape"] == pytest.approx(np.mean(np.abs(preco_p - preco) / preco))
    assert m["msle"] == pytest.approx(np.mean((np.log1p(preco) - np.log1p(preco_p)) ** 2))
    assert m["msle"] == pytest.approx(m["rmse"] ** 2, rel=1e-4)  # com precos altos, log1p ~ log


def test_previsao_perfeita():
    y = np.log(np.array([150_000.0, 250_000.0]))
    m = metrics(y, y.copy())
    assert m["rmse"] == m["mae"] == m["vies"] == m["medae"] == m["msle"] == m["mape"] == 0.0
    assert m["r2"] == 1.0
