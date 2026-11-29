# wnn-ames/tests/test_proximos_passos.py
"""Funcoes auxiliares da triagem dos proximos passos (experimentos/proximos_passos.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from wnn_ames.binarize import Binarizer
from wnn_ames.preprocess import Blocks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimentos"))
import proximos_passos as pp  # noqa: E402


def _dados(n=300, semente=0):
    rng = np.random.default_rng(semente)
    X = rng.normal(size=(n, 4))
    X[:, 3] = rng.integers(1, 6, n)                      # variavel discreta, 5 niveis
    y = 3 * X[:, 0] + X[:, 1] + 0.1 * rng.normal(size=n)  # X[:, 2] nao importa
    return X, y


def test_bits_por_importancia_soma_minimo_e_ordem():
    X, y = _dados()
    bits = pp.bits_por_importancia(X, y, total=400, minimo=16, expoente=1.0)
    assert bits.sum() == 400
    assert bits.min() >= 16
    assert bits[0] > bits[1] > bits[2]                    # segue |Spearman(x, y)|
    quadrado = pp.bits_por_importancia(X, y, total=400, minimo=16, expoente=2.0)
    assert quadrado.sum() == 400 and quadrado[0] > bits[0]  # expoente maior concentra mais


def test_bits_por_importancia_falha_cedo():
    X, y = _dados()
    with pytest.raises(ValueError, match="menor que o minimo"):
        pp.bits_por_importancia(X, y, total=10, minimo=16)
    with pytest.raises(ValueError, match="importancias invalidas"):
        pp.bits_por_importancia(np.ones_like(X), y, total=400, minimo=16)


def test_binarizador_por_variavel_igual_ao_do_pacote_com_bits_iguais():
    X, _ = _dados()
    rng = np.random.default_rng(1)
    blocos = Blocks(num=X, ind=rng.integers(0, 2, (len(X), 2)).astype(np.uint8),
                    cat=rng.integers(0, 2, (len(X), 3)).astype(np.uint8))
    novos = Blocks(num=X[:50] + 0.05, ind=blocos.ind[:50], cat=blocos.cat[:50])
    pacote = Binarizer("termometro_quantis", 32).fit(blocos)
    por_variavel = pp.BinarizadorPorVariavel(np.full(X.shape[1], 32)).fit(blocos)
    for b in (blocos, novos):
        assert np.array_equal(pacote.transform(b), por_variavel.transform(b))


def test_binarizador_por_variavel_recusa_formato_errado():
    X, _ = _dados()
    blocos = Blocks(num=X, ind=np.zeros((len(X), 0), np.uint8), cat=np.zeros((len(X), 0), np.uint8))
    with pytest.raises(ValueError, match="incompativeis"):
        pp.BinarizadorPorVariavel(np.full(3, 8)).fit(blocos)
