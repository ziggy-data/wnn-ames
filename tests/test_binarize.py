# wnn-ames/tests/test_binarize.py
import numpy as np
import pandas as pd
import pytest

from wnn_ames.binarize import Binarizer
from wnn_ames.preprocess import AmesPreprocessor, Blocks


def _blocks(num, ind=None, cat=None):
    num = np.asarray(num, dtype=float)
    n = len(num)
    return Blocks(num=num, ind=np.zeros((n, 0), np.uint8) if ind is None else ind,
                  cat=np.zeros((n, 0), np.uint8) if cat is None else cat)


def test_termometro_linear_limiares_e_monotonia():
    treino = _blocks([[0.0], [10.0]])
    b = Binarizer("termometro_linear", 4).fit(treino)
    assert np.allclose(b.thresholds_, [[2.0, 4.0, 6.0, 8.0]])
    B = b.transform(_blocks([[-5.0], [0.0], [5.0], [9.0], [50.0]]))
    assert B.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]


def test_termometro_quantis_usa_so_o_treino():
    rng = np.random.default_rng(1)
    treino = _blocks(rng.exponential(size=(500, 1)))
    b = Binarizer("termometro_quantis", 3).fit(treino)
    esperado = np.quantile(treino.num[:, 0], [0.25, 0.5, 0.75])
    assert np.allclose(b.thresholds_[0], esperado)
    B = b.transform(treino)
    # cada bit do termometro e 1 para ~ (1 - quantil) das amostras de treino
    assert np.allclose(B.mean(axis=0), [0.75, 0.5, 0.25], atol=0.01)
    # padrao termometro: nunca 0 seguido de 1
    assert not np.any(np.diff(B.astype(int), axis=1) > 0)


def test_onehot_acende_exatamente_um_bit_por_variavel():
    rng = np.random.default_rng(2)
    treino = _blocks(rng.normal(size=(200, 3)))
    b = Binarizer("onehot_quantis", 5).fit(treino)
    B = b.transform(_blocks(rng.normal(size=(50, 3)) * 3))
    assert B.shape == (50, 3 * 6)
    assert np.all(B.reshape(50, 3, 6).sum(axis=2) == 1)


def test_coluna_constante_nao_quebra_e_indicadores_entram_inteiros():
    num = np.c_[np.ones(10), np.arange(10.0)]
    ind = (np.arange(10) % 2).astype(np.uint8)[:, None]
    cat = np.eye(10, 2, dtype=np.uint8)
    b = Binarizer("termometro_linear", 8).fit(_blocks(num, ind, cat))
    B = b.transform(_blocks(num, ind, cat))
    assert B.shape == (10, 2 * 8 + 1 + 2) == (10, b.n_bits_)
    assert set(np.unique(B)) <= {0, 1}
    assert np.all(B[:, :8] == 0)                      # constante: nenhum limiar ultrapassado
    assert np.array_equal(B[:, 16], ind[:, 0])


def test_formato_diferente_do_fit_falha():
    b = Binarizer("termometro_quantis", 4).fit(_blocks(np.zeros((5, 2))))
    with pytest.raises(ValueError, match="formato"):
        b.transform(_blocks(np.zeros((5, 3))))


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        Binarizer("gray", 8)
    with pytest.raises(ValueError):
        Binarizer("termometro_linear", 0)
    with pytest.raises(ValueError):
        Binarizer("termometro_linear", True)


def test_preprocessador_ajusta_so_no_treino_e_trata_nivel_novo():
    treino = pd.DataFrame({"a": [1.0, np.nan, 3.0], "c": ["x", "y", None]})
    teste = pd.DataFrame({"a": [np.nan, 10.0], "c": ["z", "x"]})
    p = AmesPreprocessor(["a"], ["c"]).fit(treino)
    blocos = p.transform_blocks(teste)
    assert blocos.num[:, 0].tolist() == [2.0, 10.0]          # mediana do TREINO
    assert blocos.ind[:, 0].tolist() == [1, 0]
    assert p.levels_["c"] == ["None", "x", "y"]
    assert blocos.cat.tolist() == [[0, 0, 0], [0, 1, 0]]     # 'z' nunca visto: so zeros
