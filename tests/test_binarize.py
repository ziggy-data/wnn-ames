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


# --------------------------------------------------------------------------- bits por importancia
def test_bits_por_importancia_no_binarizer():
    rng = np.random.default_rng(0)
    num = rng.normal(size=(200, 3))
    y = 3 * num[:, 0] + 0.5 * num[:, 1] + 0.05 * rng.normal(size=200)    # a 3a variavel nao importa
    blocos = _blocks(num, np.zeros((200, 1)), np.zeros((200, 2)))
    for codificacao in ("termometro_linear", "termometro_quantis"):
        b = Binarizer(codificacao, 64, importancia=2.0).fit(blocos, y)
        bits = b.bits_por_variavel_
        assert bits.sum() == 64 * 3 and bits.min() >= 2 and bits[0] > bits[1] > bits[2]
        B = b.transform(blocos)
        assert B.shape == (200, 64 * 3 + 3) and set(np.unique(B)) <= {0, 1}
        # termometro: dentro de cada variavel os bits sao monotonos (1s antes dos 0s)
        inicio = 0
        for nb in bits:
            parte = B[:, inicio:inicio + nb]
            assert np.all(np.diff(parte.astype(int), axis=1) <= 0)
            inicio += nb


def test_importancia_zero_igual_ao_binarizer_antigo_e_validacoes():
    rng = np.random.default_rng(1)
    num = rng.normal(size=(50, 2))
    blocos = _blocks(num)
    y = num[:, 0]
    a = Binarizer("termometro_quantis", 8).fit(blocos)
    b = Binarizer("termometro_quantis", 8, importancia=0.0).fit(blocos, y)
    assert np.array_equal(a.transform(blocos), b.transform(blocos))
    with pytest.raises(ValueError, match="precisa do alvo"):
        Binarizer("termometro_quantis", 8, importancia=1.0).fit(blocos)
    with pytest.raises(ValueError, match="so valem para os termometros"):
        Binarizer("onehot_quantis", 8, importancia=1.0)
    with pytest.raises(ValueError, match=">= 0"):
        Binarizer("termometro_linear", 8, importancia=-1.0)
