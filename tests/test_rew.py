# wnn-ames/tests/test_rew.py
"""ReW em numpy (wnn_ames/rew.py): igualdade com a wisardpkg, treino incremental, medias novas e
validacao das entradas."""
import numpy as np
import pytest

from wnn_ames.rew import COMPAT_MEANS, NoVoteError, ReWNumpy, calc_mean, make_mapping


def _termometro(X: np.ndarray, bits: int) -> np.ndarray:
    limiares = np.quantile(X, np.arange(1, bits + 1) / (bits + 1), axis=0).T
    return (X[:, :, None] > limiares[None, :, :]).reshape(len(X), -1).astype(np.int8)


def _dados(n=240, n_teste=80, semente=0):
    """Termometro de 6 variaveis continuas (+1 bit aleatorio, para o total nao dividir a tupla):
    enderecos se repetem, como nos dados reais."""
    rng = np.random.default_rng(semente)
    X = rng.normal(size=(n + n_teste, 6))
    B = np.hstack([_termometro(X, 26), rng.integers(0, 2, (n + n_teste, 1), dtype=np.int8)])
    y = 10 + X @ np.array([1.0, -0.5, 0.3, 0.0, 0.2, 0.1]) + 0.1 * rng.normal(size=n + n_teste)
    return B[:n], y[:n], B[n:]


# --------------------------------------------------------------------------- igualdade com a biblioteca
wp = pytest.importorskip("wisardpkg")


def _biblioteca(B, y, Bt, k, media, semente, min_zero=0, min_one=0):
    from wnn_ames.wnn import _dataset, make_mean
    mapa = make_mapping(B.shape[1], k, np.random.default_rng(semente))
    m = wp.RegressionWisard(k, mapping=mapa, mean=make_mean(media), minZero=min_zero, minOne=min_one)
    m.train(_dataset(B, y))
    return np.asarray(m.predict(_dataset(Bt)), dtype=float)


@pytest.mark.parametrize("min_zero, min_one", [(0, 0), (1, 0), (0, 2)])
@pytest.mark.parametrize("k", [2, 7, 16, 40])
@pytest.mark.parametrize("media", COMPAT_MEANS)
def test_igual_a_wisardpkg(media, k, min_zero, min_one):
    B, y, Bt = _dados()
    modelo = ReWNumpy(k, mean=media, seed=11, min_zero=min_zero, min_one=min_one).fit(B, y)
    for alvo in (B, Bt):
        esperado = _biblioteca(B, y, alvo, k, media, 11, min_zero, min_one)
        obtido = calc_mean(media, *modelo.votes(alvo))       # bruto: 0.0 quando nenhuma RAM vota
        if media in ("simples", "harmonica"):                # so soma, divisao e inverso: bit a bit
            np.testing.assert_array_equal(obtido, esperado)
        else:                                                # pow/exp/log da libm podem diferir no ultimo bit
            np.testing.assert_allclose(obtido, esperado, rtol=1e-13, atol=0)


def test_igual_ao_wrapper_da_biblioteca_com_sem_voto():
    from wnn_ames.wnn import ReWRegressor
    B, y, Bt = _dados()
    biblioteca = ReWRegressor(40, mean="simples", seed=3).fit(B, y)
    nosso = ReWNumpy(40, mean="simples", seed=3).fit(B, y)
    for media in COMPAT_MEANS:
        np.testing.assert_allclose(nosso.predict(Bt, mean=media), biblioteca.predict(Bt, mean=media),
                                   rtol=1e-13, atol=0)
        assert nosso.last_no_vote_ == biblioteca.last_no_vote_ > 0   # tupla 40: ha amostras sem voto


# --------------------------------------------------------------------------- treino incremental
def test_partial_fit_igual_ao_fit_de_uma_vez():
    B, y, Bt = _dados(n=300)
    junto = ReWNumpy(7, seed=5).fit(B, y)
    partes = ReWNumpy(7, seed=5).fit(B[:100], y[:100]).partial_fit(B[100:220], y[100:220]).partial_fit(B[220:], y[220:])
    for (u1, c1, s1), (u2, c2, s2) in zip(junto.tables_, partes.tables_, strict=True):
        np.testing.assert_array_equal(u1, u2)
        np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(s1, s2)          # mesmas somas, na mesma ordem
    for media in COMPAT_MEANS + ("mediana", "aparada10"):
        np.testing.assert_array_equal(junto.predict(Bt, mean=media), partes.predict(Bt, mean=media))
    assert junto.y_mean_ == pytest.approx(partes.y_mean_, rel=1e-15)


# --------------------------------------------------------------------------- medias novas e corrigidas
def _tres_rams():
    """3 RAMs de 2 bits (mapeamento identidade). No endereco 11 as medias por RAM sao 25, 20 e 10."""
    B = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]], dtype=np.int8)
    return ReWNumpy(2, mapping=list(range(6))).fit(B, [10.0, 30.0, 35.0]), np.ones((1, 6), dtype=np.int8)


def test_medias_num_caso_conhecido():
    modelo, x = _tres_rams()
    assert modelo.predict(x, mean="mediana")[0] == 20.0                     # a Median() da biblioteca da 25
    assert modelo.predict(x, mean="simples")[0] == pytest.approx(125 / 6)   # (75 + 40 + 10) / (3 + 2 + 1)
    assert modelo.predict(x, mean="geometrica")[0] == pytest.approx((25 * 20 * 10) ** (1 / 3))
    esperado = np.log(np.mean(np.exp([25.0, 20.0, 10.0])))
    assert modelo.predict(x, mean="exponencial_correta")[0] == pytest.approx(esperado)
    assert modelo.predict(x, mean="exponencial")[0] == pytest.approx(np.log((1 + np.exp([25, 20, 10]).sum()) / 3))


def test_exponencial_correta_sem_o_mais_um():
    B = np.array([[1, 1]], dtype=np.int8)
    modelo = ReWNumpy(2, mapping=[0, 1]).fit(B, [0.5])
    assert modelo.predict(B, mean="exponencial_correta")[0] == pytest.approx(0.5)
    assert modelo.predict(B, mean="exponencial")[0] == pytest.approx(np.log(1 + np.exp(0.5)))   # como a biblioteca


def test_media_aparada():
    C = np.ones((5, 2))
    S = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0], [100.0, 5.0]])
    C[4, 1] = 0.0                                               # 2a amostra: so 4 RAMs votam
    np.testing.assert_allclose(calc_mean("aparada25", C, S), [3.0, 5.0])   # 1 de cada lado / 1 de cada lado
    np.testing.assert_allclose(calc_mean("aparada10", C, S), [22.0, 5.0])  # nada aparado


def test_alvo_negativo_e_sem_voto_pela_contagem():
    B, y, Bt = _dados()
    r = y - y.mean()                                             # residuos: alvo com sinal
    modelo = ReWNumpy(16, seed=1).fit(B, r)
    p = modelo.predict(Bt)
    assert np.all(np.isfinite(p)) and (p < 0).any() and (p > 0).any()
    zeros = np.zeros((1, B.shape[1]), dtype=np.int8)
    uns = np.ones((1, B.shape[1]), dtype=np.int8)
    x = np.vstack([zeros, uns])
    C, _ = modelo.votes(x)
    assert C.shape == (modelo.n_rams_, 2)
    modelo_erro = ReWNumpy(40, seed=1, no_vote="erro").fit(B[:5], r[:5])
    with pytest.raises(NoVoteError):
        modelo_erro.predict(Bt)


def test_entradas_invalidas_falham():
    B, y, Bt = _dados()
    with pytest.raises(ValueError, match="media desconhecida"):
        ReWNumpy(8, mean="mediana_da_biblioteca")
    with pytest.raises(ValueError, match="tupla"):
        ReWNumpy(65).fit(B, y)
    with pytest.raises(ValueError, match="tupla"):
        ReWNumpy(8).fit(B[:, :4], y)
    with pytest.raises(ValueError, match="0/1"):
        ReWNumpy(8).fit(B * 2, y)
    with pytest.raises(ValueError, match="finito"):
        ReWNumpy(8).fit(B, np.where(np.arange(len(y)) == 3, np.nan, y))
    with pytest.raises(RuntimeError, match="antes do fit"):
        ReWNumpy(8).predict(Bt)
    modelo = ReWNumpy(8).fit(B, y)
    with pytest.raises(ValueError, match="bits"):
        modelo.predict(Bt[:, :-1])
    with pytest.raises(ValueError, match="mapeamento invalido"):
        ReWNumpy(4, mapping=[0, 1, 2]).fit(B, y)
    with pytest.raises(ValueError, match="positivas"):
        ReWNumpy(8, seed=1).fit(B, y - y.mean()).predict(Bt, mean="geometrica")


# --------------------------------------------------------------------------- leave-one-out e esquecimento
@pytest.mark.parametrize("media", ["simples", "harmonica", "exponencial", "aritmetica", "mediana", "aparada10"])
@pytest.mark.parametrize("min_zero, min_one", [(0, 0), (1, 1)])
def test_loo_igual_a_treinar_sem_o_exemplo(media, min_zero, min_one):
    B, y, _ = _dados(n=120)
    modelo = ReWNumpy(7, seed=2, min_zero=min_zero, min_one=min_one).fit(B, y)
    loo = modelo.predict_loo(B, y, mean=media)
    for i in (0, 17, 63, 119):
        fora = np.arange(len(y)) != i
        sem_i = ReWNumpy(7, seed=2, min_zero=min_zero, min_one=min_one, mapping=modelo.mapping_.tolist())
        sem_i.fit(B[fora], y[fora])
        sem_i.y_mean_ = modelo.y_mean_          # mesmo valor para "sem voto" nos dois
        assert loo[i] == pytest.approx(sem_i.predict(B[i:i + 1], mean=media)[0], rel=1e-12)


def test_loo_recusa_exemplo_fora_do_treino_e_modelo_com_esquecimento():
    B, y, Bt = _dados(n=120)
    modelo = ReWNumpy(16, seed=2).fit(B, y)
    with pytest.raises(ValueError, match="nao esta no treino"):
        modelo.predict_loo(Bt, np.zeros(len(Bt)))
    modelo.decay(0.5)
    with pytest.raises(RuntimeError, match="decay"):
        modelo.predict_loo(B, y)


def test_esquecimento_pesa_mais_os_exemplos_novos():
    B = np.array([[1, 0, 1, 0]] * 3, dtype=np.int8)
    modelo = ReWNumpy(2, mapping=[0, 1, 2, 3]).fit(B, [10.0, 10.0, 10.0])
    assert modelo.decay(1.0).predict(B[:1])[0] == 10.0
    modelo.decay(0.1).partial_fit(B, [20.0, 20.0, 20.0])
    # por endereco: (0,1 * 30 + 60) / (0,1 * 3 + 3) = 63 / 3,3
    assert modelo.predict(B[:1])[0] == pytest.approx(63 / 3.3)
    with pytest.raises(ValueError, match="fator"):
        modelo.decay(0.0)
