# wnn-ames/tests/test_extensoes.py
"""Extensoes da ReW (wnn_ames/extensoes.py): calibracao leave-one-out, ReW nos residuos de um Ridge e
boosting de ReWs, num problema sintetico com parte linear e parte nao linear."""
import numpy as np
import pytest

from wnn_ames.extensoes import ClusReWNumpy, ReWBoost, ReWCalibrada, ReWResiduo
from wnn_ames.rew import ReWNumpy

ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def _termometro(X, limiares):
    return (X[:, :, None] > limiares[None, :, :]).reshape(len(X), -1).astype(np.int8)


def _problema(n=600, n_teste=400, semente=0):
    rng = np.random.default_rng(semente)
    X = rng.uniform(-1, 1, size=(n + n_teste, 4))
    y = 10 + X @ np.array([1.0, -0.6, 0.4, 0.0]) + 0.6 * np.sin(4 * X[:, 0]) * (X[:, 1] > 0)
    y += 0.05 * rng.normal(size=len(y))
    limiares = np.quantile(X[:n], np.arange(1, 33) / 33, axis=0).T
    B = _termometro(X, limiares)
    Z = (X - X[:n].mean(axis=0)) / X[:n].std(axis=0)
    return (Z[:n], B[:n], y[:n]), (Z[n:], B[n:], y[n:])


def _rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def test_calibracao_loo_corrige_o_encolhimento():
    (_, B, y), (_, Bt, yt) = _problema()
    base = ReWNumpy(16, mean="simples", seed=1).fit(B, y)
    cal = ReWCalibrada(16, ["simples", "mediana"], metodo="linear", seed=1).fit(B, y)
    assert cal.inclinacoes_["simples"] > 1.0                       # a ReW encolhe: precisa esticar
    assert _rmse(yt, cal.predict(Bt)) < _rmse(yt, base.predict(Bt))
    iso = ReWCalibrada(16, ["simples"], metodo="isotonica", seed=1).fit(B, y)
    p = iso.predict(Bt)
    assert np.all(np.isfinite(p)) and _rmse(yt, p) < _rmse(yt, base.predict(Bt))
    with pytest.raises(ValueError, match="nao foi calibrada"):
        iso.predict(Bt, mean="mediana")
    with pytest.raises(ValueError, match="calibracao desconhecida"):
        ReWCalibrada(16, ["simples"], metodo="platt")


def test_rew_nos_residuos_melhora_o_ridge():
    from sklearn.linear_model import RidgeCV
    (Z, B, y), (Zt, Bt, yt) = _problema()
    ridge = RidgeCV(alphas=ALPHAS).fit(Z, y)
    modelo = ReWResiduo(8, ["simples", "aritmetica"], ALPHAS, seed=3).fit(Z, B, y)
    for m in ("simples", "aritmetica"):
        assert 0.0 < modelo.lambdas_[m] <= 2.0
        assert _rmse(yt, modelo.predict(Zt, Bt, mean=m)) < 0.9 * _rmse(yt, ridge.predict(Zt))
    with pytest.raises(ValueError, match="alvo com sinal"):
        ReWResiduo(8, ["harmonica"], ALPHAS)


def test_boosting_de_rews_melhora_com_os_estagios():
    (_, B, y), (_, Bt, yt) = _problema()
    modelo = ReWBoost(16, estagios=4, eta=0.5, mean="simples", seed=5).fit(B, y)
    assert modelo.rmse_loo_[-1] < modelo.rmse_loo_[0]
    erros = [_rmse(yt, modelo.predict(Bt, estagios=m)) for m in (1, 2, 4)]
    assert erros[2] < erros[0]
    mapas = {tuple(r.mapping_[:20]) for r in modelo.estagios_}
    assert len(mapas) == 4                                          # um mapeamento por estagio
    with pytest.raises(ValueError, match="estagios"):
        modelo.predict(Bt, estagios=5)
    with pytest.raises(ValueError, match="eta"):
        ReWBoost(16, estagios=2, eta=0.0)
    with pytest.raises(ValueError, match="alvo com sinal"):
        ReWBoost(16, estagios=2, eta=0.5, mean="exponencial")


def test_clusrew_propria_combina_ou_escolhe_discriminadores():
    (Z, B, y), (Zt, Bt, yt) = _problema()
    um = ClusReWNumpy([16], mean="simples", seed=7).fit(Z, B, y)
    unica = ReWNumpy(16, mean="simples", seed=7)
    np.testing.assert_allclose(um.predict(Bt, beta=0.0), um.discriminadores_[0].predict(Bt))
    tres = ClusReWNumpy([16, 12, 20], mean="simples", seed=7).fit(Z, B, y)
    assert sum(tres.tamanhos_) == len(y) and len(tres.discriminadores_) == 3
    assert [d.address_size for d in tres.discriminadores_] == [16, 12, 20]   # tupla por discriminador
    for beta in (0.0, 1.0, 4.0, np.inf):
        p = tres.predict(Bt, beta=beta)
        assert p.shape == yt.shape and np.all(np.isfinite(p))
    with pytest.raises(ValueError, match="beta"):
        tres.predict(Bt, beta=-1.0)
    with pytest.raises(ValueError, match="minimo"):
        ClusReWNumpy([16] * 8, seed=7, min_exemplos=100).fit(Z, B, y)
    assert unica.address_size == 16
