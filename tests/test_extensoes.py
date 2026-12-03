# wnn-ames/tests/test_extensoes.py
"""Extensoes da ReW (wnn_ames/extensoes.py): calibracao leave-one-out, ReW nos residuos de um Ridge e
boosting de ReWs, num problema sintetico com parte linear e parte nao linear."""
import numpy as np
import pytest

from wnn_ames.extensoes import ClusReWNumpy, ReWBoost, ReWCalibrada, ReWComite, ReWResiduo, _semente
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


def test_comite_e_a_media_dos_membros_e_o_de_um_membro_e_a_rew():
    (_, B, y), (_, Bt, yt) = _problema()
    um = ReWComite(16, 1, mean="simples", seed=11).fit(B, y)
    sozinha = ReWNumpy(16, mean="simples", seed=11).fit(B, y)
    np.testing.assert_array_equal(um.predict(Bt), sozinha.predict(Bt))   # membro 0 = a propria semente
    tres = ReWComite(16, 3, mean="simples", seed=11).fit(B, y)
    assert tres.sementes() == [11, _semente(11, 5, 1), _semente(11, 5, 2)]
    assert len({tuple(r.mapping_[:20]) for r in tres.membros_}) == 3       # um mapeamento por membro
    for media in ("simples", "exponencial", "harmonica"):
        esperado = np.mean([ReWNumpy(16, mean="simples", seed=s).fit(B, y).predict(Bt, mean=media)
                            for s in tres.sementes()], axis=0)
        np.testing.assert_allclose(tres.predict(Bt, mean=media), esperado, rtol=0, atol=1e-12)
    assert tres.size_bytes() == sum(r.size_bytes() for r in tres.membros_)
    assert tres.describe()["membros"] == 3
    with pytest.raises(ValueError, match="membros"):
        ReWComite(16, 0)


def test_comite_reaproveita_votos_so_na_mesma_entrada():
    (_, B, y), (_, Bt, _) = _problema()
    comite = ReWComite(16, 2, mean="simples", seed=3).fit(B, y)
    p1 = comite.predict(Bt)
    votos = comite._cache[1]
    assert comite.predict(Bt.copy(), mean="exponencial").shape == p1.shape
    assert comite._cache[1] is votos                                       # mesma entrada: mesmos votos
    np.testing.assert_array_equal(comite.predict(Bt), p1)
    assert not votos[0][0].flags.writeable                                 # cache somente leitura
    parte = comite.predict(Bt[:10])                                         # entrada nova: recalcula
    assert comite._cache[1] is not votos
    np.testing.assert_array_equal(parte, p1[:10])
    with pytest.raises(RuntimeError, match="antes do fit"):
        ReWComite(16, 2).predict(Bt)


def test_comite_conta_sem_voto_so_quando_nenhum_membro_vota():
    B = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=np.int8)
    comite = ReWComite(4, 2, mean="simples", seed=1).fit(B, np.array([1.0, 3.0]))
    nunca_visto = np.array([[1, 0, 1, 0]], dtype=np.int8)                   # nenhum membro conhece
    np.testing.assert_allclose(comite.predict(nunca_visto), [2.0])          # media do treino
    assert comite.last_no_vote_ == 1 and comite.last_n_ == 1
    comite.predict(B)
    assert comite.last_no_vote_ == 0
