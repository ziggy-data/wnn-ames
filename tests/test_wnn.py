# wnn-ames/tests/test_wnn.py
import numpy as np
import pytest

pytest.importorskip("wisardpkg")

from wnn_ames.wnn import (CReWRegressor, NoVoteError, ReWRegressor, check_binary, make_mapping,  # noqa: E402
                          make_mean)


def _dados(n=300, bits=96, seed=0):
    rng = np.random.default_rng(seed)
    B = (rng.random((n, bits)) < 0.5).astype(np.uint8)
    y = 11 + B[:, :8].sum(axis=1) * 0.1 + rng.normal(0, 0.05, n)
    return B, y


def test_mapeamento_cobre_todos_os_bits_e_e_reprodutivel():
    m1 = make_mapping(10, 4, np.random.default_rng(3))
    m2 = make_mapping(10, 4, np.random.default_rng(3))
    assert m1 == m2
    assert len(m1) == 12 and set(range(10)) <= set(m1)   # 2 posicoes extras completam a ultima RAM


def test_rew_reprodutivel_pela_semente():
    B, y = _dados()
    p1 = ReWRegressor(16, mean="potencia2", seed=5).fit(B, y).predict(B[:50])
    p2 = ReWRegressor(16, mean="potencia2", seed=5).fit(B, y).predict(B[:50])
    p3 = ReWRegressor(16, mean="potencia2", seed=6).fit(B, y).predict(B[:50])
    assert np.array_equal(p1, p2)
    assert not np.array_equal(p1, p3)


def test_predicao_exata_num_caso_conhecido():
    B = np.zeros((2, 4), np.uint8)
    y = np.array([10.0, 12.0])
    for media in ("simples", "potencia2", "harmonica"):
        m = ReWRegressor(2, mean=media, seed=0).fit(B, y)
        assert m.predict(np.zeros((1, 4), np.uint8))[0] == pytest.approx(11.0)


def test_sem_voto_cai_na_media_do_treino_ou_falha():
    B = np.zeros((3, 4), np.uint8)
    y = np.array([10.0, 11.0, 12.0])
    nunca_visto = np.ones((2, 4), np.uint8)
    m = ReWRegressor(2, seed=0, no_vote="media_treino").fit(B, y)
    assert np.allclose(m.predict(nunca_visto), 11.0)
    assert m.last_no_vote_ == 2
    m_erro = ReWRegressor(2, seed=0, no_vote="erro").fit(B, y)
    with pytest.raises(NoVoteError):
        m_erro.predict(nunca_visto)


def test_troca_de_media_sem_retreinar():
    B, y = _dados()
    m = ReWRegressor(16, mean="simples", seed=1).fit(B, y)
    a = m.predict(B[:30], mean="simples")
    b = m.predict(B[:30], mean="potencia2")
    c = m.predict(B[:30], mean="simples")
    assert np.array_equal(a, c) and not np.array_equal(a, b)


def test_entradas_invalidas_falham():
    B, y = _dados()
    with pytest.raises(ValueError, match="0/1"):
        check_binary(np.array([[0, 2, 1]]))
    with pytest.raises(ValueError, match="inteira"):
        check_binary(np.array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="64"):
        ReWRegressor(65).fit(np.zeros((2, 100), np.uint8), [1.0, 2.0])
    with pytest.raises(ValueError, match="maior"):
        ReWRegressor(8).fit(np.zeros((2, 4), np.uint8), [1.0, 2.0])
    with pytest.raises(ValueError, match="positivo"):
        ReWRegressor(8).fit(B, y - 20)
    m = ReWRegressor(8).fit(B, y)
    with pytest.raises(ValueError, match="bits"):
        m.predict(B[:, :-1])


def test_medias_com_bug_na_biblioteca_sao_recusadas():
    for nome in ("mediana", "geometrica"):
        with pytest.raises(ValueError, match="nao suportada"):
            make_mean(nome)


def test_crew_respeita_limite_e_prediz_finito():
    B, y = _dados(n=200)
    m = CReWRegressor(16, min_score=0.0, threshold=100, limit=3, mean="potencia2", seed=2).fit(B, y)
    p = m.predict(B[:40])
    assert np.all(np.isfinite(p))
    d = m.describe()
    assert 1 <= d["n_rews"] <= 3
    assert sum(d["exemplos_por_rew"]) >= len(y)   # um exemplo pode treinar mais de uma ReW


def test_dataset_empacotado_igual_ao_de_listas():
    import wisardpkg as wp

    from wnn_ames.wnn import _dataset
    rng = np.random.default_rng(4)
    for n_bits in (13, 16, 1001):
        B = (rng.random((7, n_bits)) < 0.4).astype(np.uint8)
        y = rng.random(7) + 10
        rapido = _dataset(B, y)
        lento = wp.DataSet(B.tolist(), y.tolist())
        assert len(rapido) == len(lento) == 7
        for i in range(7):
            assert rapido.get(i).list() == lento.get(i).list() == B[i].tolist()
            assert rapido.getY(i) == pytest.approx(lento.getY(i))
