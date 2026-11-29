# wnn-ames/tests/test_stats.py
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from wnn_ames.protocol import make_splits
from wnn_ames.stats import corrected_resampled_ttest, friedman_nemenyi, holm, pairwise_tests


def test_t_corrigido_bate_com_a_formula():
    rng = np.random.default_rng(0)
    a = rng.normal(0.15, 0.01, 50)
    b = a - rng.normal(0.01, 0.005, 50)
    res = corrected_resampled_ttest(a, b, n_treino=2340, n_teste=585, k=5, r=10)
    d = a - b
    ep = np.sqrt((1 / 50 + 585 / 2340) * d.var(ddof=1))
    assert res.t == pytest.approx(d.mean() / ep)
    assert res.p == pytest.approx(2 * stats.t.sf(abs(d.mean() / ep), 49))
    # a correcao deixa o teste mais conservador que o t pareado ingenuo
    assert res.p > stats.ttest_rel(a, b).pvalue


def test_t_corrigido_variancia_zero_e_tamanho_errado():
    a = np.full(10, 0.2)
    assert corrected_resampled_ttest(a, a, 100, 25, k=5, r=2).p == 1.0
    with pytest.raises(ValueError, match="k\\*r"):
        corrected_resampled_ttest(a, a, 100, 25, k=5, r=3)


def test_holm_exemplo_classico():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])


def test_friedman_ranks_e_pares():
    rng = np.random.default_rng(1)
    linhas = []
    for rep in range(2):
        for fold in range(5):
            base = rng.normal(0, 0.002)
            for modelo, nivel in (("bom", 0.10), ("medio", 0.12), ("ruim", 0.20)):
                linhas.append({"modelo": modelo, "rep": rep, "fold": fold, "rmse": nivel + base + rng.normal(0, 0.001),
                               "n_treino": 80, "n_teste": 20})
    df = pd.DataFrame(linhas)
    fr = friedman_nemenyi(df, "rmse")
    assert fr["rank_medio"].index.tolist() == ["bom", "medio", "ruim"]
    assert fr["rank_medio"].iloc[0] == pytest.approx(1.0)
    pares = pairwise_tests(df, "rmse", k=5, r=2)
    assert len(pares) == 3 and (pares["p_holm"] >= pares["p"]).all()


def test_particoes_cobrem_tudo_uma_vez_por_repeticao():
    splits = make_splits(103, folds=5, repeticoes=3, semente=7)
    assert len(splits) == 15
    for rep in range(3):
        teste = np.concatenate([s.test_idx for s in splits if s.rep == rep])
        assert np.array_equal(np.sort(teste), np.arange(103))
    assert not np.array_equal(splits[0].test_idx, splits[5].test_idx)        # repeticoes diferentes
    again = make_splits(103, folds=5, repeticoes=3, semente=7)
    assert all(np.array_equal(a.test_idx, b.test_idx) for a, b in zip(splits, again, strict=True))
