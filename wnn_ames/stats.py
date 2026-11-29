# wnn-ames/wnn_ames/stats.py
"""Testes estatisticos para comparar modelos num UNICO dataset.

Principal: teste t corrigido para validacao cruzada repetida (Nadeau & Bengio,
2003; versao para r x k-fold de Bouckaert & Frank, 2004). Os folds de uma
CV compartilham dados de treino, entao a variancia das diferencas e
subestimada; a correcao multiplica a variancia por (1/(k r) + n_teste/n_treino).
Comparacoes multiplas: Holm.

Descritivo: Friedman + Nemenyi (Demsar, 2006) sobre os folds. O teste foi
pensado para varios datasets; com folds de um dataset so as observacoes nao
sao independentes, por isso aqui ele entra so como ranking medio.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class TTestResult:
    diferenca_media: float
    t: float
    p: float
    ic95: tuple[float, float]
    gl: int


def corrected_resampled_ttest(a: np.ndarray, b: np.ndarray, n_treino: float, n_teste: float,
                              k: int, r: int) -> TTestResult:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a e b precisam ser vetores 1D pareados")
    if len(a) != k * r:
        raise ValueError(f"esperava k*r = {k * r} pares, recebeu {len(a)}")
    d = a - b
    media = float(d.mean())
    var = float(d.var(ddof=1))
    gl = k * r - 1
    var_corr = (1.0 / (k * r) + n_teste / n_treino) * var
    if var_corr == 0.0:
        t = 0.0 if media == 0.0 else float(np.sign(media) * np.inf)
        p = 1.0 if media == 0.0 else 0.0
        return TTestResult(media, t, p, (media, media), gl)
    ep = float(np.sqrt(var_corr))
    t = media / ep
    p = float(2 * stats.t.sf(abs(t), gl))
    q = float(stats.t.ppf(0.975, gl))
    return TTestResult(media, t, p, (media - q * ep, media + q * ep), gl)


def holm(pvals: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, float)
    m = len(p)
    ordem = np.argsort(p)
    ajust = np.empty(m)
    acumulado = 0.0
    for pos, i in enumerate(ordem):
        acumulado = max(acumulado, min(1.0, (m - pos) * p[i]))
        ajust[i] = acumulado
    return ajust


def pairwise_tests(df: pd.DataFrame, metrica: str, k: int, r: int) -> pd.DataFrame:
    """Todas as comparacoes par a par (A - B) da metrica por fold, com Holm."""
    tab = df.pivot_table(index=["rep", "fold"], columns="modelo", values=metrica)
    if tab.isna().any().any():
        raise ValueError("ha modelos sem resultado em algum fold; complete o experimento antes")
    n_treino = float(df["n_treino"].mean())
    n_teste = float(df["n_teste"].mean())
    linhas = []
    for a, b in itertools.combinations(tab.columns, 2):
        res = corrected_resampled_ttest(tab[a].to_numpy(), tab[b].to_numpy(), n_treino, n_teste, k, r)
        linhas.append({"A": a, "B": b, "dif_media_A_menos_B": res.diferenca_media, "ic95_inf": res.ic95[0],
                       "ic95_sup": res.ic95[1], "t": res.t, "gl": res.gl, "p": res.p})
    out = pd.DataFrame(linhas)
    out["p_holm"] = holm(out["p"].to_numpy())
    return out


def friedman_nemenyi(df: pd.DataFrame, metrica: str, alpha: float = 0.05, menor_melhor: bool = True) -> dict:
    tab = df.pivot_table(index=["rep", "fold"], columns="modelo", values=metrica)
    if tab.isna().any().any():
        raise ValueError("ha modelos sem resultado em algum fold")
    valores = tab.to_numpy() if menor_melhor else -tab.to_numpy()
    ranks = np.apply_along_axis(stats.rankdata, 1, valores)
    n, k = ranks.shape
    estat, p = stats.friedmanchisquare(*[valores[:, j] for j in range(k)])
    q = float(stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2))
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    rank_medio = pd.Series(ranks.mean(axis=0), index=tab.columns).sort_values()
    return {"estatistica": float(estat), "p": float(p), "cd": float(cd), "n_blocos": int(n),
            "rank_medio": rank_medio}
