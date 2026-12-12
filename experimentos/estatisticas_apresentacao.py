# wnn-ames/experimentos/estatisticas_apresentacao.py
"""Estatisticas da apresentacao de 10 minutos que nao saem prontas das analises de cada experimento.

Tudo vem dos resultados ja gravados em results/ e dos dados em data/: nada e treinado de novo, salvo a ReW de
um fold (execucao 1, fold 1) para o grafico da calibracao. Todo desvio-padrao e amostral (n - 1) entre os 50
folds (10 execucoes de 5-fold, semente 2026); numa diferenca, e o desvio das diferencas fold a fold, a mesma
variacao que o t corrigido usa.

Saidas em <saida>/:
  estatisticas_folds.csv         por modelo e experimento: RMSE medio, desvio-padrao entre folds, minimo, quartis,
                                 maximo e desvio-padrao entre as 10 execucoes (a media de cada 5-fold)
  propostas_folds.csv            cada proposta contra a ReW original, fold a fold: diferenca, IC 95% e p do t
                                 corrigido, Holm, folds melhores e piores e desvio-padrao das diferencas
                                 (confere com analise/testes_primarios.csv de cada experimento)
  ames_x_parkinsons.csv          por que a proposta 1 nao se repetiu no Parkinson's: |Spearman| de cada medida com
  variaveis_ames_parkinsons.csv  o alvo, divisao dos bits (gamma 1 e 2), correlacao entre as medidas, dimensao
                                 efetiva, quanto do UPDRS o paciente explica (eta^2), Spearman dentro e entre
                                 pacientes e o 1-vizinho mais proximo na voz (execucao 1)
  calibracao_fold_pontos.csv     a calibracao isotonica num fold real: previsao leave-one-out da ReW fixa e preco
  calibracao_fold_escada.csv     real de cada casa do treino (US$ mil) e os degraus da isotonica
  desvios_tempo.csv              tempo de treino e de previsao por modelo (primeira etapa): media e desvio-padrao
  desvios_vies.csv               vies por faixa de preco (quintis do preco real), fold a fold: media e desvio
  desvios_pares.csv              desvio das diferencas fold a fold das triagens e de 1 + 3 contra a 3 no
                                 Parkinson's, e o desvio da taxa de acerto do acionamento dos especialistas
  desvios_rmse_triagens.csv      RMSE medio e desvio-padrao das variantes das duas triagens
  execucao.log

Entradas: results/{experimento, proximos_passos_protocolo, parkinsons, parkinsons_grade_maior,
triagem_trabalhos_futuros, triagem_especialistas}, data/AmesHousing.csv e data/parkinsons_updrs.data.

Uso, da raiz do projeto:
    python experimentos/estatisticas_apresentacao.py --saida results/estatisticas_apresentacao

Com --conferir <pasta>, compara cada CSV com o de mesmo nome naquela pasta (tolerancia 1e-6) e para se algum
numero diferir. Fail-fast: qualquer conferencia que nao bate aborta com o que divergiu.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from wnn_ames.binarize import Binarizer, bits_por_importancia
from wnn_ames.data import load_ames, load_parkinsons
from wnn_ames.preprocess import AmesPreprocessor
from wnn_ames.protocol import derive_seed, make_splits
from wnn_ames.rew import ReWNumpy
from wnn_ames.stats import corrected_resampled_ttest, holm

log = logging.getLogger("estatisticas_apresentacao")

SEMENTE, FOLDS, REPETICOES = 2026, 5, 10
N_FOLDS = FOLDS * REPETICOES
ETAPA_REFIT = 999                  # semente da ReW de cada fold, como no protocolo e nas triagens
REF = "rew_quantis_numpy"          # a ReW original nas propostas
TOL = 1e-9
TOL_CONFERIR = 1e-6               # outra versao do pandas/numpy muda a 7a casa de rho_dentro_paciente
EXPERIMENTOS = {("ames", "etapa1"): "experimento",
                ("ames", "propostas"): "proximos_passos_protocolo",
                ("parkinsons", "principal"): "parkinsons",
                ("parkinsons", "grade_maior"): "parkinsons_grade_maior"}
COM_PROPOSTAS = (("ames", "propostas"), ("parkinsons", "principal"), ("parkinsons", "grade_maior"))
VIES = {"rew_quantis_numpy": "proximos_passos_protocolo", "rew_p3_calibrada": "proximos_passos_protocolo",
        "rew_p1_p3": "proximos_passos_protocolo", "xgboost": "experimento"}
ESPECIALISTAS = ("esp20", "esp40", "esp40_suave", "oraculo20", "oraculo40")
CALIBRACOES = ("exponencial", "calib_lin_loo", "calib_iso_loo", "calib_iso_oof")


def dp(x) -> float:
    """Desvio-padrao amostral (n - 1)."""
    return float(np.std(np.asarray(x, dtype=float), ddof=1))


def ler_jsonl(caminho: Path) -> list[dict]:
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def ler_resultados(results: Path) -> dict:
    """resultados.csv de cada experimento, com os 50 folds de cada modelo."""
    res = {}
    for chave, pasta in EXPERIMENTOS.items():
        df = pd.read_csv(results / pasta / "resultados.csv")
        n = df.groupby("modelo").size()
        if not (n == N_FOLDS).all():
            raise ValueError(f"{pasta}: modelos sem os {N_FOLDS} folds: {n[n != N_FOLDS].to_dict()}")
        res[chave] = df
    return res


# ------------------------------------------------------------------ RMSE por fold e propostas
def estatisticas_folds(res: dict) -> pd.DataFrame:
    linhas = []
    for (conjunto, etapa), df in res.items():
        for modelo, g in df.groupby("modelo"):
            g = g.sort_values(["rep", "fold"])
            v = g["rmse"].to_numpy()
            por_rep = g.groupby("rep")["rmse"].mean().to_numpy()      # uma estimativa de 5-fold por execucao
            if len(v) != N_FOLDS or len(por_rep) != REPETICOES:
                raise ValueError(f"{conjunto}/{etapa}/{modelo}: {len(v)} folds, {len(por_rep)} execucoes")
            q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
            linhas.append({"conjunto": conjunto, "etapa": etapa, "modelo": modelo, "n_folds": len(v),
                           "rmse_medio": v.mean(), "dp_folds": dp(v), "min": v.min(), "q1": q1, "mediana": med,
                           "q3": q3, "max": v.max(), "dp_entre_repeticoes": dp(por_rep), "min_rep": por_rep.min(),
                           "max_rep": por_rep.max()})
    return pd.DataFrame(linhas)


def propostas_folds(res: dict, results: Path) -> pd.DataFrame:
    partes = []
    for conjunto, etapa in COM_PROPOSTAS:
        df = res[(conjunto, etapa)]
        tab = df.pivot_table(index=["rep", "fold"], columns="modelo", values="rmse")
        n_tr, n_te = df["n_treino"].mean(), df["n_teste"].mean()
        b = tab[REF].to_numpy()
        linhas = []
        for m in [c for c in tab.columns if c.startswith("rew_p")]:
            v = tab[m].to_numpy()
            t = corrected_resampled_ttest(v, b, n_tr, n_te, k=FOLDS, r=REPETICOES)
            linhas.append({"conjunto": conjunto, "etapa": etapa, "modelo": m, "rmse": v.mean(), "rmse_ref": b.mean(),
                           "dif": t.diferenca_media, "ic95_inf": t.ic95[0], "ic95_sup": t.ic95[1], "p": t.p,
                           "melhor_em": int((v < b).sum()), "pior_em": int((v > b).sum()),
                           "empates": int((v == b).sum()), "dp_dif": dp(v - b)})
        out = pd.DataFrame(linhas)
        out["p_holm"] = holm(out["p"].to_numpy())
        pasta = EXPERIMENTOS[(conjunto, etapa)]
        oficial = pd.read_csv(results / pasta / "analise" / "testes_primarios.csv").set_index("modelo")
        meu = out.set_index("modelo")
        for col in ("rmse", "dif", "ic95_inf", "ic95_sup", "p", "p_holm", "melhor_em", "pior_em"):
            d = float((meu[col] - oficial.loc[meu.index, col]).abs().max())
            if not d <= TOL:
                raise AssertionError(f"{pasta}: coluna {col} difere de analise/testes_primarios.csv (dif. max. {d})")
        log.info("%s: propostas recalculadas iguais a analise/testes_primarios.csv", pasta)
        partes.append(out)
    return pd.concat(partes, ignore_index=True)


# ------------------------------------------------------------------ Ames x Parkinson's
def _eta2(v, grupo) -> float:
    """ANOVA de um fator: soma de quadrados entre os grupos / soma de quadrados total."""
    v = np.asarray(v, float)
    medias = pd.Series(v).groupby(grupo).transform("mean").to_numpy()
    return float(((medias - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum())


def _resumo_variaveis(Xn: np.ndarray, y: np.ndarray, nomes: list, conjunto: str):
    rho = np.array([spearmanr(Xn[:, j], y).statistic if np.ptp(Xn[:, j]) > 0 else 0.0 for j in range(Xn.shape[1])])
    p = Xn.shape[1]
    bits = {g: bits_por_importancia(Xn, y, 512 * p, 16, g) for g in (1.0, 2.0)}
    M = spearmanr(Xn).statistic                          # correlacao entre as medidas
    fora = np.abs(M[np.triu_indices(p, 1)])
    lam = np.clip(np.linalg.eigvalsh(np.nan_to_num(M)), 0, None)
    tab = pd.DataFrame({"conjunto": conjunto, "variavel": nomes, "rho_alvo": rho, "abs_rho": np.abs(rho),
                        "bits_gamma1": bits[1.0], "bits_gamma2": bits[2.0]}).sort_values("abs_rho", ascending=False)
    r = {"conjunto": conjunto, "variaveis_numericas": p, "abs_rho_max": np.abs(rho).max(),
         "abs_rho_mediana": np.median(np.abs(rho)), "abs_rho_min": np.abs(rho).min(),
         "bits_g1_min": bits[1.0].min(), "bits_g1_max": bits[1.0].max(),
         "bits_g2_min": bits[2.0].min(), "bits_g2_max": bits[2.0].max(),
         "bits_g2_abaixo_de_256": int((bits[2.0] < 256).sum()),
         "entre_variaveis_abs_rho_mediana": np.nanmedian(fora),
         "pares_abs_rho_acima_0_8": float(np.nanmean(fora > 0.8)),
         "dimensao_efetiva": lam.sum() ** 2 / (lam ** 2).sum()}          # participation ratio
    return tab, r


def ames_x_parkinsons(dados_ames: Path, dados_pk: Path, results: Path):
    ames = load_ames(dados_ames, 4000)
    pk = load_parkinsons(dados_pk)                       # confere o sha256 do arquivo oficial da UCI
    bruto = pd.read_csv(dados_pk)
    if not np.allclose(bruto["total_UPDRS"].to_numpy(), pk.y):
        raise AssertionError("linhas do arquivo bruto fora da ordem do load_parkinsons")
    paciente = bruto["subject#"].to_numpy()

    # os folds daqui sao os do experimento do Parkinson's (confere com os indices gravados nas predicoes)
    splits = make_splits(len(pk.y), FOLDS, REPETICOES, SEMENTE)
    idx_exp = {(r["rep"], r["fold"]): np.sort(np.asarray(r["idx"]))
               for r in ler_jsonl(results / "parkinsons" / "predicoes" / "media.jsonl")}
    if len(idx_exp) != N_FOLDS or any(not np.array_equal(np.sort(s.test_idx), idx_exp[(s.rep, s.fold)])
                                      for s in splits):
        raise AssertionError("folds reconstruidos diferem dos do experimento do Parkinson's")

    num_ames = AmesPreprocessor(ames.numeric, ames.categorical).fit(ames.X).transform_blocks(ames.X).num
    num_pk = pk.X[pk.numeric].to_numpy(dtype=float)
    if not np.all(np.isfinite(num_pk)):
        raise ValueError("Parkinson's com valor nao finito")
    tab_a, r_a = _resumo_variaveis(num_ames, ames.y, list(ames.numeric), "ames")
    tab_p, r_p = _resumo_variaveis(num_pk, pk.y, list(pk.numeric), "parkinsons")

    eta_voz = np.array([_eta2(rankdata(num_pk[:, j]), paciente) for j in range(num_pk.shape[1])])   # em postos
    dp_dentro = pd.Series(pk.y).groupby(paciente).std(ddof=1)

    def centra(v):                                       # tira a media de cada paciente
        return v - pd.Series(v).groupby(paciente).transform("mean").to_numpy()

    dentro = [spearmanr(centra(num_pk[:, j]), centra(pk.y)).statistic for j in range(num_pk.shape[1])]
    medias_p = pd.DataFrame(num_pk).groupby(paciente).mean()
    y_p = pd.Series(pk.y).groupby(paciente).mean()
    entre = [spearmanr(medias_p.iloc[:, j], y_p).statistic for j in range(num_pk.shape[1])]
    tab_p = tab_p.merge(pd.DataFrame({"variavel": list(pk.numeric), "eta2_paciente_postos": eta_voz,
                                      "rho_dentro_paciente": dentro, "rho_entre_pacientes": entre}), on="variavel")

    # 1-vizinho mais proximo na voz, nos folds da execucao 1: a gravacao mais parecida e do mesmo paciente?
    mesmo, erros = [], []
    for s in [s for s in splits if s.rep == 0]:
        sc = StandardScaler().fit(num_pk[s.train_idx])
        nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(num_pk[s.train_idx]))
        _, viz = nn.kneighbors(sc.transform(num_pk[s.test_idx]))
        viz = s.train_idx[viz[:, 0]]
        mesmo.append(paciente[viz] == paciente[s.test_idx])
        erros.append(pk.y[viz] - pk.y[s.test_idx])
    mesmo, erros = np.concatenate(mesmo), np.concatenate(erros)
    r_p.update({"eta2_updrs_paciente": _eta2(pk.y, paciente), "updrs_dp_total": dp(pk.y),
                "updrs_dp_dentro_paciente_mediana": float(dp_dentro.median()),
                "eta2_voz_paciente_mediana": float(np.median(eta_voz)),
                "abs_rho_dentro_paciente_mediana": float(np.median(np.abs(dentro))),
                "abs_rho_entre_pacientes_mediana": float(np.median(np.abs(entre))),
                "vizinho_mesmo_paciente": float(mesmo.mean()), "rmse_1_vizinho": float(np.sqrt(np.mean(erros ** 2))),
                "rmse_1_vizinho_mesmo_paciente": float(np.sqrt(np.mean(erros[mesmo] ** 2))),
                "rmse_1_vizinho_outro_paciente": float(np.sqrt(np.mean(erros[~mesmo] ** 2)))})
    log.info("Parkinson's: o paciente explica %.0f%% da variacao do UPDRS; dimensao efetiva %.1f (Ames %.1f); "
             "vizinho do mesmo paciente em %.0f%% das gravacoes", 100 * r_p["eta2_updrs_paciente"],
             r_p["dimensao_efetiva"], r_a["dimensao_efetiva"], 100 * r_p["vizinho_mesmo_paciente"])
    variaveis = pd.concat([tab_a, tab_p], ignore_index=True)
    comparacao = pd.DataFrame([r_a, r_p]).set_index("conjunto").T
    return comparacao, variaveis


# ------------------------------------------------------------------ a calibracao num fold
def calibracao_fold(dados_ames: Path, results: Path):
    """Execucao 1, fold 1, com a ReW fixa das triagens (512 bits por quantis, tupla 40, media exponencial)."""
    ames = load_ames(dados_ames, 4000)
    s = make_splits(len(ames.y), FOLDS, 1, SEMENTE)[0]
    if (s.rep, s.fold) != (0, 0):
        raise AssertionError("o primeiro split nao e o da execucao 1, fold 1")
    Xtr, ytr = ames.X.iloc[s.train_idx], ames.y[s.train_idx]
    blocos = AmesPreprocessor(ames.numeric, ames.categorical).fit(Xtr).transform_blocks(Xtr)
    Btr = Binarizer("termometro_quantis", 512).fit(blocos).transform(blocos)
    rew = ReWNumpy(40, mean="exponencial", seed=derive_seed(SEMENTE, 0, 0, ETAPA_REFIT)).fit(Btr, ytr)
    loo = rew.predict_loo(Btr, ytr)
    iso = IsotonicRegression(out_of_bounds="clip").fit(loo, ytr)
    inclinacao = float(np.polyfit(loo, ytr, 1)[0])
    ref = [r for r in ler_jsonl(results / "triagem_trabalhos_futuros" / "folds.jsonl")
           if (r["rep"], r["fold"]) == (0, 0)]
    if len(ref) != 1 or ref[0]["n_treino"] != len(ytr) or not abs(ref[0]["inclinacao_loo"] - inclinacao) < 1e-6:
        raise AssertionError(f"fold da calibracao diferente do da triagem: inclinacao {inclinacao} contra "
                             f"{[r['inclinacao_loo'] for r in ref]}")
    log.info("calibracao no fold 1: %d casas de treino, %d degraus, inclinacao da reta %.4f (igual a triagem)",
             len(ytr), len(iso.X_thresholds_), inclinacao)
    mil = lambda v: np.exp(v) / 1000          # noqa: E731
    pontos = pd.DataFrame({"previsao_loo_mil": mil(loo), "preco_real_mil": mil(ytr)})
    escada = pd.DataFrame({"previsao_mil": mil(iso.X_thresholds_), "calibrada_mil": mil(iso.y_thresholds_)})
    return pontos, escada


# ------------------------------------------------------------------ desvios-padrao das outras contas
def desvios_tempo(res: dict, results: Path) -> pd.DataFrame:
    ex = res[("ames", "etapa1")].copy()
    ex["pred_us"] = ex["tempo_predicao_s"] / ex["n_teste"] * 1e6
    tempo = ex.groupby("modelo").agg(treino_s_media=("tempo_treino_s", "mean"), treino_s_dp=("tempo_treino_s", "std"),
                                     pred_us_media=("pred_us", "mean"), pred_us_dp=("pred_us", "std"))
    # as medias tem de ser as do resumo.csv do experimento (nomes de exibicao -> nomes internos)
    nomes = {"XGBoost": "xgboost", "Ridge": "ridge", "MLP": "mlp", "Random Forest": "random_forest",
             "ReW termometro quantis": "rew_termo_quantis", "ClusReW termometro quantis": "crew_termo_quantis",
             "ReW termometro linear": "rew_termo_linear", "ReW one-hot quantis": "rew_onehot_quantis",
             "Media (trivial)": "media"}
    for x in pd.read_csv(results / "experimento" / "resumo.csv").itertuples():
        m = nomes[x.modelo]
        if not (abs(tempo.loc[m, "treino_s_media"] - x.treino_s) < TOL
                and abs(tempo.loc[m, "pred_us_media"] - x.predicao_us_por_amostra) < 1e-6):
            raise AssertionError(f"tempo medio de {m} difere do resumo.csv do experimento")
    return tempo


def desvios_vies(results: Path) -> pd.DataFrame:
    """Vies (em %) por quinto do preco real, fold a fold, com os cortes de todas as casas (como na analise)."""
    oficial = pd.read_csv(results / "proximos_passos_protocolo" / "analise" / "quintis.csv")
    linhas, cortes0 = [], None
    for m, pasta in VIES.items():
        regs = ler_jsonl(results / pasta / "predicoes" / f"{m}.jsonl")
        if len(regs) != N_FOLDS or len({(r["rep"], r["fold"]) for r in regs}) != N_FOLDS:
            raise ValueError(f"{pasta}/predicoes/{m}.jsonl sem os {N_FOLDS} folds")
        p = pd.concat([pd.DataFrame({"rep": r["rep"], "fold": r["fold"], "idx": r["idx"], "y": r["y"],
                                     "pred": r["pred"]}) for r in regs])
        casa = p.groupby("idx").agg(y=("y", "first"), pred=("pred", "mean"))
        q, cortes = pd.qcut(np.exp(casa["y"]), 5, labels=False, retbins=True)
        if cortes0 is not None and not np.allclose(cortes, cortes0):
            raise AssertionError(f"{m}: cortes dos quintis diferentes dos outros modelos")
        cortes0 = cortes
        ofi = oficial.loc[oficial["modelo"] == m, "vies_pct"].to_numpy()
        juntos = [100 * (np.exp(np.mean((casa["pred"] - casa["y"])[q == k])) - 1) for k in range(5)]
        if not np.allclose(juntos, ofi, atol=TOL):
            raise AssertionError(f"{m}: vies por quintil difere de analise/quintis.csv")
        p["q"] = p["idx"].map(q)
        por_fold = (p.groupby(["rep", "fold", "q"])
                    .apply(lambda g: 100 * (np.exp(np.mean(g["pred"] - g["y"])) - 1), include_groups=False)
                    .unstack("q"))
        if por_fold.shape != (N_FOLDS, 5):
            raise AssertionError(f"{m}: vies por fold com forma {por_fold.shape}")
        for k in range(5):
            linhas.append({"modelo": m, "quintil": k + 1, "vies_pct": ofi[k], "media_folds": por_fold[k].mean(),
                           "dp_folds": dp(por_fold[k])})
    return pd.DataFrame(linhas)


def desvios_triagens(res: dict, results: Path):
    """Desvios das duas triagens (RMSE e diferencas), do acionamento e de 1 + 3 contra a 3 no Parkinson's."""
    pares, rmses = [], []

    def par(origem, a, b, d):
        pares.append({"origem": origem, "A": a, "B": b, "n": len(d), "dif_media": float(np.mean(d)), "dp_dif": dp(d)})

    regs = ler_jsonl(results / "triagem_especialistas" / "folds.jsonl")
    resumo = pd.read_csv(results / "triagem_especialistas" / "resumo.csv").set_index("variante")
    if len(regs) != N_FOLDS:
        raise ValueError(f"triagem_especialistas/folds.jsonl com {len(regs)} folds")
    rm = pd.DataFrame([{v: r["variantes"][v]["rmse"] for v in resumo.index} for r in regs])
    for v in resumo.index:
        if not (abs(rm[v].mean() - resumo.loc[v, "rmse"]) < TOL and abs(dp(rm[v]) - resumo.loc[v, "rmse_dp"]) < TOL):
            raise AssertionError(f"triagem_especialistas: {v} difere do resumo.csv")
        rmses.append({"triagem": "especialistas", "variante": v, "rmse_media": rm[v].mean(), "rmse_dp": dp(rm[v])})
    for v in ESPECIALISTAS:
        par("triagem_especialistas", v, "calib_iso", rm[v] - rm["calib_iso"])
    for v in ("comite5", "calib_iso"):
        par("triagem_especialistas", v, "base", rm[v] - rm["base"])
    for v in ("base", "comite5"):
        par("triagem_especialistas", v, "calib_iso", rm[v] - rm["calib_iso"])
    contra_resumo = [(v, "dif_vs_calib") for v in ESPECIALISTAS] + [("comite5", "dif_vs_base"),
                                                                     ("calib_iso", "dif_vs_base")]
    for v, col in contra_resumo:
        d = [x for x in pares if x["origem"] == "triagem_especialistas" and x["A"] == v][0]["dif_media"]
        if not abs(d - resumo.loc[v, col]) < TOL:
            raise AssertionError(f"triagem_especialistas: diferenca de {v} difere do resumo.csv ({col})")
    ac = [r["acionamento"]["calibrada"] for r in regs]
    for lado in ("baratas", "caras"):
        taxa = np.array([a[f"certas_{lado}"] / a[lado] for a in ac])
        pares.append({"origem": "acionamento_calibrada", "A": f"acerto_{lado}", "B": "", "n": len(taxa),
                      "dif_media": sum(a[f"certas_{lado}"] for a in ac) / sum(a[lado] for a in ac),  # taxa geral
                      "dp_dif": dp(taxa)})

    tf = ler_jsonl(results / "triagem_trabalhos_futuros" / "folds.jsonl")
    rt = pd.read_csv(results / "triagem_trabalhos_futuros" / "resumo.csv").set_index("variante")
    if len(tf) != N_FOLDS:
        raise ValueError(f"triagem_trabalhos_futuros/folds.jsonl com {len(tf)} folds")
    rc = pd.DataFrame([{v: r["variantes"][v]["rmse"] for v in CALIBRACOES} for r in tf])
    for v in CALIBRACOES:
        if not abs(rc[v].mean() - rt.loc[v, "rmse"]) < TOL:
            raise AssertionError(f"triagem_trabalhos_futuros: {v} difere do resumo.csv")
        rmses.append({"triagem": "calibracoes", "variante": v, "rmse_media": rc[v].mean(), "rmse_dp": dp(rc[v])})
        if v != "exponencial":
            d = rc[v] - rc["exponencial"]
            if not abs(d.mean() - rt.loc[v, "dif_vs_base"]) < TOL:
                raise AssertionError(f"triagem_trabalhos_futuros: diferenca de {v} difere do resumo.csv")
            par("triagem_calibracoes", v, "exponencial", d)

    pk = res[("parkinsons", "principal")].set_index(["modelo", "rep", "fold"])["rmse"]
    par("parkinsons", "rew_p1_p3", "rew_p3_calibrada", (pk.loc["rew_p1_p3"] - pk.loc["rew_p3_calibrada"]).to_numpy())
    return pd.DataFrame(pares), pd.DataFrame(rmses)


# ------------------------------------------------------------------ conferencia com outra pasta
def conferir(saida: Path, outra: Path, nomes: list[str]) -> None:
    """Compara cada CSV com o de mesmo nome em `outra`: mesmas colunas, mesmas linhas e numeros a TOL_CONFERIR."""
    for nome in nomes:
        alvo = outra / nome
        if not alvo.is_file():
            raise FileNotFoundError(f"--conferir: {alvo} nao existe")
        a, b = pd.read_csv(saida / nome), pd.read_csv(alvo)
        if list(a.columns) != list(b.columns) or a.shape != b.shape:
            raise AssertionError(f"{nome}: colunas ou forma diferentes ({a.shape} contra {b.shape})")
        chaves = [c for c in a.columns if not pd.api.types.is_numeric_dtype(a[c])]
        if chaves:                                   # mesma ordem de linhas nos dois, pelas colunas de texto
            a = a.sort_values(chaves, na_position="first", kind="stable").reset_index(drop=True)
            b = b.sort_values(chaves, na_position="first", kind="stable").reset_index(drop=True)
        for c in a.columns:
            if c in chaves:
                if not a[c].fillna("").equals(b[c].fillna("")):
                    raise AssertionError(f"{nome}: coluna {c} difere")
            elif not np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=0, atol=TOL_CONFERIR, equal_nan=True):
                d = float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))))
                raise AssertionError(f"{nome}: coluna {c} difere (dif. max. {d})")
        log.info("conferido com %s: %s", outra, nome)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--dados-ames", default="data/AmesHousing.csv")
    ap.add_argument("--dados-parkinsons", default="data/parkinsons_updrs.data")
    ap.add_argument("--saida", default="results/estatisticas_apresentacao")
    ap.add_argument("--conferir", default=None, help="pasta com CSVs de mesmo nome para comparar (tolerancia 1e-6)")
    a = ap.parse_args(argv)
    results, saida = Path(a.results), Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(saida / "execucao.log", mode="w", encoding="utf-8")])
    res = ler_resultados(results)
    comparacao, variaveis = ames_x_parkinsons(Path(a.dados_ames), Path(a.dados_parkinsons), results)
    pontos, escada = calibracao_fold(Path(a.dados_ames), results)
    pares, rmses = desvios_triagens(res, results)
    tabelas = {                                      # nome -> (tabela, grava o indice)
        "estatisticas_folds.csv": (estatisticas_folds(res), False),
        "propostas_folds.csv": (propostas_folds(res, results), False),
        "ames_x_parkinsons.csv": (comparacao, True),
        "variaveis_ames_parkinsons.csv": (variaveis, False),
        "calibracao_fold_pontos.csv": (pontos, False),
        "calibracao_fold_escada.csv": (escada, False),
        "desvios_tempo.csv": (desvios_tempo(res, results), True),
        "desvios_vies.csv": (desvios_vies(results), False),
        "desvios_pares.csv": (pares, False),
        "desvios_rmse_triagens.csv": (rmses, False),
    }
    for nome, (tab, com_indice) in tabelas.items():
        tab.to_csv(saida / nome, index=com_indice)
        log.info("gravado %s (%d linhas)", saida / nome, len(tab))
    if a.conferir:
        conferir(saida, Path(a.conferir), list(tabelas))
    log.info("pronto")
    return 0


if __name__ == "__main__":
    sys.exit(main())
