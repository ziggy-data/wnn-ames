# wnn-ames/experimentos/protocolo_artigo.py
"""Protocolo do artigo da ReW (Lusquino Filho et al., Neurocomputing 2020) no Ames, lado a lado com
uma selecao de configuracao honesta.

Pelo que deu para ler na tese do primeiro autor, o artigo usa uma divisao treino/teste, 10 rodadas,
MAE, termometro de 5 a 30 bits igual para todas as variaveis numericas, one-hot nas categoricas e
tuplas na mesma faixa, e relata a melhor configuracao de cada modelo, com desvio-padrao 0 entre as
rodadas. Aqui, em cada uma de 10 rodadas (divisao 2/3-1/3, semente propria):

- toda configuracao da grade e treinada no treino e avaliada no teste;
- a mesma configuracao e avaliada por validacao cruzada interna (5 folds, so no treino);
- "como no artigo" = melhor configuracao pelo MAE no TESTE; "honesto" = melhor pelo MAE interno.

A diferenca entre as duas e o otimismo de escolher no teste. Os modelos do artigo (ReW, ClusReW,
n-tuple Regression Network = ReW com media simples, GradientBoost, XGBoost) e mais Ridge e media.

    python experimentos/protocolo_artigo.py --processos 2 --saida results/protocolo_artigo
"""
from __future__ import annotations

import wnn_ames.worker  # noqa: F401,I001  (1 thread por processo: antes do numpy)

import argparse
import itertools
import json
import logging
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from wnn_ames import pool
from wnn_ames.binarize import Binarizer
from wnn_ames.data import load_ames
from wnn_ames.preprocess import AmesPreprocessor
from wnn_ames.protocol import derive_seed, metrics
from wnn_ames.rew import ReWNumpy, calc_mean
from wnn_ames.stats import corrected_resampled_ttest, holm
from wnn_ames.wnn import CReWRegressor

SEMENTE, RODADAS, FRACAO_TREINO, FOLDS_INTERNOS = 2026, 10, 2 / 3, 5
CODIFICACOES = ("termometro_linear", "termometro_quantis")
BITS = (5, 10, 15, 20, 25, 30)
TUPLAS = (5, 10, 15, 20, 25, 30)
MEDIAS = ("simples", "potencia2", "harmonica", "exponencial", "mediana", "geometrica")
MEDIAS_BIBLIOTECA = ("simples", "potencia2", "harmonica", "exponencial")
GRADE_CREW = [{"limite": lim, "threshold": thr, "min_score": 0.0} for lim, thr in itertools.product((2, 5), (10, 100))]
GRADE_GB = [{"n_estimators": n, "max_depth": 3} for n in (300, 1000)]
GRADE_XGB = [{"max_depth": d, "n_estimators": n} for d, n in itertools.product((3, 5), (800, 1500))]
ALPHAS = [0.01, 0.0215, 0.0464, 0.1, 0.215, 0.464, 1.0, 2.15, 4.64, 10.0, 21.5, 46.4, 100.0, 215.0, 464.0, 1000.0]
FASE1 = ("media", "ridge", "gradient_boosting", "xgboost", "rew")
ETAPA_TESTE = 999

log = logging.getLogger("protocolo_artigo")
_ESTADO: dict = {}


def _init(caminho: str) -> None:
    _ESTADO["dados"] = load_ames(caminho, 4000)


def divisao(n: int, rodada: int) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(derive_seed(SEMENTE, rodada)).permutation(n)
    corte = int(round(FRACAO_TREINO * n))
    return np.sort(perm[:corte]), np.sort(perm[corte:])


# ----------------------------------------------------------------------------- avaliacao
def _mae_rmse(y, p) -> tuple[float, float]:
    e = y - p
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2)))


def _prever_medias(modelo: ReWNumpy, B: np.ndarray, medias) -> dict[str, np.ndarray]:
    """Todas as medias a partir dos MESMOS votos (sem voto -> media do treino, como no protocolo)."""
    C, S = modelo.votes(B)
    sem_voto = ~np.any(C != 0, axis=0)
    saida = {}
    for m in medias:
        p = calc_mean(m, C, S)
        p[sem_voto] = modelo.y_mean_
        if not np.all(np.isfinite(p)):
            raise FloatingPointError(f"predicao nao finita com a media {m}")
        saida[m] = p
    return saida


def _ajustar_e_prever(familia: str, params: dict, Xa, ya, Xb, d, semente: int) -> dict[str, np.ndarray]:
    """Treina em (Xa, ya) e devolve {rotulo: predicao em Xb}; a ReW devolve uma predicao por media."""
    prep = AmesPreprocessor(d.numeric, d.categorical).fit(Xa)
    if familia in ("rew", "crew"):
        ba, bb = prep.transform_blocks(Xa), prep.transform_blocks(Xb)
        binz = Binarizer(params["codificacao"], int(params["bits"])).fit(ba)
        Ba, Bb = binz.transform(ba), binz.transform(bb)
        if familia == "rew":
            modelo = ReWNumpy(int(params["tupla"]), seed=semente).fit(Ba, ya)
            return _prever_medias(modelo, Bb, MEDIAS)
        modelo = CReWRegressor(int(params["tupla"]), min_score=float(params["min_score"]),
                               threshold=int(params["threshold"]), limit=int(params["limite"]),
                               mean=params["media"], seed=semente).fit(Ba, ya)
        return {"": modelo.predict(Bb)}
    Za, Zb = prep.transform(Xa), prep.transform(Xb)
    if familia == "media":
        est = DummyRegressor().fit(Za, ya)
    elif familia == "ridge":
        est = RidgeCV(alphas=ALPHAS).fit(Za, ya)
    elif familia == "gradient_boosting":
        est = GradientBoostingRegressor(learning_rate=0.05, random_state=semente, **params).fit(Za, ya)
    elif familia == "xgboost":
        from xgboost import XGBRegressor
        est = XGBRegressor(learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, tree_method="hist",
                           n_jobs=1, random_state=semente, **params).fit(Za, ya)
    else:
        raise ValueError(f"familia desconhecida: {familia}")
    return {"": np.asarray(est.predict(Zb), dtype=float)}


def _grade(familia: str, contexto: dict | None) -> list[dict]:
    if familia == "rew":
        return [{"codificacao": c, "bits": b, "tupla": t} for c, b, t in itertools.product(CODIFICACOES, BITS, TUPLAS)]
    if familia == "crew":
        if not contexto:
            raise ValueError("crew precisa da configuracao herdada da ReW")
        return [{**g, **contexto} for g in GRADE_CREW]
    return {"media": [{}], "ridge": [{}], "gradient_boosting": GRADE_GB, "xgboost": GRADE_XGB}[familia]


def tarefa(rodada: int, familia: str, contexto: dict | None) -> dict:
    t0 = time.perf_counter()
    d = _ESTADO["dados"]
    tr, te = divisao(len(d.y), rodada)
    Xtr, ytr, Xte, yte = d.X.iloc[tr], d.y[tr], d.X.iloc[te], d.y[te]
    kf = KFold(FOLDS_INTERNOS, shuffle=True, random_state=derive_seed(SEMENTE, rodada, 1))
    internos = list(kf.split(np.arange(len(tr))))
    configs = []
    for params in _grade(familia, contexto):
        cv: dict[str, list[tuple[float, float]]] = {}
        for i, (a, b) in enumerate(internos):
            preds = _ajustar_e_prever(familia, params, Xtr.iloc[a], ytr[a], Xtr.iloc[b], d,
                                      derive_seed(SEMENTE, rodada, 2, i))
            for rotulo, p in preds.items():
                cv.setdefault(rotulo, []).append(_mae_rmse(ytr[b], p))
        preds = _ajustar_e_prever(familia, params, Xtr, ytr, Xte, d, derive_seed(SEMENTE, rodada, ETAPA_TESTE))
        for rotulo, p in preds.items():
            mae_cv, rmse_cv = np.mean(cv[rotulo], axis=0)
            configs.append({"params": {**params, **({"media": rotulo} if rotulo else {})},
                            "cv_mae": float(mae_cv), "cv_rmse": float(rmse_cv), "teste": metrics(yte, p)})
    return {"rodada": rodada, "familia": familia, "n_treino": len(tr), "n_teste": len(te),
            "configs": configs, "tempo_s": time.perf_counter() - t0}


# ----------------------------------------------------------------------------- resumo
RELATO = {  # rotulo -> (familia, filtro sobre os parametros)
    "media": ("media", lambda p: True),
    "ridge": ("ridge", lambda p: True),
    "gradient_boosting": ("gradient_boosting", lambda p: True),
    "xgboost": ("xgboost", lambda p: True),
    "ntrn (termometro linear, media simples)": ("rew", lambda p: p["codificacao"] == "termometro_linear"
                                                and p["media"] == "simples"),
    "rew (termometro linear, como no artigo)": ("rew", lambda p: p["codificacao"] == "termometro_linear"),
    "rew (termometro linear, medias da biblioteca)": ("rew", lambda p: p["codificacao"] == "termometro_linear"
                                                      and p["media"] in MEDIAS_BIBLIOTECA),
    "rew (termometro quantis)": ("rew", lambda p: p["codificacao"] == "termometro_quantis"),
    "crew (herda a rew linear)": ("crew", lambda p: True),
}
PARES = [  # (a, b): t corrigido de a - b no MAE honesto
    ("rew (termometro linear, como no artigo)", "ntrn (termometro linear, media simples)"),
    ("crew (herda a rew linear)", "rew (termometro linear, medias da biblioteca)"),
    ("rew (termometro quantis)", "rew (termometro linear, como no artigo)"),
    ("rew (termometro linear, como no artigo)", "gradient_boosting"),
    ("rew (termometro linear, como no artigo)", "xgboost"),
    ("rew (termometro quantis)", "ridge"),
]


def escolhas(registros: list[dict]) -> pd.DataFrame:
    """Por rodada e modelo relatado: a configuracao escolhida no teste e a escolhida pela CV interna."""
    linhas = []
    for rotulo, (familia, filtro) in RELATO.items():
        for r in (x for x in registros if x["familia"] == familia):
            cands = [c for c in r["configs"] if filtro(c["params"])]
            if not cands:
                raise ValueError(f"nenhuma configuracao para {rotulo} na rodada {r['rodada']}")
            for selecao, chave in (("teste", lambda c: c["teste"]["mae"]), ("interna", lambda c: c["cv_mae"])):
                c = min(cands, key=chave)
                linhas.append({"modelo": rotulo, "rodada": r["rodada"], "selecao": selecao,
                               "params": json.dumps(c["params"], sort_keys=True), "n_configs": len(cands),
                               **{k: c["teste"][k] for k in ("mae", "rmse", "mae_usd", "rmse_usd", "vies", "r2")}})
    return pd.DataFrame(linhas)


def resumir(esc: pd.DataFrame, n_tr: float, n_te: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    tab = []
    for modelo, g in esc.groupby("modelo", sort=False):
        t, h = g[g.selecao == "teste"].sort_values("rodada"), g[g.selecao == "interna"].sort_values("rodada")
        tab.append({"modelo": modelo, "n_configs": int(h["n_configs"].iloc[0]),
                    "mae_teste_sel": t["mae"].mean(), "dp_teste_sel": t["mae"].std(ddof=1),
                    "mae_honesto": h["mae"].mean(), "dp_honesto": h["mae"].std(ddof=1),
                    "otimismo": (h["mae"].to_numpy() - t["mae"].to_numpy()).mean(),
                    "rmse_honesto": h["rmse"].mean(), "mae_usd_honesto": h["mae_usd"].mean(),
                    "vies_honesto": h["vies"].mean(), "r2_honesto": h["r2"].mean()})
    tab = pd.DataFrame(tab)
    testes = []
    rodadas = esc["rodada"].nunique()
    if rodadas < 2:                       # t com 0 graus de liberdade nao existe
        log.warning("so %d rodada: sem testes estatisticos", rodadas)
        return tab, pd.DataFrame(columns=["a", "b", "dif_mae", "ic95_inf", "ic95_sup", "p", "p_holm"])
    for a, b in PARES:
        va = esc[(esc.modelo == a) & (esc.selecao == "interna")].sort_values("rodada")["mae"].to_numpy()
        vb = esc[(esc.modelo == b) & (esc.selecao == "interna")].sort_values("rodada")["mae"].to_numpy()
        t = corrected_resampled_ttest(va, vb, n_tr, n_te, k=1, r=len(va))
        testes.append({"a": a, "b": b, "dif_mae": t.diferenca_media, "ic95_inf": t.ic95[0], "ic95_sup": t.ic95[1],
                       "p": t.p})
    testes = pd.DataFrame(testes)
    testes["p_holm"] = holm(testes["p"].to_numpy())
    return tab, testes


# ----------------------------------------------------------------------------- execucao
def _rodar(tarefas, processos, por_processo, caminho, arquivo):
    feitos = []
    with closing(pool.executar(tarefas, tarefa, lambda t: t, processos=processos, por_processo=por_processo,
                               inicializador=_init, args_inicializador=(caminho,))) as resultados:
        for i, (t, r) in enumerate(resultados, 1):
            with arquivo.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            feitos.append(r)
            log.info("[%2d/%d] rodada %d %-17s %3d configs  %.0f s", i, len(tarefas), t[0], t[1],
                     len(r["configs"]), r["tempo_s"])
    return feitos


def _heranca_crew(registros: list[dict]) -> dict[int, dict]:
    """A ClusReW herda, em cada rodada, a ReW de termometro linear escolhida pela CV interna, entre as
    medias que a biblioteca tem (a mediana e a geometrica nao existem corretas na wisardpkg)."""
    _, filtro = RELATO["rew (termometro linear, medias da biblioteca)"]
    heranca = {}
    for r in (x for x in registros if x["familia"] == "rew"):
        c = min((c for c in r["configs"] if filtro(c["params"])), key=lambda c: c["cv_mae"])
        heranca[r["rodada"]] = dict(c["params"])
    return heranca


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default="data/AmesHousing.csv")
    ap.add_argument("--processos", type=int, default=2)
    ap.add_argument("--rodadas", type=int, default=RODADAS)
    ap.add_argument("--saida", default="results/protocolo_artigo")
    ap.add_argument("--so-resumo", action="store_true", help="refaz so o resumo a partir de <saida>/tarefas.jsonl")
    args = ap.parse_args(argv)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    arquivo = saida / "tarefas.jsonl"
    if arquivo.exists() and not args.so_resumo:
        raise SystemExit(f"{arquivo} ja existe: use outra --saida, apague a pasta ou use --so-resumo")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(saida / "execucao.log", encoding="utf-8")])
    if args.so_resumo:
        registros = [json.loads(linha) for linha in arquivo.read_text(encoding="utf-8").splitlines()]
    else:
        caminho = str(Path(args.dados).resolve())
        log.info("protocolo do artigo: %d rodadas 2/3-1/3, %d processo(s)", args.rodadas, args.processos)
        try:
            fase1 = [(r, f, None) for r in range(args.rodadas) for f in FASE1]
            registros = _rodar(fase1, args.processos, 4, caminho, arquivo)
            heranca = _heranca_crew(registros)
            fase2 = [(r, "crew", heranca[r]) for r in range(args.rodadas)]
            registros += _rodar(fase2, args.processos, 1, caminho, arquivo)   # 1 tarefa por processo: vazamento
        except pool.TarefaFalhou as exc:   # o traceback do processo vem em exc.detalhe
            log.error("execucao interrompida: %s\n%s", exc, exc.detalhe)
            return 1
        except pool.ExecucaoTravada as exc:
            log.error("execucao interrompida: %s", exc)
            return 1
    esc = escolhas(registros)
    esc.to_csv(saida / "escolhas.csv", index=False, encoding="utf-8")
    n_tr = float(np.mean([r["n_treino"] for r in registros]))
    n_te = float(np.mean([r["n_teste"] for r in registros]))
    tab, testes = resumir(esc, n_tr, n_te)
    tab.to_csv(saida / "resumo.csv", index=False, encoding="utf-8")
    testes.to_csv(saida / "testes.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60):
        log.info("resumo (MAE em log(preco); otimismo = honesto - escolhido no teste):\n%s",
                 tab.round(4).to_string(index=False))
        log.info("t corrigido (MAE honesto, a - b; Holm sobre %d pares):\n%s", len(testes),
                 testes.round(4).to_string(index=False))
        medias = esc[esc.modelo.str.startswith("rew")].assign(
            media=lambda x: x["params"].map(lambda s: json.loads(s)["media"]))
        log.info("medias escolhidas pela ReW:\n%s",
                 medias.groupby(["modelo", "selecao"])["media"].value_counts().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
