# wnn-ames/experimentos/online_prequencial.py
"""Aprendizado online (palavra-chave do artigo da ReW): avaliacao prequencial em ordem de venda.

As casas entram na ordem em que foram vendidas (2006-01 a 2010-07). 2006 inteiro e o aquecimento;
de 2007 em diante, cada mes e previsto ANTES de entrar no treino, e so depois os modelos sao
atualizados com ele. Modelos:

- ReW online: binarizacao fixada no aquecimento, um partial_fit por mes (custo de atualizacao ~0);
- ReW online com esquecimento: antes de cada mes, decay(lambda) nos contadores e somas;
- ReW retreinada: pre-processamento, binarizacao e ReW refeitos todo mes com tudo o que ja passou;
- Ridge e XGBoost retreinados todo mes, e as versoes estaticas (so o aquecimento) de ReW, Ridge e XGBoost.

ReW: termometro por quantis, 512 bits, tupla 40, media exponencial (a escolha do experimento principal).

    python experimentos/online_prequencial.py --saida results/online
"""
from __future__ import annotations

import wnn_ames.worker  # noqa: F401,I001  (1 thread: antes do numpy)

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from wnn_ames.binarize import Binarizer
from wnn_ames.data import load_ames
from wnn_ames.preprocess import AmesPreprocessor
from wnn_ames.protocol import derive_seed, metrics
from wnn_ames.rew import ReWNumpy

SEMENTE = 2026
BITS, TUPLA, MEDIA = 512, 40, "exponencial"
ESQUECIMENTOS = (0.98, 0.95)
ALPHAS = [0.01, 0.0215, 0.0464, 0.1, 0.215, 0.464, 1.0, 2.15, 4.64, 10.0, 21.5, 46.4, 100.0, 215.0, 464.0, 1000.0]
XGB = {"max_depth": 3, "n_estimators": 1500, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.5}

log = logging.getLogger("online")


class _ReWEstatica:
    """Pre-processamento + binarizacao + ReW ajustados uma vez; partial_fit/decay opcionais."""

    def __init__(self, d, seed):
        self.d, self.seed = d, seed

    def fit(self, X, y):
        self.prep = AmesPreprocessor(self.d.numeric, self.d.categorical).fit(X)
        blocos = self.prep.transform_blocks(X)
        self.binz = Binarizer("termometro_quantis", BITS).fit(blocos)
        self.rew = ReWNumpy(TUPLA, mean=MEDIA, seed=self.seed).fit(self.binz.transform(blocos), y)
        return self

    def _B(self, X):
        return self.binz.transform(self.prep.transform_blocks(X))

    def predict(self, X):
        return self.rew.predict(self._B(X))

    def update(self, X, y, esquecimento=None):
        if esquecimento is not None:
            self.rew.decay(esquecimento)
        self.rew.partial_fit(self._B(X), y)


def _ridge(d, X, y):
    prep = AmesPreprocessor(d.numeric, d.categorical).fit(X)
    return prep, RidgeCV(alphas=ALPHAS).fit(prep.transform(X), y)


def _xgb(d, X, y, seed):
    from xgboost import XGBRegressor
    prep = AmesPreprocessor(d.numeric, d.categorical).fit(X)
    return prep, XGBRegressor(tree_method="hist", n_jobs=1, random_state=seed, **XGB).fit(prep.transform(X), y)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default="data/AmesHousing.csv")
    ap.add_argument("--saida", default="results/online")
    args = ap.parse_args(argv)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    if (saida / "mensal.csv").exists():
        raise SystemExit(f"{saida / 'mensal.csv'} ja existe: use outra --saida ou apague a pasta")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(saida / "execucao.log", encoding="utf-8")])
    d = load_ames(args.dados, 4000)
    periodo = (d.X["yrsold"].astype(int) * 100 + d.X["mosold"].astype(int)).to_numpy()
    if not np.all(np.isfinite(periodo)):
        raise ValueError("ano/mes de venda ausente")
    # ordem de venda; dentro do mes, ordem fixa pela semente
    desempate = np.random.default_rng(SEMENTE).permutation(len(periodo))
    ordem = np.lexsort((desempate, periodo))
    X, y, periodo = d.X.iloc[ordem].reset_index(drop=True), d.y[ordem], periodo[ordem]
    meses = np.unique(periodo)
    aquecimento = periodo < 200700
    log.info("%d casas, %d meses; aquecimento 2006 (%d casas), avaliacao %d meses (%d casas)", len(y), len(meses),
             aquecimento.sum(), int((meses >= 200700).sum()), int((~aquecimento).sum()))

    semente = derive_seed(SEMENTE, 4)
    Xa, ya = X[aquecimento], y[aquecimento]
    custo = {}

    def cronometrar(nome, f, *args, **kwargs):
        t0 = time.perf_counter()
        r = f(*args, **kwargs)
        custo[nome] = custo.get(nome, 0.0) + time.perf_counter() - t0
        return r

    rew_online = {None: cronometrar("rew_online", _ReWEstatica(d, semente).fit, Xa, ya)}
    for lam in ESQUECIMENTOS:
        rew_online[lam] = cronometrar(f"rew_online_esquece_{lam}", _ReWEstatica(d, semente).fit, Xa, ya)
    rew_estatica = _ReWEstatica(d, semente).fit(Xa, ya)
    ridge_estatico = _ridge(d, Xa, ya)
    xgb_estatico = _xgb(d, Xa, ya, semente)

    linhas, preds = [], {}
    for mes in meses[meses >= 200700]:
        idx = periodo == mes
        passado = periodo < mes
        Xm, ym, Xp, yp = X[idx], y[idx], X[passado], y[passado]
        p = {"rew_online": rew_online[None].predict(Xm), "rew_estatica": rew_estatica.predict(Xm)}
        for lam in ESQUECIMENTOS:
            p[f"rew_online_esquece_{lam}"] = rew_online[lam].predict(Xm)
        retreinada = cronometrar("rew_retreinada", _ReWEstatica(d, semente).fit, Xp, yp)
        p["rew_retreinada"] = retreinada.predict(Xm)
        prep, ridge = cronometrar("ridge_retreinado", _ridge, d, Xp, yp)
        p["ridge_retreinado"] = ridge.predict(prep.transform(Xm))
        p["ridge_estatico"] = ridge_estatico[1].predict(ridge_estatico[0].transform(Xm))
        prep, xgb = cronometrar("xgboost_retreinado", _xgb, d, Xp, yp, semente)
        p["xgboost_retreinado"] = xgb.predict(prep.transform(Xm))
        p["xgboost_estatico"] = xgb_estatico[1].predict(xgb_estatico[0].transform(Xm))
        rmse_mes = {}
        for nome, v in p.items():
            v = np.asarray(v, dtype=float)
            if not np.all(np.isfinite(v)):
                raise FloatingPointError(f"{nome}: predicao nao finita no mes {mes}")
            preds.setdefault(nome, []).append(v)
            linhas.append({"mes": int(mes), "modelo": nome, "n": int(idx.sum()), **metrics(ym, v)})
            rmse_mes[nome] = linhas[-1]["rmse"]
        # so depois de prever: o mes entra no treino dos modelos online
        cronometrar("rew_online", rew_online[None].update, Xm, ym)
        for lam in ESQUECIMENTOS:
            cronometrar(f"rew_online_esquece_{lam}", rew_online[lam].update, Xm, ym, esquecimento=lam)
        log.info("mes %d (%3d casas): rew_online %.4f  rew_retreinada %.4f  ridge %.4f  xgboost %.4f", mes,
                 idx.sum(), rmse_mes["rew_online"], rmse_mes["rew_retreinada"], rmse_mes["ridge_retreinado"],
                 rmse_mes["xgboost_retreinado"])

    mensal = pd.DataFrame(linhas)
    mensal.to_csv(saida / "mensal.csv", index=False, encoding="utf-8")
    yv = y[periodo >= 200700]
    resumo = []
    for nome, partes in preds.items():
        v = np.concatenate(partes)
        ano_v = periodo[periodo >= 200700] // 100
        anos = {f"rmse_{a}": metrics(yv[ano_v == a], v[ano_v == a])["rmse"] for a in (2007, 2008, 2009, 2010)}
        resumo.append({"modelo": nome, **metrics(yv, v), **anos, "custo_atualizacao_s": custo.get(nome, 0.0)})
    resumo = pd.DataFrame(resumo).sort_values("rmse")
    resumo.to_csv(saida / "resumo.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        log.info("resumo (2007-2010, previsto antes de treinar):\n%s",
                 resumo[["modelo", "rmse", "mae", "mae_usd", "vies", "rmse_2007", "rmse_2008", "rmse_2009",
                         "rmse_2010", "custo_atualizacao_s"]].round(4).to_string(index=False))
    (saida / "config.json").write_text(json.dumps({"bits": BITS, "tupla": TUPLA, "media": MEDIA,
                                                   "esquecimentos": ESQUECIMENTOS, "xgboost": XGB}, indent=2),
                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
