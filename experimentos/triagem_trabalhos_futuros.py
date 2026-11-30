# wnn-ames/experimentos/triagem_trabalhos_futuros.py
"""Triagem dos trabalhos futuros do artigo da ReW com a ReW em numpy (10 x 5-fold, mesmos folds e
sementes do experimento principal, configuracao fixa: termometro por quantis, 512 bits, tupla 40).

Variantes (todas contra a base, a ReW com media exponencial, t corrigido + Holm):
- medias da biblioteca e medias novas, dos MESMOS votos;
- calibracao isotonica/linear nas predicoes leave-one-out (sem treino extra) e, para comparar, a
  isotonica nas predicoes fora da amostra de um 5-fold interno (5 treinos a mais);
- bits por importancia (gamma = 2), sozinho e com a calibracao leave-one-out;
- ReW nos residuos de um Ridge (bits uniformes e por importancia);
- boosting de ReWs (1, 2, 3, 5 e 10 estagios, eta = 0,5), uniforme e por importancia.
Ridge e XGBoost do experimento principal entram como referencia, pareados por fold.

    python experimentos/triagem_trabalhos_futuros.py --processos 2 --saida results/triagem_trabalhos_futuros
"""
from __future__ import annotations

import wnn_ames.worker  # noqa: F401,I001  (1 thread por processo: antes do numpy)

import argparse
import json
import logging
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from wnn_ames import pool
from wnn_ames.binarize import Binarizer
from wnn_ames.data import load_ames
from wnn_ames.extensoes import ReWBoost, ReWCalibrada, ReWResiduo
from wnn_ames.preprocess import AmesPreprocessor
from wnn_ames.protocol import ETAPA_REFIT, derive_seed, make_splits, metrics
from wnn_ames.rew import ReWNumpy
from wnn_ames.stats import corrected_resampled_ttest, holm

SEMENTE, FOLDS = 2026, 5
BITS, TUPLA, BASE = 512, 40, "exponencial"
GAMMA = 2.0
MEDIAS = ("simples", "potencia2", "harmonica", "exponencial", "aritmetica", "exponencial_correta",
          "mediana", "aparada10", "aparada25", "geometrica")
ESTAGIOS = (1, 2, 3, 5, 10)
ETA = 0.5
ALPHAS = [0.01, 0.0215, 0.0464, 0.1, 0.215, 0.464, 1.0, 2.15, 4.64, 10.0, 21.5, 46.4, 100.0, 215.0, 464.0, 1000.0]
REFERENCIA = Path("results/experimento/resultados.csv")
GUARDAR_PRED = ("exponencial", "calib_iso_loo", "imp2_calib_iso_loo", "residuo_aritmetica", "boost10")

log = logging.getLogger("triagem")
_ESTADO: dict = {}


def _init(caminho: str) -> None:
    _ESTADO["dados"] = load_ames(caminho, 4000)


def _vies_extremos(y, p) -> tuple[float, float]:
    q1, q4 = np.quantile(y, [0.2, 0.8])
    rel = np.exp(p - y) - 1.0
    return float(rel[y <= q1].mean()), float(rel[y >= q4].mean())


def tarefa(rep: int, fold: int, idx_treino: list[int], idx_teste: list[int]) -> dict:
    d = _ESTADO["dados"]
    tr, te = np.asarray(idx_treino), np.asarray(idx_teste)
    Xtr, ytr, Xte, yte = d.X.iloc[tr], d.y[tr], d.X.iloc[te], d.y[te]
    semente = derive_seed(SEMENTE, rep, fold, ETAPA_REFIT)
    prep = AmesPreprocessor(d.numeric, d.categorical).fit(Xtr)
    btr, bte = prep.transform_blocks(Xtr), prep.transform_blocks(Xte)
    Ztr, Zte = prep.transform(Xtr), prep.transform(Xte)
    pred, tempo = {}, {}

    def binarizar(gamma):
        binz = Binarizer("termometro_quantis", BITS, importancia=gamma).fit(btr, ytr)
        return binz.transform(btr), binz.transform(bte)

    Btr, Bte = binarizar(0.0)
    Itr, Ite = binarizar(GAMMA)

    # medias (mesmos votos)
    t0 = time.perf_counter()
    rew = ReWNumpy(TUPLA, mean=BASE, seed=semente).fit(Btr, ytr)
    C, S = rew.votes(Bte)
    for m in MEDIAS:
        pred[m] = rew.predict_from_votes(C, S, mean=m)
    tempo["exponencial"] = time.perf_counter() - t0

    # calibracao no leave-one-out
    for metodo, nome in (("isotonica", "calib_iso_loo"), ("linear", "calib_lin_loo")):
        t0 = time.perf_counter()
        pred[nome] = ReWCalibrada(TUPLA, [BASE], metodo=metodo, seed=semente).fit(Btr, ytr).predict(Bte)
        tempo[nome] = time.perf_counter() - t0
    inclinacao = ReWCalibrada(TUPLA, [BASE], metodo="linear", seed=semente).fit(Btr, ytr).inclinacoes_[BASE]

    # calibracao isotonica fora da amostra (5-fold interno), para comparar com o leave-one-out
    t0 = time.perf_counter()
    oof = np.full(len(tr), np.nan)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=derive_seed(SEMENTE, rep, fold, 777)).split(tr)):
        pa = AmesPreprocessor(d.numeric, d.categorical).fit(Xtr.iloc[a])
        ba, bb = pa.transform_blocks(Xtr.iloc[a]), pa.transform_blocks(Xtr.iloc[b])
        bz = Binarizer("termometro_quantis", BITS).fit(ba)
        r_i = ReWNumpy(TUPLA, mean=BASE, seed=derive_seed(SEMENTE, rep, fold, 777, i)).fit(bz.transform(ba), ytr[a])
        oof[b] = r_i.predict(bz.transform(bb))
    pred["calib_iso_oof"] = IsotonicRegression(out_of_bounds="clip").fit(oof, ytr).predict(pred[BASE])
    tempo["calib_iso_oof"] = time.perf_counter() - t0 + tempo["exponencial"]

    # bits por importancia
    t0 = time.perf_counter()
    pred["imp2"] = ReWNumpy(TUPLA, mean=BASE, seed=semente).fit(Itr, ytr).predict(Ite)
    tempo["imp2"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred["imp2_calib_iso_loo"] = ReWCalibrada(TUPLA, [BASE], seed=semente).fit(Itr, ytr).predict(Ite)
    tempo["imp2_calib_iso_loo"] = time.perf_counter() - t0

    # ReW nos residuos do Ridge
    t0 = time.perf_counter()
    ridge = RidgeCV(alphas=ALPHAS).fit(Ztr, ytr)
    pred["ridge"] = ridge.predict(Zte)
    tempo["ridge"] = time.perf_counter() - t0
    lambdas = {}
    for bits_nome, (Ba, Bb) in (("", (Btr, Bte)), ("imp2_", (Itr, Ite))):
        t0 = time.perf_counter()
        res = ReWResiduo(TUPLA, ["simples", "aritmetica", "mediana"], ALPHAS, seed=semente).fit(Ztr, Ba, ytr)
        for m in ("simples", "aritmetica", "mediana"):
            pred[f"{bits_nome}residuo_{m}"] = res.predict(Zte, Bb, mean=m)
            lambdas[f"{bits_nome}residuo_{m}"] = res.lambdas_[m]
        tempo[f"{bits_nome}residuo_aritmetica"] = time.perf_counter() - t0

    # boosting de ReWs
    rmse_loo = {}
    for bits_nome, (Ba, Bb) in (("", (Btr, Bte)), ("imp2_", (Itr, Ite))):
        t0 = time.perf_counter()
        boost = ReWBoost(TUPLA, estagios=max(ESTAGIOS), eta=ETA, mean="simples", seed=semente).fit(Ba, ytr)
        tempo[f"{bits_nome}boost{max(ESTAGIOS)}"] = time.perf_counter() - t0
        for m in ESTAGIOS:
            pred[f"{bits_nome}boost{m}"] = boost.predict(Bb, estagios=m)
        rmse_loo[bits_nome or "uniforme"] = boost.rmse_loo_

    variantes = {}
    for nome, p in pred.items():
        if not np.all(np.isfinite(p)):
            raise FloatingPointError(f"{nome}: predicao nao finita (rep {rep}, fold {fold})")
        baratas, caras = _vies_extremos(yte, p)
        variantes[nome] = {**metrics(yte, p), "vies_baratas": baratas, "vies_caras": caras,
                           "tempo_s": float(tempo.get(nome, np.nan))}
    return {"rep": rep, "fold": fold, "n_treino": len(tr), "n_teste": len(te), "variantes": variantes,
            "inclinacao_loo": inclinacao, "lambdas": lambdas, "rmse_loo_boost": rmse_loo,
            "sem_voto_base": int(rew.last_no_vote_),
            "_pred": {"idx": te.tolist(), "y": yte.tolist(), **{n: pred[n].tolist() for n in GUARDAR_PRED}}}


def resumir(registros: list[dict], repeticoes: int, referencia: pd.DataFrame | None) -> pd.DataFrame:
    registros = sorted(registros, key=lambda r: (r["rep"], r["fold"]))
    n_tr = float(np.mean([r["n_treino"] for r in registros]))
    n_te = float(np.mean([r["n_teste"] for r in registros]))
    base = np.array([r["variantes"][BASE]["rmse"] for r in registros])
    refs = {}
    if referencia is not None:
        for modelo in ("ridge", "xgboost"):
            g = referencia[referencia.modelo == modelo].set_index(["rep", "fold"])["rmse"]
            refs[modelo] = np.array([g.loc[(r["rep"], r["fold"])] for r in registros])
    linhas = []
    for nome in registros[0]["variantes"]:
        v = np.array([r["variantes"][nome]["rmse"] for r in registros])
        linha = {"variante": nome, "rmse": v.mean(), "dif_vs_base": (v - base).mean(),
                 "melhor_que_base": int((v < base).sum()),
                 "vies_baratas": np.mean([r["variantes"][nome]["vies_baratas"] for r in registros]),
                 "vies_caras": np.mean([r["variantes"][nome]["vies_caras"] for r in registros]),
                 "tempo_s": np.nanmean([r["variantes"][nome]["tempo_s"] for r in registros])}
        if nome != BASE:
            t = corrected_resampled_ttest(v, base, n_tr, n_te, k=FOLDS, r=repeticoes)
            linha.update(p=t.p, ic95_inf=t.ic95[0], ic95_sup=t.ic95[1])
        for modelo, ref in refs.items():
            t = corrected_resampled_ttest(v, ref, n_tr, n_te, k=FOLDS, r=repeticoes)
            linha.update({f"dif_vs_{modelo}": t.diferenca_media, f"p_vs_{modelo}": t.p})
        linhas.append(linha)
    resumo = pd.DataFrame(linhas)
    outras = resumo.variante != BASE
    resumo.loc[outras, "p_holm"] = holm(resumo.loc[outras, "p"].to_numpy())
    for modelo in refs:
        resumo[f"p_holm_vs_{modelo}"] = holm(resumo[f"p_vs_{modelo}"].to_numpy())
    return resumo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default="data/AmesHousing.csv")
    ap.add_argument("--repeticoes", type=int, default=10)
    ap.add_argument("--processos", type=int, default=2)
    ap.add_argument("--saida", default="results/triagem_trabalhos_futuros")
    ap.add_argument("--so-resumo", action="store_true")
    args = ap.parse_args(argv)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    arquivo = saida / "folds.jsonl"
    if arquivo.exists() and not args.so_resumo:
        raise SystemExit(f"{arquivo} ja existe: use outra --saida, apague a pasta ou use --so-resumo")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(saida / "execucao.log", encoding="utf-8")])
    if args.so_resumo:
        registros = [json.loads(linha) for linha in arquivo.read_text(encoding="utf-8").splitlines()]
    else:
        dados = load_ames(args.dados, 4000)
        splits = make_splits(len(dados.y), FOLDS, args.repeticoes, SEMENTE)
        caminho = str(Path(args.dados).resolve())
        log.info("%d folds (%d x %d), %d processo(s)", len(splits), args.repeticoes, FOLDS, args.processos)
        registros = []
        try:
            with closing(pool.executar(splits, tarefa, lambda s: (s.rep, s.fold, s.train_idx.tolist(),
                                                                  s.test_idx.tolist()),
                                       processos=args.processos, por_processo=4, inicializador=_init,
                                       args_inicializador=(caminho,))) as resultados:
                for i, (s, r) in enumerate(resultados, 1):
                    with arquivo.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    registros.append(r)
                    v = r["variantes"]
                    log.info("[%2d/%d] rep %d fold %d  base %.4f  calib_iso_loo %+.4f  imp2_calib %+.4f  "
                             "residuo_arit %+.4f  boost10 %+.4f  ridge %.4f", i, len(splits), s.rep, s.fold,
                             v[BASE]["rmse"], v["calib_iso_loo"]["rmse"] - v[BASE]["rmse"],
                             v["imp2_calib_iso_loo"]["rmse"] - v[BASE]["rmse"],
                             v["residuo_aritmetica"]["rmse"] - v[BASE]["rmse"],
                             v["boost10"]["rmse"] - v[BASE]["rmse"], v["ridge"]["rmse"])
        except pool.TarefaFalhou as exc:   # o traceback do processo vem em exc.detalhe
            log.error("FALHA no fold %d/%d:\n%s", exc.tarefa.rep, exc.tarefa.fold, exc.detalhe)
            return 1
        except pool.ExecucaoTravada as exc:
            log.error("execucao interrompida: %s", exc)
            return 1
    repeticoes = len({r["rep"] for r in registros})
    referencia = pd.read_csv(REFERENCIA) if REFERENCIA.is_file() else None
    if referencia is not None:   # sanidade: o Ridge daqui tem de ser o do experimento principal
        ref = referencia[referencia.modelo == "ridge"].set_index(["rep", "fold"])["rmse"]
        dif = max(abs(r["variantes"]["ridge"]["rmse"] - ref.loc[(r["rep"], r["fold"])]) for r in registros)
        if dif > 1e-9:
            raise AssertionError(f"Ridge difere do experimento principal (dif. max. {dif:.2e})")
        log.info("Ridge igual ao do experimento principal em todos os folds (dif. max. %.1e)", dif)
    resumo = resumir(registros, repeticoes, referencia)
    resumo.to_csv(saida / "resumo.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log.info("resumo (dif < 0 = melhor):\n%s", resumo.round(4).to_string(index=False))
    log.info("inclinacao da calibracao (LOO) na base: %.3f", np.mean([r["inclinacao_loo"] for r in registros]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
