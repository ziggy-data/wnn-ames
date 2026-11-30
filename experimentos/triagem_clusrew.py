# wnn-ames/experimentos/triagem_clusrew.py
"""Triagem da ClusReW propria (wnn_ames/extensoes.py), com o que a tese do artigo pede como trabalho
futuro: mapeamento e tupla por discriminador e politicas de predicao que combinam os discriminadores.

10 x 5-fold, mesmos folds e sementes do experimento principal, termometro por quantis com 512 bits,
media exponencial. Base: a ReW unica com tupla 40. Variantes: 2, 3 ou 5 grupos (k-means nas variaveis
padronizadas), tupla 40 em todos ou tuplas variadas, e beta = 0 (media simples dos discriminadores),
1, 4 ou infinito (vencedor unico, como a ClusReW da biblioteca).

    python experimentos/triagem_clusrew.py --processos 6 --saida results/triagem_clusrew
"""
from __future__ import annotations

import wnn_ames.worker  # noqa: F401,I001  (1 thread por processo: antes do numpy)

import argparse
import json
import logging
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from wnn_ames import pool
from wnn_ames.binarize import Binarizer
from wnn_ames.data import load_ames
from wnn_ames.extensoes import ClusReWNumpy
from wnn_ames.preprocess import AmesPreprocessor
from wnn_ames.protocol import ETAPA_REFIT, derive_seed, make_splits, metrics
from wnn_ames.rew import ReWNumpy
from wnn_ames.stats import corrected_resampled_ttest, holm

SEMENTE, FOLDS, BITS, MEDIA = 2026, 5, 512, "exponencial"
GRUPOS = {2: ([40, 40], [32, 48]), 3: ([40, 40, 40], [32, 40, 48]), 5: ([40] * 5, [24, 32, 40, 48, 56])}
BETAS = {"b0": 0.0, "b1": 1.0, "b4": 4.0, "vencedor": np.inf}

log = logging.getLogger("triagem_clusrew")
_ESTADO: dict = {}


def _init(caminho: str) -> None:
    _ESTADO["dados"] = load_ames(caminho, 4000)


def tarefa(rep: int, fold: int, idx_treino: list[int], idx_teste: list[int]) -> dict:
    d = _ESTADO["dados"]
    tr, te = np.asarray(idx_treino), np.asarray(idx_teste)
    Xtr, ytr, Xte, yte = d.X.iloc[tr], d.y[tr], d.X.iloc[te], d.y[te]
    semente = derive_seed(SEMENTE, rep, fold, ETAPA_REFIT)
    prep = AmesPreprocessor(d.numeric, d.categorical).fit(Xtr)
    btr, bte = prep.transform_blocks(Xtr), prep.transform_blocks(Xte)
    binz = Binarizer("termometro_quantis", BITS).fit(btr)
    Btr, Bte = binz.transform(btr), binz.transform(bte)
    pred = {"rew": ReWNumpy(40, mean=MEDIA, seed=semente).fit(Btr, ytr).predict(Bte)}
    tamanhos = {}
    for k, (iguais, variadas) in GRUPOS.items():
        for nome_t, tuplas in (("t40", iguais), ("tvar", variadas)):
            modelo = ClusReWNumpy(tuplas, mean=MEDIA, seed=semente, min_exemplos=5).fit(prep.transform(Xtr), Btr, ytr)
            tamanhos[f"k{k}_{nome_t}"] = modelo.tamanhos_
            for nome_b, beta in BETAS.items():
                pred[f"k{k}_{nome_t}_{nome_b}"] = modelo.predict(Bte, beta=beta)
    variantes = {}
    for nome, p in pred.items():
        if not np.all(np.isfinite(p)):
            raise FloatingPointError(f"{nome}: predicao nao finita")
        variantes[nome] = metrics(yte, p)
    return {"rep": rep, "fold": fold, "n_treino": len(tr), "n_teste": len(te), "variantes": variantes,
            "tamanhos": tamanhos}


def resumir(registros: list[dict]) -> pd.DataFrame:
    registros = sorted(registros, key=lambda r: (r["rep"], r["fold"]))
    reps = len({r["rep"] for r in registros})
    n_tr = float(np.mean([r["n_treino"] for r in registros]))
    n_te = float(np.mean([r["n_teste"] for r in registros]))
    base = np.array([r["variantes"]["rew"]["rmse"] for r in registros])
    linhas = []
    for nome in registros[0]["variantes"]:
        v = np.array([r["variantes"][nome]["rmse"] for r in registros])
        linha = {"variante": nome, "rmse": v.mean(), "dif_vs_rew": (v - base).mean(),
                 "melhor_que_rew": int((v < base).sum())}
        if nome != "rew":
            t = corrected_resampled_ttest(v, base, n_tr, n_te, k=FOLDS, r=reps)
            linha.update(p=t.p, ic95_inf=t.ic95[0], ic95_sup=t.ic95[1])
        linhas.append(linha)
    resumo = pd.DataFrame(linhas)
    outras = resumo.variante != "rew"
    resumo.loc[outras, "p_holm"] = holm(resumo.loc[outras, "p"].to_numpy())
    return resumo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default="data/AmesHousing.csv")
    ap.add_argument("--repeticoes", type=int, default=10)
    ap.add_argument("--processos", type=int, default=2)
    ap.add_argument("--saida", default="results/triagem_clusrew")
    args = ap.parse_args(argv)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    arquivo = saida / "folds.jsonl"
    if arquivo.exists():
        raise SystemExit(f"{arquivo} ja existe: use outra --saida ou apague a pasta")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(saida / "execucao.log", encoding="utf-8")])
    dados = load_ames(args.dados, 4000)
    splits = make_splits(len(dados.y), FOLDS, args.repeticoes, SEMENTE)
    registros = []
    try:
        with closing(pool.executar(splits, tarefa, lambda s: (s.rep, s.fold, s.train_idx.tolist(), s.test_idx.tolist()),
                                   processos=args.processos, por_processo=4, inicializador=_init,
                                   args_inicializador=(str(Path(args.dados).resolve()),))) as resultados:
            for i, (s, r) in enumerate(resultados, 1):
                with arquivo.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                registros.append(r)
                v = r["variantes"]
                log.info("[%2d/%d] rep %d fold %d  rew %.4f  k3_tvar: b0 %+.4f  vencedor %+.4f", i, len(splits),
                         s.rep, s.fold, v["rew"]["rmse"], v["k3_tvar_b0"]["rmse"] - v["rew"]["rmse"],
                         v["k3_tvar_vencedor"]["rmse"] - v["rew"]["rmse"])
    except pool.TarefaFalhou as exc:   # o traceback do processo vem em exc.detalhe
        log.error("FALHA no fold %d/%d:\n%s", exc.tarefa.rep, exc.tarefa.fold, exc.detalhe)
        return 1
    except pool.ExecucaoTravada as exc:
        log.error("execucao interrompida: %s", exc)
        return 1
    resumo = resumir(registros)
    resumo.to_csv(saida / "resumo.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log.info("resumo (dif < 0 = melhor que a ReW unica):\n%s", resumo.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
