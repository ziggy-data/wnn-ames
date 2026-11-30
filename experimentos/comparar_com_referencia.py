# wnn-ames/experimentos/comparar_com_referencia.py
"""Compara uma execucao nova (mesmos folds e semente) com a execucao de referencia, fold a fold.

Para cada modelo novo: medias das metricas, escolha mais frequente de hiperparametros e o t corrigido
(Nadeau-Bengio) contra modelos da referencia (por padrao a ReW por quantis, o Ridge e o XGBoost),
com Holm sobre todas as comparacoes. Antes, confere que os folds batem (mesmos tamanhos) e que o
Ridge, se estiver nas duas, deu exatamente o mesmo resultado.

    python experimentos/comparar_com_referencia.py results/trabalhos_futuros
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wnn_ames.stats import corrected_resampled_ttest, holm

METRICAS = ("rmse", "mae", "r2", "mae_usd", "vies")


def carregar(pasta: Path) -> pd.DataFrame:
    arquivo = pasta / "resultados.csv"
    if not arquivo.is_file():
        raise SystemExit(f"nao achei {arquivo}")
    return pd.read_csv(arquivo)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("nova", type=Path)
    ap.add_argument("--referencia", type=Path, default=Path("results/experimento"))
    ap.add_argument("--contra", nargs="+", default=["rew_termo_quantis", "ridge", "xgboost"])
    ap.add_argument("--saida", type=Path, default=None, help="CSV com as comparacoes (padrao: <nova>/comparacoes.csv)")
    args = ap.parse_args(argv)
    nova, ref = carregar(args.nova), carregar(args.referencia)
    chave = ["rep", "fold"]
    folds = sorted(map(tuple, ref[chave].drop_duplicates().to_numpy()))
    k, r = int(ref["fold"].nunique()), int(ref["rep"].nunique())

    if "ridge" in set(nova.modelo) & set(ref.modelo):
        a = nova[nova.modelo == "ridge"].set_index(chave)["rmse"].sort_index()
        b = ref[ref.modelo == "ridge"].set_index(chave)["rmse"].sort_index()
        dif = float(np.max(np.abs(a.to_numpy() - b.to_numpy())))
        if dif > 1e-9:
            raise SystemExit(f"Ridge da execucao nova difere da referencia (dif. max. {dif:.2e}): folds diferentes?")
        print(f"Ridge igual a referencia nos {len(a)} folds (dif. max. {dif:.1e})")

    def por_fold(df, modelo, metrica="rmse"):
        g = df[df.modelo == modelo].set_index(chave).sort_index()
        if sorted(g.index) != folds:
            raise SystemExit(f"{modelo}: folds diferentes dos da referencia")
        return g[metrica].to_numpy(), g

    n_tr = float(ref["n_treino"].mean())
    n_te = float(ref["n_teste"].mean())
    resumo, testes = [], []
    params = [c for c in nova.columns if c.startswith("param_")]
    for modelo in [m for m in nova.modelo.unique() if m != "ridge"]:
        v, g = por_fold(nova, modelo)
        escolhas = g[[c for c in params if g[c].notna().any()]].astype(str).agg(" ".join, axis=1).value_counts()
        resumo.append({"modelo": modelo, **{m: g[m].mean() for m in METRICAS if m in g},
                       "escolha_mais_frequente": f"{escolhas.index[0]} ({escolhas.iloc[0]}/{len(g)})"})
        for contra in args.contra:
            w, _ = por_fold(ref, contra)
            t = corrected_resampled_ttest(v, w, n_tr, n_te, k=k, r=r)
            testes.append({"modelo": modelo, "contra": contra, "dif_rmse": t.diferenca_media,
                           "ic95_inf": t.ic95[0], "ic95_sup": t.ic95[1], "p": t.p, "melhor_em": int((v < w).sum())})
    testes = pd.DataFrame(testes)
    testes["p_holm"] = holm(testes["p"].to_numpy())
    resumo = pd.DataFrame(resumo)
    ref_resumo = (ref[ref.modelo.isin(args.contra)].groupby("modelo")[[m for m in METRICAS if m in ref]].mean()
                  .reset_index().assign(escolha_mais_frequente="(referencia)"))
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 90):
        print(pd.concat([resumo, ref_resumo]).sort_values("rmse").round(4).to_string(index=False))
        print()
        print(testes.round(4).to_string(index=False))
    saida = args.saida or args.nova / "comparacoes.csv"
    testes.to_csv(saida, index=False, encoding="utf-8")
    resumo.to_csv(saida.with_name("resumo_modelos.csv"), index=False, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
