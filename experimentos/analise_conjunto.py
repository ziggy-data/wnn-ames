# wnn-ames/experimentos/analise_conjunto.py
"""Analise de uma execucao completa num conjunto qualquer, com o protocolo dos slides; feita para
confirmar os passos aprovados fora do Ames (configs/parkinsons.toml -> results/parkinsons).

1. Conferencias que param: execucao completa e os mesmos exemplos de teste em todos os modelos.
2. Testes primarios (definidos antes de rodar): cada passo contra a ReW de referencia, t corrigido
   (Nadeau-Bengio) com Holm sobre os passos.
3. Como nos slides: todos os pares entre os modelos (Holm) e o ranking medio de Friedman/Nemenyi.
4. Erro e vies por quintil do alvo (predicao media de cada exemplo nas repeticoes), escolhas da busca
   interna, custo e bits por variavel no passo 1.

    python experimentos/analise_conjunto.py results/parkinsons --config configs/parkinsons.toml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analise_proximos_passos import AnaliseInterrompida, veredito  # noqa: E402

from wnn_ames import analysis as A  # noqa: E402
from wnn_ames.binarize import Binarizer  # noqa: E402
from wnn_ames.config import load_config  # noqa: E402
from wnn_ames.data import load_dataset  # noqa: E402
from wnn_ames.preprocess import AmesPreprocessor  # noqa: E402
from wnn_ames.protocol import make_splits  # noqa: E402
from wnn_ames.stats import corrected_resampled_ttest, friedman_nemenyi, holm, pairwise_tests  # noqa: E402

REFERENCIA = "rew_quantis_numpy"
PASSOS = ("rew_p1_importancia", "rew_p3_calibrada", "rew_p1_p3")
BASELINES = ("media", "ridge", "random_forest", "xgboost", "mlp")
QUINTIS = ["1o (menores)", "2o", "3o", "4o", "5o (maiores)"]


def _por_fold(df: pd.DataFrame, modelo: str, coluna: str = "rmse") -> pd.Series:
    s = df[df.modelo == modelo].set_index(["rep", "fold"])[coluna].sort_index()
    if s.empty:
        raise AnaliseInterrompida(f"modelo '{modelo}' sem resultados")
    return s


def conferir(df: pd.DataFrame, pred: pd.DataFrame, modelos: list[str]) -> tuple[int, int]:
    """Execucao completa, todos os modelos pedidos e os mesmos exemplos de teste em cada fold."""
    k, r = A.check_complete(df)
    faltam = [m for m in modelos if m not in set(df.modelo)]
    if faltam:
        raise AnaliseInterrompida(f"execucao sem os modelos {faltam}")
    testes = {m: g.groupby(["rep", "fold"])["idx"].apply(frozenset) for m, g in pred.groupby("modelo")}
    base = testes[modelos[0]]
    for m in modelos[1:]:
        if not testes[m].equals(base):
            raise AnaliseInterrompida(f"{m}: exemplos de teste diferentes dos de {modelos[0]}")
    return k, r


def testes_primarios(df: pd.DataFrame, referencia: str, passos: tuple[str, ...], k: int, r: int,
                     alfa: float = 0.05) -> pd.DataFrame:
    base = _por_fold(df, referencia)
    n_tr, n_te = float(df["n_treino"].mean()), float(df["n_teste"].mean())
    linhas = []
    for m in passos:
        v = _por_fold(df, m)
        if not v.index.equals(base.index):
            raise AnaliseInterrompida(f"{m}: folds diferentes dos da referencia")
        t = corrected_resampled_ttest(v.to_numpy(), base.to_numpy(), n_tr, n_te, k=k, r=r)
        linhas.append({"modelo": m, "rmse": float(v.mean()), "rmse_ref": float(base.mean()),
                       "dif": t.diferenca_media, "ic95_inf": t.ic95[0], "ic95_sup": t.ic95[1], "t": t.t, "p": t.p,
                       "melhor_em": int((v.to_numpy() < base.to_numpy()).sum()),
                       "pior_em": int((v.to_numpy() > base.to_numpy()).sum())})
    out = pd.DataFrame(linhas)
    out["p_holm"] = holm(out["p"].to_numpy())
    out["veredito"] = [veredito(d, (lo, hi), p, alfa) for d, lo, hi, p
                       in out[["dif", "ic95_inf", "ic95_sup", "p_holm"]].itertuples(index=False)]
    return out


def todos_os_pares(df: pd.DataFrame, passos: tuple[str, ...], k: int, r: int) -> tuple[pd.DataFrame, dict]:
    """Todos os pares (Holm sobre todos), com cada linha que envolve um passo orientada como passo - outro."""
    pares = pairwise_tests(df, "rmse", k=k, r=r)
    troca = pares.B.isin(passos) & ~pares.A.isin(passos)
    pares.loc[troca, ["A", "B"]] = pares.loc[troca, ["B", "A"]].to_numpy()
    pares.loc[troca, "dif_media_A_menos_B"] *= -1
    pares.loc[troca, ["ic95_inf", "ic95_sup"]] = -pares.loc[troca, ["ic95_sup", "ic95_inf"]].to_numpy()
    pares.loc[troca, "t"] *= -1
    return pares.reset_index(drop=True), {**friedman_nemenyi(df, "rmse"), "n_comparacoes": int(len(pares))}


def por_quintil(pred: pd.DataFrame, modelos: list[str], alvo_log: bool) -> pd.DataFrame:
    """RMSE e vies por quintil do alvo real, com a predicao media de cada exemplo nas repeticoes.
    Alvo em log (Ames): vies_pct = exp(media de previsto - real) - 1, a conta do notebook. Alvo na escala
    original (UPDRS): vies em pontos e vies_pct = media de (previsto / real - 1)."""
    por_ex = pred.groupby(["modelo", "idx"]).agg(y=("y", "first"), pred=("pred", "mean")).reset_index()
    linhas, limites = [], None
    for m in modelos:
        s = por_ex[por_ex.modelo == m].copy()
        if s.empty:
            raise AnaliseInterrompida(f"sem predicoes de '{m}'")
        escala = np.exp(s.y) if alvo_log else s.y
        s["quintil"], cortes = pd.qcut(escala, 5, labels=QUINTIS, retbins=True)
        if limites is None:
            limites = cortes
        elif not np.allclose(limites, cortes):
            raise AnaliseInterrompida(f"{m}: exemplos diferentes dos dos outros modelos")
        for q, g in s.groupby("quintil", observed=True):
            vies = float(np.mean(g.pred - g.y))
            pct = 100 * (np.exp(vies) - 1) if alvo_log else 100 * float(np.mean(g.pred / g.y - 1))
            linhas.append({"modelo": m, "quintil": q, "rmse": float(np.sqrt(np.mean((g.y - g.pred) ** 2))),
                           "vies": vies, "vies_pct": pct, "exemplos": int(len(g))})
    out = pd.DataFrame(linhas)
    out.attrs["limites"] = limites
    return out


def escolhas(df: pd.DataFrame, modelos: list[str]) -> pd.DataFrame:
    linhas = []
    for m in modelos:
        g = df[df.modelo == m]
        for col in [c for c in g.columns if c.startswith("param_") and g[c].notna().any()]:
            for valor, n in g[col].astype(str).value_counts().items():
                linhas.append({"modelo": m, "parametro": col.removeprefix("param_"), "valor": valor, "folds": int(n)})
    return pd.DataFrame(linhas)


def custos(df: pd.DataFrame, referencia: str, modelos: list[str]) -> pd.DataFrame:
    g = df[df.modelo.isin(modelos)].groupby("modelo")
    t = pd.DataFrame({
        "treino_s": g["tempo_treino_s"].mean(),
        "predicao_us_por_amostra": g["tempo_predicao_s"].sum() / g["n_teste"].sum() * 1e6,
        "busca_s": g["tempo_busca_s"].mean(),
        "tamanho_mb": g["info_tamanho_bytes"].mean() / 2**20 if "info_tamanho_bytes" in df else np.nan,
    })
    for c in ("treino_s", "predicao_us_por_amostra", "busca_s", "tamanho_mb"):
        t[f"{c}_x_ref"] = t[c] / t.loc[referencia, c]
    return t.loc[modelos]


def bits_passo1(df: pd.DataFrame, cfg, caminho_dados: str, modelo: str = "rew_p1_importancia") -> pd.DataFrame:
    """Bits por variavel numerica que o passo 1 usou no retreino de cada fold (gamma e bits escolhidos),
    refazendo o pre-processamento e o Binarizer no treino do fold."""
    d = load_dataset(caminho_dados, cfg.dados)
    p = cfg.protocolo
    splits = {(s.rep, s.fold): s for s in make_splits(d.n, p.folds, p.repeticoes, p.semente)}
    linhas = []
    for (rep, fold), row in df[df.modelo == modelo].set_index(["rep", "fold"]).iterrows():
        s = splits[(rep, fold)]
        if len(s.train_idx) != row["n_treino"]:
            raise AnaliseInterrompida(f"rep {rep} fold {fold}: treino com {len(s.train_idx)} exemplos, o registro "
                                      f"diz {row['n_treino']}")
        gama, bits = float(row["param_importancia"]), int(row["param_bits"])
        Xtr, ytr = d.X.iloc[s.train_idx], d.y[s.train_idx]
        blocos = AmesPreprocessor(d.numeric, d.categorical).fit(Xtr).transform_blocks(Xtr)
        binz = Binarizer("termometro_quantis", bits, importancia=gama).fit(blocos, ytr)
        por_var = binz.bits_por_variavel_ if binz.bits_por_variavel_ is not None else np.full(len(d.numeric), bits)
        for nome, b in zip(d.numeric, por_var, strict=True):
            linhas.append({"rep": rep, "fold": fold, "gama": gama, "bits_base": bits, "variavel": nome, "bits": int(b)})
    return pd.DataFrame(linhas)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pasta", type=Path)
    ap.add_argument("--config", required=True, help="configuracao da execucao (dados e protocolo)")
    ap.add_argument("--dados", help="caminho dos dados (sobrepoe [dados].caminho)")
    ap.add_argument("--referencia", default=REFERENCIA)
    ap.add_argument("--passos", nargs="+", default=list(PASSOS))
    ap.add_argument("--saida", type=Path, default=None, help="pasta (padrao: <pasta>/analise)")
    args = ap.parse_args(argv)
    saida = args.saida or args.pasta / "analise"
    saida.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    passos = tuple(args.passos)

    df, pred = A.load_results(args.pasta), A.load_predictions(args.pasta)
    modelos = sorted(df.modelo.unique())
    if args.referencia not in modelos:
        raise AnaliseInterrompida(f"referencia '{args.referencia}' fora da execucao")
    outros = [m for m in modelos if m not in (args.referencia, *passos)]
    k, r = conferir(df, pred, [args.referencia, *passos, *outros])
    alvo_log = cfg.dados.conjunto == "ames"
    print(f"Execucao ok: {len(modelos)} modelos, {r} x {k}-fold, mesmos exemplos de teste em todos.")

    resumo = A.summary_table(df, alvo_log=alvo_log).dropna(axis=1, how="all")
    prim = testes_primarios(df, args.referencia, passos, k, r)
    pares, fr = todos_os_pares(df, passos, k, r)
    rews = [args.referencia, *passos]
    quint = por_quintil(pred, [*rews, *[b for b in BASELINES if b in modelos and b != "media"]], alvo_log)
    esc, cus = escolhas(df, rews), custos(df, args.referencia, rews)
    bits = bits_passo1(df, cfg, args.dados or cfg.dados.caminho) if "rew_p1_importancia" in passos else pd.DataFrame()

    resumo.to_csv(saida / "resumo.csv", encoding="utf-8")
    prim.to_csv(saida / "testes_primarios.csv", index=False, encoding="utf-8")
    pares.to_csv(saida / "testes_pares.csv", index=False, encoding="utf-8")
    fr["rank_medio"].rename("rank_medio").to_csv(saida / "ranks_friedman.csv", encoding="utf-8")
    quint.to_csv(saida / "quintis.csv", index=False, encoding="utf-8")
    esc.to_csv(saida / "escolhas.csv", index=False, encoding="utf-8")
    cus.to_csv(saida / "custos.csv", encoding="utf-8")
    bits.to_csv(saida / "bits_passo1.csv", index=False, encoding="utf-8")

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"\nResumo (media dos {k * r} folds):\n" + resumo.round(4).to_string())
        print(f"\nTestes primarios (passo - {args.referencia}; Holm sobre {len(passos)}):\n"
              + prim.drop(columns=["rmse_ref"]).round(4).to_string(index=False))
        sel = pares[pares.A.isin(passos)][["A", "B", "dif_media_A_menos_B", "ic95_inf", "ic95_sup", "p_holm"]]
        print(f"\nPares com os passos (Holm sobre {fr['n_comparacoes']} pares):\n"
              + sel.round(4).to_string(index=False))
        print(f"\nFriedman: estatistica {fr['estatistica']:.1f}, p {fr['p']:.1e}, CD de Nemenyi {fr['cd']:.2f}")
        print(fr["rank_medio"].round(2).to_string())
        lim = quint.attrs["limites"]
        print("\nQuintis do alvo: " + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in zip(lim[:-1], lim[1:], strict=True)))
        print(quint.pivot(index="quintil", columns="modelo", values="vies_pct").round(1).to_string())
        print("\nCusto (retreino no treino externo; x_ref = em relacao a referencia):\n" + cus.round(3).to_string())
        if not bits.empty:
            imp = bits[bits.gama > 0]
            n_folds = imp[["rep", "fold"]].drop_duplicates().shape[0]
            top = imp.groupby("variavel")["bits"].mean().sort_values(ascending=False).head(8)
            print(f"\nPasso 1: gamma > 0 em {n_folds} folds; bits medios (top 8):\n" + top.round(0).to_string())
    print(f"\nArquivos em {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
