# wnn-ames/experimentos/analise_proximos_passos.py
"""Analise da rodada dos proximos passos aprovados (configs/proximos_passos.toml) contra o experimento
principal (results/experimento), nos mesmos 50 folds externos.

1. Pareamento: mesmos folds e mesmos exemplos de teste nas duas execucoes; senao, para.
2. Referencia: a ReW em numpy (rew_quantis_numpy) tem que escolher os mesmos hiperparametros e dar as
   mesmas predicoes da ReW da wisardpkg (rew_termo_quantis) em todos os folds; senao, para.
3. Testes primarios (definidos antes de rodar, docs/proximos-passos.md): cada passo contra a referencia
   em numpy, t corrigido (Nadeau-Bengio) com Holm sobre as 5 comparacoes.
4. Secundarios, como nos slides: todos os pares entre os 9 modelos do experimento principal e os 5
   novos (91 comparacoes, Holm) e o ranking medio de Friedman/Nemenyi.
5. Erro e vies por quintil de preco (mesma conta do notebook: predicao media de cada casa nas 10
   repeticoes), escolhas da busca interna, custo e bits por variavel no passo 1.

    python experimentos/analise_proximos_passos.py results/proximos_passos_protocolo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wnn_ames import analysis as A
from wnn_ames.binarize import Binarizer
from wnn_ames.config import load_config
from wnn_ames.data import load_ames
from wnn_ames.preprocess import AmesPreprocessor
from wnn_ames.protocol import make_splits
from wnn_ames.stats import corrected_resampled_ttest, friedman_nemenyi, holm, pairwise_tests

REF_WISARD = "rew_termo_quantis"
REF_NUMPY = "rew_quantis_numpy"
PASSOS = {
    "rew_p1_importancia": "P1 bits por importancia",
    "rew_p2_comite": "P2 comite de 5 ReWs",
    "rew_p3_calibrada": "P3 calibracao isotonica",
    "rew_p4_minone": "P4 minOne = 1",
    "rew_p1_p3": "P1 + P3",
}
DECK = ["media", "ridge", "random_forest", "xgboost", "mlp", "rew_termo_linear", "rew_termo_quantis",
        "rew_onehot_quantis", "crew_termo_quantis"]
ESCOLHA_REW = ["param_bits", "param_tupla", "param_media"]
TOL_PRED = 1e-9          # log(preco); potencia e exponencial diferem da biblioteca em ~1 ULP
QUINTIS = ["1o (mais baratas)", "2o", "3o", "4o", "5o (mais caras)"]


class AnaliseInterrompida(SystemExit):
    pass


def _por_fold(df: pd.DataFrame, modelo: str, coluna: str = "rmse") -> pd.Series:
    s = df[df.modelo == modelo].set_index(["rep", "fold"])[coluna].sort_index()
    if s.empty:
        raise AnaliseInterrompida(f"modelo '{modelo}' sem resultados")
    return s


# --------------------------------------------------------------------------- #
# 1 e 2: conferencias
# --------------------------------------------------------------------------- #
def conferir_pareamento(ref: pd.DataFrame, nova: pd.DataFrame, pred_ref: pd.DataFrame,
                        pred_nova: pd.DataFrame) -> tuple[int, int]:
    """Mesmos folds (e tamanhos) e mesmos exemplos de teste em todos os modelos. Devolve (k, r)."""
    k, r = A.check_complete(ref)
    if A.check_complete(nova) != (k, r):
        raise AnaliseInterrompida("a execucao nova tem outro numero de folds ou repeticoes")
    tamanhos_ref = ref.groupby(["rep", "fold"])[["n_treino", "n_teste"]].first()
    tamanhos_nova = nova.groupby(["rep", "fold"])[["n_treino", "n_teste"]].first()
    if not tamanhos_ref.equals(tamanhos_nova):
        raise AnaliseInterrompida("tamanhos de treino/teste diferentes da referencia: folds diferentes?")
    teste_ref = pred_ref[pred_ref.modelo == REF_WISARD].groupby(["rep", "fold"])["idx"].apply(frozenset)
    for modelo, g in pred_nova.groupby("modelo"):
        teste = g.groupby(["rep", "fold"])["idx"].apply(frozenset)
        if not teste.equals(teste_ref):
            raise AnaliseInterrompida(f"{modelo}: exemplos de teste diferentes dos da referencia")
    return k, r


def conferir_referencia(ref: pd.DataFrame, nova: pd.DataFrame, pred_ref: pd.DataFrame,
                        pred_nova: pd.DataFrame) -> dict:
    """A ReW em numpy repete a da wisardpkg: mesma escolha e mesmas predicoes em todos os folds."""
    a = ref[ref.modelo == REF_WISARD].set_index(["rep", "fold"])[ESCOLHA_REW].sort_index()
    b = nova[nova.modelo == REF_NUMPY].set_index(["rep", "fold"])[ESCOLHA_REW].sort_index()
    if not a.index.equals(b.index):
        raise AnaliseInterrompida("a ReW em numpy e a da wisardpkg nao tem os mesmos folds")
    numericos = ["param_bits", "param_tupla"]          # numero (512 e 512.0 sao a mesma escolha) e texto
    diferentes = (a[numericos].astype(float).ne(b[numericos].astype(float)).any(axis=1)
                  | a["param_media"].astype(str).ne(b["param_media"].astype(str)))
    if diferentes.any():
        lista = "\n".join(f"  rep {rp} fold {fd}: wisardpkg {a.loc[(rp, fd)].tolist()} "
                          f"x numpy {b.loc[(rp, fd)].tolist()}" for rp, fd in diferentes[diferentes].index)
        raise AnaliseInterrompida(f"a ReW em numpy escolheu outros hiperparametros em "
                                  f"{int(diferentes.sum())} folds:\n{lista}")
    chave = ["rep", "fold", "idx"]
    pa = pred_ref[pred_ref.modelo == REF_WISARD].set_index(chave)["pred"].sort_index()
    pb = pred_nova[pred_nova.modelo == REF_NUMPY].set_index(chave)["pred"].sort_index()
    if not pa.index.equals(pb.index):
        raise AnaliseInterrompida("predicoes da referencia e da ReW em numpy cobrem exemplos diferentes")
    dif = np.abs(pa.to_numpy() - pb.to_numpy())
    if dif.max() > TOL_PRED:
        pior = pa.index[int(np.argmax(dif))]
        raise AnaliseInterrompida(f"predicoes da ReW em numpy diferem da wisardpkg (dif. max. {dif.max():.2e} "
                                  f"em rep {pior[0]} fold {pior[1]} casa {pior[2]})")
    rmse_a, rmse_b = _por_fold(ref, REF_WISARD), _por_fold(nova, REF_NUMPY)
    return {"folds": int(len(a)), "escolhas_iguais": int((~diferentes).sum()), "dif_max_pred": float(dif.max()),
            "dif_max_rmse": float(np.max(np.abs(rmse_a.to_numpy() - rmse_b.to_numpy()))),
            "rmse_wisardpkg": float(rmse_a.mean()), "rmse_numpy": float(rmse_b.mean())}


# --------------------------------------------------------------------------- #
# 3 e 4: testes
# --------------------------------------------------------------------------- #
def veredito(dif: float, ic: tuple[float, float], p_holm: float, alfa: float = 0.05) -> str:
    """Criterio da triagem: o IC 95% inteiro de um lado do zero e p de Holm < alfa."""
    if p_holm < alfa and ic[1] < 0:
        return "melhora"
    if p_holm < alfa and ic[0] > 0:
        return "piora"
    return "sem diferenca"


def testes_primarios(nova: pd.DataFrame, k: int, r: int, alfa: float = 0.05) -> pd.DataFrame:
    base = _por_fold(nova, REF_NUMPY)
    n_tr, n_te = float(nova["n_treino"].mean()), float(nova["n_teste"].mean())
    linhas = []
    for modelo, rotulo in PASSOS.items():
        v = _por_fold(nova, modelo)
        if not v.index.equals(base.index):
            raise AnaliseInterrompida(f"{modelo}: folds diferentes dos da referencia em numpy")
        t = corrected_resampled_ttest(v.to_numpy(), base.to_numpy(), n_tr, n_te, k=k, r=r)
        linhas.append({"modelo": modelo, "passo": rotulo, "rmse": float(v.mean()), "rmse_ref": float(base.mean()),
                       "dif": t.diferenca_media, "ic95_inf": t.ic95[0], "ic95_sup": t.ic95[1], "t": t.t,
                       "p": t.p, "melhor_em": int((v.to_numpy() < base.to_numpy()).sum()),
                       "pior_em": int((v.to_numpy() > base.to_numpy()).sum())})
    out = pd.DataFrame(linhas)
    out["p_holm"] = holm(out["p"].to_numpy())
    out["veredito"] = [veredito(d, (lo, hi), p, alfa) for d, lo, hi, p
                       in out[["dif", "ic95_inf", "ic95_sup", "p_holm"]].itertuples(index=False)]
    return out


def combinar(ref: pd.DataFrame, nova: pd.DataFrame) -> pd.DataFrame:
    colunas = ["modelo", "rep", "fold", "rmse", "n_treino", "n_teste"]
    faltam = [m for m in DECK if m not in set(ref.modelo)]
    if faltam:
        raise AnaliseInterrompida(f"a referencia nao tem os modelos dos slides: {faltam}")
    return pd.concat([ref[ref.modelo.isin(DECK)][colunas], nova[nova.modelo.isin(PASSOS)][colunas]],
                     ignore_index=True)


def testes_secundarios(comb: pd.DataFrame, k: int, r: int) -> tuple[pd.DataFrame, dict]:
    pares = pairwise_tests(comb, "rmse", k=k, r=r)
    novos = pares[pares.A.isin(PASSOS) | pares.B.isin(PASSOS)].copy()
    # orienta cada linha como (passo - outro): dif < 0 = o passo erra menos
    troca = ~novos.A.isin(PASSOS)
    novos.loc[troca, ["A", "B"]] = novos.loc[troca, ["B", "A"]].to_numpy()
    novos.loc[troca, "dif_media_A_menos_B"] *= -1
    novos.loc[troca, ["ic95_inf", "ic95_sup"]] = -novos.loc[troca, ["ic95_sup", "ic95_inf"]].to_numpy()
    novos.loc[troca, "t"] *= -1
    fr = friedman_nemenyi(comb, "rmse")
    return novos.reset_index(drop=True), {**fr, "n_comparacoes": int(len(pares))}


# --------------------------------------------------------------------------- #
# 5: quintis, escolhas, custo, bits do passo 1
# --------------------------------------------------------------------------- #
def por_quintil(pred: pd.DataFrame, modelos: list[str]) -> pd.DataFrame:
    """RMSE e vies (media de previsto - real, em log) por quintil do preco real, com a predicao media de
    cada casa nas repeticoes (a conta do notebook, celula da tabela por quintil)."""
    por_casa = pred.groupby(["modelo", "idx"]).agg(y=("y", "first"), pred=("pred", "mean")).reset_index()
    linhas = []
    limites = None
    for modelo in modelos:
        s = por_casa[por_casa.modelo == modelo].copy()
        if s.empty:
            raise AnaliseInterrompida(f"sem predicoes de '{modelo}'")
        s["quintil"], cortes = pd.qcut(np.exp(s.y), 5, labels=QUINTIS, retbins=True)
        if limites is None:
            limites = cortes
        elif not np.allclose(limites, cortes):
            raise AnaliseInterrompida(f"{modelo}: casas diferentes das dos outros modelos")
        for q, g in s.groupby("quintil", observed=True):
            vies = float(np.mean(g.pred - g.y))
            linhas.append({"modelo": modelo, "quintil": q, "rmse": float(np.sqrt(np.mean((g.y - g.pred) ** 2))),
                           "vies_log": vies, "vies_pct": 100 * (np.exp(vies) - 1), "casas": int(len(g))})
    out = pd.DataFrame(linhas)
    out.attrs["limites_usd"] = limites
    return out


def escolhas(nova: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for modelo in [REF_NUMPY, *PASSOS]:
        g = nova[nova.modelo == modelo]
        for col in [c for c in g.columns if c.startswith("param_") and g[c].notna().any()]:
            for valor, n in g[col].astype(str).value_counts().items():
                linhas.append({"modelo": modelo, "parametro": col.removeprefix("param_"), "valor": valor,
                               "folds": int(n)})
    return pd.DataFrame(linhas)


def custos(nova: pd.DataFrame) -> pd.DataFrame:
    g = nova.groupby("modelo")
    t = pd.DataFrame({
        "treino_s": g["tempo_treino_s"].mean(),
        "predicao_us_por_amostra": g["tempo_predicao_s"].sum() / g["n_teste"].sum() * 1e6,
        "busca_s": g["tempo_busca_s"].mean(),
        "tamanho_mb": g["info_tamanho_bytes"].mean() / 2**20,
        "sem_voto_pct": 100 * g["sem_voto_teste"].sum() / g["n_teste"].sum(),
    })
    for c in ("treino_s", "predicao_us_por_amostra", "busca_s", "tamanho_mb"):
        t[f"{c}_x_ref"] = t[c] / t.loc[REF_NUMPY, c]
    return t.loc[[REF_NUMPY, *PASSOS]]


def bits_passo1(nova: pd.DataFrame, caminho_dados: str, limite_area: float, folds: int, repeticoes: int,
                semente: int, modelo: str = "rew_p1_importancia") -> pd.DataFrame:
    """Bits por variavel numerica que o passo 1 usou no retreino de cada fold (com o gamma e os bits que a
    busca escolheu), refazendo o pre-processamento e o Binarizer no treino do fold."""
    d = load_ames(caminho_dados, limite_area)
    splits = {(s.rep, s.fold): s for s in make_splits(d.n, folds, repeticoes, semente)}
    g = nova[nova.modelo == modelo].set_index(["rep", "fold"])
    linhas = []
    for (rep, fold), row in g.iterrows():
        s = splits[(rep, fold)]
        if len(s.train_idx) != row["n_treino"]:
            raise AnaliseInterrompida(f"rep {rep} fold {fold}: treino com {len(s.train_idx)} casas, o registro diz "
                                      f"{row['n_treino']}")
        gama, bits = float(row["param_importancia"]), int(row["param_bits"])
        Xtr, ytr = d.X.iloc[s.train_idx], d.y[s.train_idx]
        blocos = AmesPreprocessor(d.numeric, d.categorical).fit(Xtr).transform_blocks(Xtr)
        binz = Binarizer("termometro_quantis", bits, importancia=gama).fit(blocos, ytr)
        por_var = (binz.bits_por_variavel_ if binz.bits_por_variavel_ is not None
                   else np.full(len(d.numeric), bits))
        if len(por_var) != len(d.numeric):
            raise AnaliseInterrompida("numero de variaveis numericas diferente do Binarizer")
        for nome, b in zip(d.numeric, por_var, strict=True):
            linhas.append({"rep": rep, "fold": fold, "gama": gama, "bits_base": bits, "variavel": nome,
                           "bits": int(b)})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("nova", type=Path)
    ap.add_argument("--referencia", type=Path, default=Path("results/experimento"))
    ap.add_argument("--config", default="configs/proximos_passos.toml", help="configuracao da execucao nova")
    ap.add_argument("--dados", help="caminho do CSV (sobrepoe [dados].caminho)")
    ap.add_argument("--saida", type=Path, default=None, help="pasta (padrao: <nova>/analise)")
    args = ap.parse_args(argv)
    saida = args.saida or args.nova / "analise"
    saida.mkdir(parents=True, exist_ok=True)

    ref, nova = A.load_results(args.referencia), A.load_results(args.nova)
    pred_ref, pred_nova = A.load_predictions(args.referencia), A.load_predictions(args.nova)
    faltam = [m for m in [REF_NUMPY, *PASSOS] if m not in set(nova.modelo)]
    if faltam:
        raise AnaliseInterrompida(f"execucao nova sem os modelos {faltam}")
    k, r = conferir_pareamento(ref, nova, pred_ref, pred_nova)
    eq = conferir_referencia(ref, nova, pred_ref, pred_nova)
    print(f"Pareamento ok: {r} x {k}-fold, mesmos exemplos de teste.")
    print(f"Referencia ok: ReW em numpy = wisardpkg em {eq['escolhas_iguais']}/{eq['folds']} folds "
          f"(mesma escolha; dif. max. das predicoes {eq['dif_max_pred']:.1e}, do RMSE {eq['dif_max_rmse']:.1e}).")

    resumo = A.summary_table(nova[nova.modelo.isin([REF_NUMPY, *PASSOS])])
    prim = testes_primarios(nova, k, r)
    comb = combinar(ref, nova)
    sec, fr = testes_secundarios(comb, k, r)
    quint = por_quintil(pd.concat([pred_ref[pred_ref.modelo.isin([REF_WISARD, "xgboost", "ridge"])],
                                   pred_nova[pred_nova.modelo.isin([REF_NUMPY, *PASSOS])]]),
                        [REF_WISARD, REF_NUMPY, *PASSOS, "xgboost", "ridge"])
    esc, cus = escolhas(nova), custos(nova)
    cfg = load_config(args.config)
    bits = bits_passo1(nova, args.dados or cfg.dados.caminho, cfg.dados.remover_area_acima_de, k, r,
                       cfg.protocolo.semente)

    resumo.to_csv(saida / "resumo.csv", encoding="utf-8")
    prim.to_csv(saida / "testes_primarios.csv", index=False, encoding="utf-8")
    sec.to_csv(saida / "testes_secundarios.csv", index=False, encoding="utf-8")
    fr["rank_medio"].rename("rank_medio").to_csv(saida / "ranks_friedman.csv", encoding="utf-8")
    quint.to_csv(saida / "quintis.csv", index=False, encoding="utf-8")
    esc.to_csv(saida / "escolhas.csv", index=False, encoding="utf-8")
    cus.to_csv(saida / "custos.csv", encoding="utf-8")
    bits.to_csv(saida / "bits_passo1.csv", index=False, encoding="utf-8")
    pd.Series(eq).to_csv(saida / "conferencia_referencia.csv", header=["valor"], encoding="utf-8")

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"\nResumo (media dos {k * r} folds):\n" + resumo.round(4).to_string())
        print("\nTestes primarios (passo - referencia em numpy; Holm sobre 5):\n"
              + prim.drop(columns=["rmse_ref"]).round(4).to_string(index=False))
        contra = sec[sec.B.isin(["xgboost", "ridge", "random_forest", "mlp", REF_WISARD])]
        colunas = ["A", "B", "dif_media_A_menos_B", "ic95_inf", "ic95_sup", "p_holm"]
        print(f"\nSecundarios (Holm sobre {fr['n_comparacoes']} pares, como nos slides):\n"
              + contra[colunas].round(4).to_string(index=False))
        print(f"\nFriedman: estatistica {fr['estatistica']:.1f}, p {fr['p']:.1e}, CD de Nemenyi {fr['cd']:.2f}")
        print(fr["rank_medio"].round(2).to_string())
        lim = quint.attrs["limites_usd"]
        faixas = [f"{a / 1e3:.0f}-{b / 1e3:.0f}" for a, b in zip(lim[:-1], lim[1:], strict=True)]
        print("\nQuintis de preco (mil US$): " + ", ".join(faixas))
        print(quint.pivot(index="quintil", columns="modelo", values="vies_pct").round(1).to_string())
        print("\nCusto (refit no treino externo; x_ref = em relacao a ReW em numpy):\n" + cus.round(3).to_string())
        media_bits = (bits[bits.gama > 0].groupby("variavel")["bits"].mean().sort_values(ascending=False))
        print(f"\nPasso 1: gamma > 0 em {bits[bits.gama > 0][['rep', 'fold']].drop_duplicates().shape[0]} folds; "
              f"bits medios por variavel (top 10):\n" + media_bits.head(10).round(0).to_string())
    print(f"\nArquivos em {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
