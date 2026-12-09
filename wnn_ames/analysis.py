# wnn-ames/wnn_ames/analysis.py
"""Analise dos resultados: tabelas, testes estatisticos e figuras.

    python -m wnn_ames.analysis results/experimento

Le <pasta>/resultados/*.jsonl, imprime o resumo e os testes e grava CSVs e figuras em
<pasta>/analise/. As mesmas funcoes sao usadas no notebook de relatorio.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import friedman_nemenyi, pairwise_tests

NOMES = {
    "media": "Media (trivial)",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "gradient_boosting": "GradientBoosting",
    "ntrn_termo_quantis": "n-tuple Regression Network (quantis)",
    "mlp": "MLP",
    "rew_termo_linear": "ReW termometro linear",
    "rew_termo_quantis": "ReW termometro quantis",
    "rew_onehot_quantis": "ReW one-hot quantis",
    "crew_termo_quantis": "ClusReW termometro quantis",
    # proximos passos aprovados (configs/proximos_passos.toml)
    "rew_quantis_numpy": "ReW termometro quantis (numpy)",
    "rew_p1_importancia": "P1: bits por importancia",
    "rew_p2_comite": "P2: comite de 5 ReWs",
    "rew_p3_calibrada": "P3: calibracao isotonica",
    "rew_p4_minone": "P4: minOne = 1",
    "rew_p1_p3": "P1 + P3",
}


def nome(modelo: str) -> str:
    return NOMES.get(modelo, modelo)


# --------------------------------------------------------------------------- #
# Leitura
# --------------------------------------------------------------------------- #
def _jsonl(pasta: Path):
    arquivos = sorted(pasta.glob("*.jsonl"))
    if not arquivos:
        raise FileNotFoundError(f"nenhum .jsonl em {pasta}; rode antes: python -m wnn_ames.run --config ...")
    for caminho in arquivos:
        with caminho.open(encoding="utf-8") as f:
            for linha in f:
                if linha.strip():
                    yield json.loads(linha)


def load_records(pasta: str | Path) -> list[dict]:
    """Um registro por (modelo, repeticao, fold), lido de <pasta>/resultados/*.jsonl."""
    unicos: dict[tuple, dict] = {}
    for r in _jsonl(Path(pasta) / "resultados"):
        unicos[(r["modelo"], r["rep"], r["fold"])] = r
    return list(unicos.values())


def flatten(records: list[dict]) -> pd.DataFrame:
    linhas = []
    for r in records:
        base = {k: v for k, v in r.items() if k not in ("params", "busca", "info", "contexto", "_pred")}
        for k, v in r["params"].items():
            base[f"param_{k}"] = v
        for k, v in r["info"].items():
            base[f"info_{k}"] = json.dumps(v) if isinstance(v, (list, dict)) else v
        linhas.append(base)
    return pd.DataFrame(linhas).sort_values(["modelo", "rep", "fold"]).reset_index(drop=True)


def load_results(pasta: str | Path) -> pd.DataFrame:
    return flatten(load_records(pasta))


def load_predictions(pasta: str | Path) -> pd.DataFrame:
    partes = {}
    for r in _jsonl(Path(pasta) / "predicoes"):
        partes[(r["modelo"], r["rep"], r["fold"])] = pd.DataFrame(
            {"modelo": r["modelo"], "rep": r["rep"], "fold": r["fold"],
             "idx": r["idx"], "y": r["y"], "pred": r["pred"]})
    return pd.concat(partes.values(), ignore_index=True)


def check_complete(df: pd.DataFrame) -> tuple[int, int]:
    """Devolve (k, r) e falha se algum modelo nao tiver todos os folds."""
    k, r = df["fold"].nunique(), df["rep"].nunique()
    contagem = df.groupby("modelo").size()
    incompletos = contagem[contagem != k * r]
    if len(incompletos):
        raise ValueError(f"experimento incompleto (esperado {k * r} folds por modelo): {incompletos.to_dict()}")
    return k, r


# --------------------------------------------------------------------------- #
# Tabelas
# --------------------------------------------------------------------------- #
def summary_table(df: pd.DataFrame, alvo_log: bool = True) -> pd.DataFrame:
    """Medias por modelo. Com alvo_log=False (alvo na escala original, como o UPDRS do Parkinson's), as
    colunas de erro saem sem o sufixo _log: rmse, rmse_dp e mae."""
    g = df.groupby("modelo")
    t = pd.DataFrame({
        "rmse_log": g["rmse"].mean(),
        "rmse_log_dp": g["rmse"].std(ddof=1),
        "mae_log": g["mae"].mean(),
        "r2": g["r2"].mean(),
        "mae_usd": g["mae_usd"].mean(),
        "treino_s": g["tempo_treino_s"].mean(),
        "predicao_us_por_amostra": (g["tempo_predicao_s"].sum() / g["n_teste"].sum()) * 1e6,
        "busca_s": g["tempo_busca_s"].mean(),
        "tamanho_kb": g["info_tamanho_bytes"].mean() / 1024,
        "folds": g.size(),
    })
    if "sem_voto_teste" in df.columns:
        wnn = df[df["familia"] == "wnn"].groupby("modelo")
        t["sem_voto_pct"] = 100 * wnn["sem_voto_teste"].sum() / wnn["n_teste"].sum()
    t = t.sort_values("rmse_log")
    if not alvo_log:
        t = t.rename(columns={"rmse_log": "rmse", "rmse_log_dp": "rmse_dp", "mae_log": "mae"})
    t.index = [nome(m) for m in t.index]
    t.index.name = "modelo"
    return t


def tests_table(df: pd.DataFrame, metrica: str = "rmse") -> pd.DataFrame:
    k, r = check_complete(df)
    out = pairwise_tests(df, metrica, k=k, r=r)
    out["A"] = out["A"].map(nome)
    out["B"] = out["B"].map(nome)
    return out.sort_values("p_holm").reset_index(drop=True)


def friedman_table(df: pd.DataFrame, metrica: str = "rmse") -> dict:
    check_complete(df)
    fr = friedman_nemenyi(df, metrica)
    fr["rank_medio"].index = [nome(m) for m in fr["rank_medio"].index]
    return fr


def chosen_params(df: pd.DataFrame, modelo: str) -> pd.DataFrame:
    """Configuracoes escolhidas pela busca interna e em quantos folds externos cada uma venceu."""
    cols = [c for c in df.columns if c.startswith("param_")]
    sub = df[df["modelo"] == modelo][cols].dropna(axis=1, how="all").copy()
    sub.columns = [c.removeprefix("param_") for c in sub.columns]
    for c in sub.columns:  # colunas de outros modelos viram float no DataFrame largo; volta a inteiro
        valores = pd.to_numeric(sub[c], errors="coerce")
        if valores.notna().all() and np.allclose(valores, np.round(valores)):
            sub[c] = valores.round().astype(int)
    return sub.value_counts().rename("folds").reset_index()


def search_surface(records: list[dict], modelo: str, linhas: str, colunas: str) -> pd.DataFrame:
    """RMSE interno medio por (linhas x colunas), pegando a melhor media em cada celula
    e fazendo a media sobre os folds externos."""
    tabelas = []
    for r in records:
        if r["modelo"] != modelo or not r["busca"]:
            continue
        b = pd.DataFrame([{**x["params"], "rmse": x["rmse_interno"]} for x in r["busca"]])
        tabelas.append(b.groupby([linhas, colunas])["rmse"].min())
    if not tabelas:
        raise ValueError(f"sem dados de busca para {modelo}")
    return pd.concat(tabelas, axis=1).mean(axis=1).unstack(colunas)


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
def _cores(modelos: list[str], df: pd.DataFrame) -> list[str]:
    familia = df.drop_duplicates("modelo").set_index("modelo")["familia"]
    return ["#c0392b" if familia[m] == "wnn" else "#2c3e50" for m in modelos]


def plot_rmse_box(df: pd.DataFrame, ax=None, excluir: tuple[str, ...] = ("media",)):
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(9, 4.5))[1]
    sub = df[~df["modelo"].isin(excluir)]
    ordem = sub.groupby("modelo")["rmse"].mean().sort_values().index.tolist()
    dados = [sub.loc[sub["modelo"] == m, "rmse"].to_numpy() for m in ordem]
    import matplotlib
    versao = tuple(int(x) for x in matplotlib.__version__.split(".")[:2])
    horizontal = {"orientation": "horizontal"} if versao >= (3, 10) else {"vert": False}
    bp = ax.boxplot(dados, patch_artist=True, widths=0.6, **horizontal)
    for patch, cor in zip(bp["boxes"], _cores(ordem, sub), strict=True):
        patch.set_facecolor(cor)
        patch.set_alpha(0.35)
    ax.set_yticks(range(1, len(ordem) + 1), [nome(m) for m in ordem])
    ax.invert_yaxis()
    ax.set_xlabel("RMSE em log(preco) por fold externo (menor e melhor)")
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("Erro por modelo (vermelho: redes sem peso)")
    return ax


def _annotate_without_overlap(ax, pontos: list[tuple[str, float, float]]) -> None:
    """Rotulos de pontos testando posicoes ao redor de cada um ate nao colidir com os ja colocados."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    opcoes = [((6, 4), "left"), ((6, -11), "left"), ((-6, 4), "right"), ((-6, -11), "right"), ((6, 12), "left")]
    caixas = []
    for texto, x, y in pontos:
        for deslocamento, alinhamento in opcoes:
            ann = ax.annotate(texto, (x, y), textcoords="offset points", xytext=deslocamento, fontsize=8,
                              ha=alinhamento)
            caixa = ann.get_window_extent(renderer).expanded(1.02, 1.1)
            if not any(caixa.overlaps(c) for c in caixas):
                caixas.append(caixa)
                break
            ann.remove()
        else:  # nenhuma posicao livre: fica na primeira
            ann = ax.annotate(texto, (x, y), textcoords="offset points", xytext=opcoes[0][0], fontsize=8)
            caixas.append(ann.get_window_extent(renderer))


def plot_cost_vs_error(df: pd.DataFrame, ax=None, excluir: tuple[str, ...] = ("media",)):
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(7.5, 4.5))[1]
    sub = df[~df["modelo"].isin(excluir)]
    g = sub.groupby("modelo").agg(rmse=("rmse", "mean"), treino=("tempo_treino_s", "mean"),
                                  tam=("info_tamanho_bytes", "mean"))
    cores = _cores(g.index.tolist(), sub)
    ax.scatter(g["treino"], g["rmse"], s=40 + 260 * g["tam"] / g["tam"].max(), c=cores, alpha=0.6,
               edgecolors="black", linewidths=0.5)
    _annotate_without_overlap(ax, [(nome(m), row["treino"], row["rmse"]) for m, row in g.iterrows()])
    ax.set_xscale("log")
    ax.set_xlabel("tempo de treino no fold externo (s, escala log)")
    ax.set_ylabel("RMSE medio (log)")
    ax.set_title("Custo x erro (area do ponto ~ tamanho do modelo)")
    ax.grid(alpha=0.3)
    return ax


def plot_ranks(fr: dict, ax=None):
    import matplotlib.pyplot as plt
    ranks = fr["rank_medio"]
    ax = ax or plt.subplots(figsize=(7.5, 0.45 * len(ranks) + 1.2))[1]
    y = np.arange(len(ranks))
    ax.barh(y, ranks.to_numpy(), color="#7f8c8d", alpha=0.6)
    ax.set_yticks(y, ranks.index)
    ax.invert_yaxis()
    melhor = ranks.iloc[0]
    ax.axvline(melhor + fr["cd"], color="#c0392b", ls="--", lw=1)
    ax.text(melhor + fr["cd"], len(ranks) - 0.4, f" CD Nemenyi = {fr['cd']:.2f}", color="#c0392b", fontsize=8)
    ax.set_xlabel("rank medio nos folds (1 = melhor)")
    ax.set_title(f"Friedman: p = {fr['p']:.2g} (descritivo: folds de um mesmo dataset)")
    return ax


def plot_surface(tab: pd.DataFrame, titulo: str, ax=None):
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(6.5, 4))[1]
    valores = tab.to_numpy(dtype=float)
    im = ax.imshow(valores, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(tab.shape[1]), tab.columns)
    ax.set_yticks(range(tab.shape[0]), tab.index)
    ax.set_xlabel(tab.columns.name)
    ax.set_ylabel(tab.index.name)
    lo, hi = np.nanmin(valores), np.nanmax(valores)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = valores[i, j]
            if np.isfinite(v):
                claro = (v - lo) / (hi - lo or 1.0) < 0.5        # viridis_r: valores baixos sao amarelos
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                        color="black" if claro else "white")
    ax.figure.colorbar(im, ax=ax, label="RMSE interno medio")
    ax.set_title(titulo)
    return ax


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Resumo, testes e figuras de um experimento concluido")
    ap.add_argument("pasta", help="pasta de resultados (ex.: results/experimento)")
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pasta = Path(args.pasta)
    destino = pasta / "analise"
    destino.mkdir(exist_ok=True)
    records = load_records(pasta)
    df = flatten(records)
    k, r = check_complete(df)

    resumo = summary_table(df)
    testes = tests_table(df)
    fr = friedman_table(df)
    resumo.to_csv(destino / "resumo.csv", encoding="utf-8")
    testes.to_csv(destino / "testes_pareados.csv", index=False, encoding="utf-8")
    fr["rank_medio"].rename("rank_medio").to_csv(destino / "ranks_friedman.csv", encoding="utf-8")

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(f"\n== Resumo ({r} x {k}-fold) ==\n{resumo.to_string()}")
        print(f"\n== Testes t corrigidos (Nadeau-Bengio), Holm ==\n{testes.to_string()}")
        print(f"\n== Friedman (descritivo) ==  estat={fr['estatistica']:.2f}  p={fr['p']:.3g}  CD={fr['cd']:.3f}")
        print(fr["rank_medio"].to_string())

    plot_rmse_box(df).figure.savefig(destino / "rmse_por_modelo.png", dpi=150, bbox_inches="tight")
    plot_cost_vs_error(df).figure.savefig(destino / "custo_x_erro.png", dpi=150, bbox_inches="tight")
    plot_ranks(fr).figure.savefig(destino / "ranks_friedman.png", dpi=150, bbox_inches="tight")
    for m in sorted(df.loc[df["familia"] == "wnn", "modelo"].unique()):
        if m.startswith("rew"):
            tab = search_surface(records, m, "tupla", "bits")
            plot_surface(tab, f"{nome(m)}: busca interna").figure.savefig(
                destino / f"busca_{m}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"\nCSVs e figuras em {destino}")


if __name__ == "__main__":
    main()
