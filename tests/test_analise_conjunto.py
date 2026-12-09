# wnn-ames/tests/test_analise_conjunto.py
"""Analise de uma execucao num conjunto qualquer (experimentos/analise_conjunto.py), com o Parkinson's
sintetico de ponta a ponta."""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest
from test_data import parkinsons_sintetico
from test_execucao import CONFIG, _rodar

from wnn_ames import data as dados_mod

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimentos"))
import analise_conjunto as ac  # noqa: E402
from analise_proximos_passos import AnaliseInterrompida  # noqa: E402

REW = 'codificacao = "termometro_quantis"\nbits = [8]\ntupla = [4, 8]\nmedia = ["simples", "exponencial"]\n'


def _config():
    base = CONFIG.split("[modelos.media]")[0].replace(
        "[dados]\n", '[dados]\nconjunto = "parkinsons"\nalvo = "total_UPDRS"\n')
    base = "\n".join(linha for linha in base.splitlines() if not linha.startswith("remover_area_acima_de")) + "\n"
    return (base + '[modelos.media]\ntipo = "media"\n\n[modelos.ridge]\ntipo = "ridge"\nalphas = [1.0, 10.0]\n'
            + '\n[modelos.rew_quantis_numpy]\ntipo = "rew"\nbackend = "numpy"\n' + REW
            + '\n[modelos.rew_p1_importancia]\ntipo = "rew"\nbackend = "numpy"\nimportancia = [0.0, 2.0]\n' + REW
            + '\n[modelos.rew_p3_calibrada]\ntipo = "rew_calibrada"\ncalibracao = "isotonica"\n' + REW
            + '\n[modelos.rew_p1_p3]\ntipo = "rew_calibrada"\ncalibracao = "isotonica"\n'
            + 'importancia = [0.0, 2.0]\n' + REW)


def test_analise_de_um_conjunto_de_ponta_a_ponta(tmp_path, monkeypatch):
    caminho = tmp_path / "parkinsons_updrs.data"
    parkinsons_sintetico(caminho, n=90)
    monkeypatch.setattr(dados_mod, "PARKINSONS_SHA256", hashlib.sha256(caminho.read_bytes()).hexdigest())
    _rodar(tmp_path, caminho, "pk", "--serial", texto=_config())
    args = [str(tmp_path / "pk"), "--config", str(tmp_path / "pk.toml"), "--dados", str(caminho)]
    assert ac.main(args) == 0
    saida = tmp_path / "pk" / "analise"
    prim = pd.read_csv(saida / "testes_primarios.csv")
    assert list(prim.modelo) == list(ac.PASSOS) and prim["p_holm"].ge(prim["p"]).all()
    pares = pd.read_csv(saida / "testes_pares.csv")
    assert len(pares) == 15                                                  # 6 modelos: todos os pares
    com_passo = pares[pares.A.isin(ac.PASSOS) | pares.B.isin(ac.PASSOS)]
    assert com_passo.A.isin(ac.PASSOS).all()                                # orientados como passo - outro
    q = pd.read_csv(saida / "quintis.csv")
    assert q.groupby("modelo").exemplos.sum().eq(90).all()                  # todos os exemplos, nos 5 quintis
    resumo = pd.read_csv(saida / "resumo.csv")
    assert "mae_usd" not in resumo.columns                                   # alvo sem log: nada em "US$"
    assert {"rmse", "rmse_dp", "mae"} <= set(resumo.columns) and "rmse_log" not in resumo.columns
    bits = pd.read_csv(saida / "bits_passo1.csv")
    total = bits.groupby(["rep", "fold"]).agg(soma=("bits", "sum"), base=("bits_base", "first"),
                                              n=("variavel", "size"))
    assert (total.soma == total.base * total.n).all() and (total.n == 16).all()

    # um modelo com exemplos de teste diferentes: a analise para
    pred = pd.read_json(tmp_path / "pk" / "predicoes" / "ridge.jsonl", lines=True)
    pred.loc[0, "idx"] = list(reversed(pred.loc[0, "idx"]))[:-1] + [10_000]
    pred.to_json(tmp_path / "pk" / "predicoes" / "ridge.jsonl", orient="records", lines=True)
    with pytest.raises(AnaliseInterrompida, match="exemplos de teste diferentes"):
        ac.main(args)


def test_resumo_nomeia_as_colunas_pela_escala_do_alvo():
    from wnn_ames.analysis import summary_table
    df = pd.DataFrame({"modelo": ["a", "a", "b", "b"], "rmse": [1.0, 2.0, 3.0, 4.0], "mae": [0.5, 1.0, 1.5, 2.0],
                       "r2": 0.1, "mae_usd": float("nan"), "tempo_treino_s": 1.0, "tempo_predicao_s": 0.1,
                       "n_teste": 10, "tempo_busca_s": 2.0, "info_tamanho_bytes": 1024.0})
    ames = summary_table(df)
    assert {"rmse_log", "rmse_log_dp", "mae_log"} <= set(ames.columns)      # padrao: Ames, alvo em log
    pk = summary_table(df, alvo_log=False)
    assert {"rmse", "rmse_dp", "mae"} <= set(pk.columns) and not any(c.endswith("_log") for c in pk.columns)
    assert list(pk["rmse"]) == [1.5, 3.5]                                    # mesmos numeros, so o nome muda
