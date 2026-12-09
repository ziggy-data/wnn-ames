# wnn-ames/tests/test_execucao.py
"""Execucao ponta a ponta numa base pequena: em paralelo ela termina (sem travar)
e da exatamente os mesmos numeros da execucao serial."""
import pandas as pd
import pytest

from wnn_ames import run

CONFIG = """
[dados]
caminho = "data/AmesHousing.csv"
remover_area_acima_de = 4000

[protocolo]
folds = 2
repeticoes = 1
folds_internos = 2
semente = 7

[execucao]
workers = 2
tarefas_por_processo = 2
saida = "results/teste"

[wnn]
sem_voto = "media_treino"

[modelos.media]
tipo = "media"

[modelos.ridge]
tipo = "ridge"
alphas = [1.0, 10.0]

[modelos.rew]
tipo = "rew"
codificacao = "termometro_quantis"
bits = [8]
tupla = [8]
media = ["simples"]

[modelos.crew]
tipo = "crew"
herda_de = "rew"
limite = [2]
min_score = [0.0]
threshold = [100]
"""


def _rodar(tmp_path, csv, nome, *extra, texto=CONFIG):
    config = tmp_path / f"{nome}.toml"
    config.write_text(texto, encoding="utf-8")
    saida = tmp_path / nome
    try:
        run.main(["--config", str(config), "--dados", str(csv), "--saida", str(saida), *extra])
    finally:
        for h in list(run.log.handlers):  # fecha o execucao.log (no Windows o arquivo aberto impede apagar a pasta)
            h.close()
            run.log.removeHandler(h)
    return pd.read_csv(saida / "resultados.csv").sort_values(["modelo", "rep", "fold"]).reset_index(drop=True)


def test_paralelo_termina_e_da_os_mesmos_numeros_da_serial(tmp_path, ames_like_csv):
    csv, _ = ames_like_csv
    serial = _rodar(tmp_path, csv, "serial", "--serial")
    # 3 lotes de 2 tarefas na fase 1 com 2 processos: exige trocar de processo no meio da fase
    paralelo = _rodar(tmp_path, csv, "paralelo", "--workers", "2", "--workers-crew", "2")
    assert len(serial) == len(paralelo) == 8      # (media, ridge, rew, crew) x 2 folds
    assert sorted(paralelo["modelo"].unique()) == ["crew", "media", "rew", "ridge"]
    for coluna in ("rmse", "mae", "r2"):
        assert serial[coluna].tolist() == paralelo[coluna].tolist()


def _config_rew(backend: str) -> str:
    """So media e ReW, com as quatro medias da biblioteca e duas tuplas, no backend pedido."""
    base = CONFIG.split("[modelos.rew]")[0]
    return base + f"""[modelos.rew]
tipo = "rew"
codificacao = "termometro_quantis"
bits = [8]
tupla = [4, 8]
media = ["simples", "potencia2", "harmonica", "exponencial"]
backend = "{backend}"
"""


def test_rew_numpy_escolhe_e_prediz_como_a_biblioteca(tmp_path, ames_like_csv):
    csv, _ = ames_like_csv
    biblioteca = _rodar(tmp_path, csv, "biblioteca", "--serial", texto=_config_rew("wisardpkg"))
    numpy = _rodar(tmp_path, csv, "numpy", "--serial", texto=_config_rew("numpy"))
    rew_b, rew_n = (r[r["modelo"] == "rew"].reset_index(drop=True) for r in (biblioteca, numpy))
    assert len(rew_b) == len(rew_n) == 2
    for coluna in ("param_bits", "param_tupla", "param_media"):       # mesma escolha na busca interna
        assert rew_b[coluna].tolist() == rew_n[coluna].tolist()
    for coluna in ("rmse", "mae", "r2"):
        assert rew_n[coluna].tolist() == pytest.approx(rew_b[coluna].tolist(), rel=1e-12)


def test_extensoes_da_rew_rodam_no_protocolo(tmp_path, ames_like_csv):
    csv, _ = ames_like_csv
    base = CONFIG.split("[modelos.rew]")[0]
    texto = base + """[modelos.rew_cal]
tipo = "rew_calibrada"
codificacao = "termometro_quantis"
bits = [8]
tupla = [8]
media = ["simples", "exponencial"]
calibracao = "isotonica"
importancia = [0.0, 2.0]

[modelos.rew_res]
tipo = "rew_residuo"
codificacao = "termometro_quantis"
bits = [8]
tupla = [8]
media = ["simples", "aritmetica"]
alphas = [1.0, 10.0]

[modelos.rew_boost]
tipo = "rew_boost"
codificacao = "termometro_quantis"
bits = [8]
tupla = [8]
media = ["simples"]
estagios = [1, 3]
eta = [0.5]
"""
    r = _rodar(tmp_path, csv, "extensoes", "--serial", texto=texto)
    assert sorted(r["modelo"].unique()) == ["media", "rew_boost", "rew_cal", "rew_res", "ridge"]
    assert r["rmse"].notna().all() and (r["rmse"] > 0).all()
    assert set(r.loc[r.modelo == "rew_boost", "param_estagios"]) <= {1.0, 3.0}
    assert set(r.loc[r.modelo == "rew_cal", "param_importancia"]) <= {0.0, 2.0}


def test_proximos_passos_rodam_no_protocolo(tmp_path, ames_like_csv):
    """Os modelos da rodada dos proximos passos (configs/proximos_passos.toml) numa base pequena."""
    csv, _ = ames_like_csv
    base = CONFIG.split("[modelos.media]")[0]
    comum = """codificacao = "termometro_quantis"
bits = [8]
tupla = [8]
media = ["simples", "exponencial"]
"""
    texto = (base + '[modelos.rew]\ntipo = "rew"\nbackend = "numpy"\n' + comum
             + '\n[modelos.p1]\ntipo = "rew"\nbackend = "numpy"\nimportancia = [0.0, 1.0, 2.0]\n' + comum
             + '\n[modelos.p2]\ntipo = "rew_comite"\nmembros = 3\n' + comum
             + '\n[modelos.p3]\ntipo = "rew_calibrada"\ncalibracao = "isotonica"\n' + comum
             + '\n[modelos.p4]\ntipo = "rew"\nbackend = "numpy"\nmin_one = [1]\n' + comum)
    r = _rodar(tmp_path, csv, "proximos", "--serial", texto=texto)
    assert sorted(r["modelo"].unique()) == ["p1", "p2", "p3", "p4", "rew"]
    assert r["rmse"].notna().all() and (r["rmse"] > 0).all()
    assert set(r.loc[r.modelo == "p1", "param_importancia"]) <= {0.0, 1.0, 2.0}
    assert set(r.loc[r.modelo == "p4", "param_min_one"]) == {1.0}
    assert "param_min_one" in r.columns and r.loc[r.modelo == "rew", "param_min_one"].isna().all()


def test_parkinsons_roda_de_ponta_a_ponta(tmp_path, monkeypatch):
    """O protocolo com o conjunto do Parkinson's (arquivo sintetico com as colunas da UCI)."""
    import hashlib

    from test_data import parkinsons_sintetico

    from wnn_ames import data as dados_mod
    caminho = tmp_path / "parkinsons_updrs.data"
    parkinsons_sintetico(caminho, n=80)
    monkeypatch.setattr(dados_mod, "PARKINSONS_SHA256", hashlib.sha256(caminho.read_bytes()).hexdigest())
    base = CONFIG.split("[modelos.media]")[0].replace(
        "[dados]\n", '[dados]\nconjunto = "parkinsons"\nalvo = "total_UPDRS"\n')
    base = "\n".join(linha for linha in base.splitlines() if not linha.startswith("remover_area_acima_de")) + "\n"
    rew = 'codificacao = "termometro_quantis"\nbits = [8]\ntupla = [8]\nmedia = ["simples", "exponencial"]\n'
    texto = (base + '[modelos.media]\ntipo = "media"\n\n[modelos.ridge]\ntipo = "ridge"\nalphas = [1.0]\n'
             + '\n[modelos.rew]\ntipo = "rew"\nbackend = "numpy"\n' + rew
             + '\n[modelos.p1_p3]\ntipo = "rew_calibrada"\ncalibracao = "isotonica"\nimportancia = [0.0, 2.0]\n' + rew)
    r = _rodar(tmp_path, caminho, "parkinsons", "--serial", texto=texto)
    assert sorted(r["modelo"].unique()) == ["media", "p1_p3", "rew", "ridge"]
    assert r["rmse"].notna().all() and r["mae_usd"].isna().all()           # alvo sem log: nada em "US$"
    resumo = pd.read_csv(tmp_path / "parkinsons" / "resumo.csv")
    assert "rmse" in resumo.columns and "rmse_log" not in resumo.columns    # colunas na escala do alvo
    media = r[r.modelo == "media"]
    assert (media["rmse"] > 5).all()                                        # UPDRS em pontos, nao em log
