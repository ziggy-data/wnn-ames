# wnn-ames/tests/test_execucao.py
"""Execucao ponta a ponta numa base pequena: em paralelo ela termina (sem travar)
e da exatamente os mesmos numeros da execucao serial."""
import pandas as pd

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


def _rodar(tmp_path, csv, nome, *extra):
    config = tmp_path / "config.toml"
    config.write_text(CONFIG, encoding="utf-8")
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
