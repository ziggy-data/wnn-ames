# wnn-ames/tests/test_run.py
import json
from pathlib import Path

from wnn_ames import run
from wnn_ames.analysis import flatten
from wnn_ames.config import load_config

RAIZ = Path(__file__).resolve().parents[1]


def test_registro_devolvido_e_igual_ao_gravado(tmp_path):
    # tupla nos parametros (como o hidden_layer_sizes do MLP) vira lista no JSONL
    cfg = load_config(RAIZ / "configs" / "rapido.toml")
    res = {"modelo": "mlp", "rep": 0, "fold": 0, "params": {"hidden_layer_sizes": (64,), "alpha": 1.0},
           "info": {}, "_pred": {"idx": [1], "y": [12.0], "pred": [12.1]}}
    devolvido = run._record(res, tmp_path, cfg, "hash-dos-dados")
    gravado = json.loads((tmp_path / "resultados" / "mlp.jsonl").read_text(encoding="utf-8"))
    assert devolvido == gravado
    # o resultados.csv sai igual numa execucao nova e numa retomada
    assert flatten([devolvido]).equals(flatten([gravado]))
