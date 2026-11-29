# wnn-ames/tests/test_config.py
from pathlib import Path

import pytest

from wnn_ames.config import ConfigError, load_config

RAIZ = Path(__file__).resolve().parents[1]


def _variante(tmp_path, de, para):
    texto = (RAIZ / "configs" / "experimento.toml").read_text(encoding="utf-8")
    assert de in texto
    caminho = tmp_path / "c.toml"
    caminho.write_text(texto.replace(de, para), encoding="utf-8")
    return load_config(caminho)


def test_hash_por_modelo_isola_as_mudancas(tmp_path):
    base = load_config(RAIZ / "configs" / "experimento.toml")
    nova = _variante(tmp_path, "tupla = [24, 32, 40, 48]", "tupla = [24, 32]")   # grade da ReW quantis
    assert nova.model_hash("ridge") == base.model_hash("ridge")
    assert nova.model_hash("rew_termo_linear") == base.model_hash("rew_termo_linear")
    assert nova.model_hash("rew_termo_quantis") != base.model_hash("rew_termo_quantis")
    assert nova.model_hash("crew_termo_quantis") != base.model_hash("crew_termo_quantis")   # herda da ReW


def test_execucao_nao_entra_no_hash(tmp_path):
    base = load_config(RAIZ / "configs" / "experimento.toml")
    nova = _variante(tmp_path, "workers = 4 ", "workers = 9 ")
    assert all(nova.model_hash(m) == base.model_hash(m) for m in base.modelos)


def test_chave_desconhecida_e_tipo_errado_falham(tmp_path):
    with pytest.raises(ConfigError, match="desconhecidas"):
        _variante(tmp_path, "folds_internos = 3", "folds_internos = 3\nfold_interno = 3")
    with pytest.raises(ConfigError, match="deveria ser"):
        _variante(tmp_path, "repeticoes = 10", 'repeticoes = "10"')
