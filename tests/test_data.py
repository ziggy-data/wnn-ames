# wnn-ames/tests/test_data.py
import hashlib

import numpy as np
import pandas as pd
import pytest

from wnn_ames import data as dados_mod
from wnn_ames.config import DataConfig
from wnn_ames.data import (PARKINSONS_COLUNAS, PARKINSONS_VOZ, DataError, canonical, load_ames, load_dataset,
                           load_parkinsons)


def test_canonical_aceita_os_dois_esquemas_de_nome():
    assert canonical("Year Remod/Add") == canonical("YearRemodAdd") == "yearremodadd"
    assert canonical("BsmtFin SF 1") == canonical("BsmtFinSF1") == "bsmtfinsf1"
    assert canonical("3Ssn Porch") == canonical("3SsnPorch") == "3ssnporch"
    assert canonical("SalePrice") == "saleprice"


def test_limpeza_documentada(ames_like_csv):
    caminho, bruto = ames_like_csv
    d = load_ames(caminho, remover_area_acima_de=4000)
    assert d.n == len(bruto) - 1                      # outlier fora
    assert "order" not in d.X.columns and "pid" not in d.X.columns
    assert d.X["garageyrblt"].max() <= 2010           # 2207 corrigido
    assert np.allclose(d.y, np.log(bruto["SalePrice"].iloc[1:].to_numpy()))
    assert "mssubclass" in d.categorical              # codigo numerico tratado como categoria
    assert set(d.X["saletype"].dropna()) == {"WD", "New", "COD"}   # espacos removidos
    assert d.X["exterqual"].dtype == float and set(d.X["exterqual"]) <= {2.0, 3.0, 4.0, 5.0}
    assert (d.X["bsmtqual"] == 0).any()               # NaN = sem porao -> 0
    assert any("2207" in linha for linha in d.log)


def test_esquema_da_competicao_kaggle(tmp_path, ames_like_csv):
    _, bruto = ames_like_csv
    comp = bruto.drop(columns=["Order", "PID"]).rename(columns=lambda c: c.replace(" ", ""))
    comp.insert(0, "Id", np.arange(len(comp)))
    caminho = tmp_path / "train.csv"
    comp.to_csv(caminho, index=False)
    d = load_ames(caminho)
    d_ref = load_ames(ames_like_csv[0])
    assert list(d.X.columns) == list(d_ref.X.columns)
    assert np.allclose(d.y, d_ref.y)


def test_valor_ordinal_desconhecido_falha(tmp_path, ames_like_csv):
    _, bruto = ames_like_csv
    bruto = bruto.copy()
    bruto.loc[5, "Exter Qual"] = "Otimo"
    caminho = tmp_path / "ruim.csv"
    bruto.to_csv(caminho, index=False)
    with pytest.raises(DataError, match="fora da escala"):
        load_ames(caminho)


def test_ano_de_garagem_impossivel_falha(tmp_path, ames_like_csv):
    _, bruto = ames_like_csv
    bruto = bruto.copy()
    bruto.loc[7, "Garage Yr Blt"] = 2050
    caminho = tmp_path / "ruim.csv"
    bruto.to_csv(caminho, index=False)
    with pytest.raises(DataError, match="garagem"):
        load_ames(caminho)


def test_arquivo_inexistente_falha_com_instrucao(tmp_path):
    with pytest.raises(DataError, match="LEIA-ME"):
        load_ames(tmp_path / "nao_existe.csv")


def parkinsons_sintetico(caminho, n=60, seed=0):
    """Arquivo com as colunas do parkinsons_updrs.data da UCI e valores sorteados."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.random(n) for c in PARKINSONS_COLUNAS})
    df["subject#"] = rng.integers(1, 6, n)
    df["total_UPDRS"] = 10 + 40 * rng.random(n)
    df["motor_UPDRS"] = 5 + 30 * rng.random(n)
    df.to_csv(caminho, index=False)
    return df


def test_parkinsons_le_as_medidas_de_voz_e_o_alvo_sem_log(tmp_path):
    caminho = tmp_path / "parkinsons_updrs.data"
    bruto = parkinsons_sintetico(caminho)
    d = load_parkinsons(caminho, "total_UPDRS", conferir_hash=False)
    assert len(d.numeric) == 16 and d.categorical == [] and not d.alvo_log
    assert d.numeric == [canonical(c) for c in PARKINSONS_VOZ]
    assert "jitterabs" in d.numeric and "shimmerdb" in d.numeric          # nomes canonicos distintos
    np.testing.assert_allclose(d.y, bruto["total_UPDRS"])                  # pontos da escala, sem log
    assert not {"subjectnum", "age", "sex", "testtime", "motorupdrs"} & set(d.X.columns)
    m = load_parkinsons(caminho, "motor_UPDRS", conferir_hash=False)
    np.testing.assert_allclose(m.y, bruto["motor_UPDRS"])
    with pytest.raises(DataError, match="alvo do parkinsons"):
        load_parkinsons(caminho, "UPDRS", conferir_hash=False)


def test_parkinsons_para_com_arquivo_diferente(tmp_path, monkeypatch):
    caminho = tmp_path / "parkinsons_updrs.data"
    bruto = parkinsons_sintetico(caminho)
    with pytest.raises(DataError, match="nao e o arquivo oficial"):
        load_parkinsons(caminho)                                           # hash do arquivo real
    monkeypatch.setattr(dados_mod, "PARKINSONS_SHA256", hashlib.sha256(caminho.read_bytes()).hexdigest())
    assert load_parkinsons(caminho).n == len(bruto)
    bruto.drop(columns=["PPE"]).to_csv(caminho, index=False)
    with pytest.raises(DataError, match="colunas diferentes"):
        load_parkinsons(caminho, conferir_hash=False)
    com_nan = bruto.copy()
    com_nan.loc[3, "HNR"] = np.nan
    com_nan.to_csv(caminho, index=False)
    with pytest.raises(DataError, match="faltantes"):
        load_parkinsons(caminho, conferir_hash=False)
    with pytest.raises(DataError, match="nao encontrado"):
        load_parkinsons(tmp_path / "nao_existe.data")


def test_load_dataset_escolhe_pelo_conjunto(tmp_path, ames_like_csv, monkeypatch):
    caminho = tmp_path / "parkinsons_updrs.data"
    parkinsons_sintetico(caminho)
    monkeypatch.setattr(dados_mod, "PARKINSONS_SHA256", hashlib.sha256(caminho.read_bytes()).hexdigest())
    p = load_dataset(caminho, DataConfig(str(caminho), None, "parkinsons", "total_UPDRS"))
    assert not p.alvo_log and len(p.numeric) == 16
    a = load_dataset(ames_like_csv[0], DataConfig(str(ames_like_csv[0]), 4000))
    assert a.alvo_log and a.categorical
