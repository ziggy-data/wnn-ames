# wnn-ames/tests/test_data.py
import numpy as np
import pytest

from wnn_ames.data import DataError, canonical, load_ames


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
