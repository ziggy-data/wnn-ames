# wnn-ames/tests/conftest.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def ames_like_csv(tmp_path):
    """CSV pequeno com os nomes de coluna do arquivo do De Cock."""
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({
        "Order": np.arange(1, n + 1),
        "PID": rng.integers(10**8, 10**9, n),
        "MS SubClass": rng.choice([20, 60, 120], n),
        "Gr Liv Area": rng.integers(800, 3000, n),
        "Lot Frontage": np.where(rng.random(n) < 0.2, np.nan, rng.integers(40, 120, n)),
        "Garage Yr Blt": rng.integers(1950, 2006, n).astype(float),
        "Yr Sold": rng.integers(2006, 2011, n),
        "Exter Qual": rng.choice(["TA", "Gd", "Ex", "Fa"], n),
        "Bsmt Qual": rng.choice(["TA", "Gd", None], n),
        "Sale Type": rng.choice(["WD ", "New", "COD"], n),
        "Neighborhood": rng.choice(["NAmes", "CollgCr", "OldTown"], n),
        "SalePrice": rng.integers(80_000, 400_000, n),
    })
    df.loc[0, "Gr Liv Area"] = 4500          # outlier a remover
    df.loc[1, "Garage Yr Blt"] = 2207        # erro de digitacao conhecido
    df.loc[1, "Yr Sold"] = 2007
    caminho = tmp_path / "AmesHousing.csv"
    df.to_csv(caminho, index=False)
    return caminho, df
