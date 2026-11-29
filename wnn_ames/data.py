# wnn-ames/wnn_ames/data.py
"""Carga e limpeza do Ames Housing (De Cock, 2011).

Aceita tanto o arquivo completo do De Cock (AmesHousing.csv, 2930 linhas,
nomes como "Gr Liv Area") quanto o train.csv da competicao do Kaggle
(1460 linhas, nomes como "GrLivArea"): os nomes de coluna sao canonizados
para minusculas sem separadores ("grlivarea") antes de qualquer uso.

Todas as decisoes de limpeza ficam registradas em `AmesData.log`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLUMNS = ("order", "pid", "id")
TARGET = "saleprice"

# Codigo numerico que na verdade e categoria nominal (tipo de construcao).
NOMINAL_NUMERIC = ("mssubclass",)

# Escalas ordinais da documentacao do De Cock. NaN nessas colunas significa
# ausencia do item (sem porao, sem garagem, sem lareira...), que vira 0,
# abaixo do pior nivel da escala.
_QUALIDADE = {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
ORDINAL_MAPS: dict[str, tuple[dict[str, int], float | None]] = {
    # coluna: (mapa, valor para NaN; None = manter NaN e deixar o imputador tratar)
    "exterqual": (_QUALIDADE, 0),
    "extercond": (_QUALIDADE, 0),
    "bsmtqual": (_QUALIDADE, 0),
    "bsmtcond": (_QUALIDADE, 0),
    "heatingqc": (_QUALIDADE, 0),
    "kitchenqual": (_QUALIDADE, 0),
    "fireplacequ": (_QUALIDADE, 0),
    "garagequal": (_QUALIDADE, 0),
    "garagecond": (_QUALIDADE, 0),
    "poolqc": (_QUALIDADE, 0),
    "bsmtexposure": ({"No": 1, "Mn": 2, "Av": 3, "Gd": 4}, 0),
    "bsmtfintype1": ({"Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}, 0),
    "bsmtfintype2": ({"Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}, 0),
    "garagefinish": ({"Unf": 1, "RFn": 2, "Fin": 3}, 0),
    "functional": ({"Sal": 1, "Sev": 2, "Maj2": 3, "Maj1": 4, "Mod": 5, "Min2": 6, "Min1": 7, "Typ": 8}, None),
    "paveddrive": ({"N": 0, "P": 1, "Y": 2}, None),
    "lotshape": ({"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3}, None),
}

# Erro de digitacao conhecido no arquivo do De Cock: garagem "construida" em 2207
# numa casa de 2006 vendida em 2007.
GARAGE_YEAR_TYPO = (2207, 2007)


class DataError(ValueError):
    """Dado fora do esperado: o experimento para em vez de seguir com lixo."""


@dataclass
class AmesData:
    X: pd.DataFrame            # preditores (numericos + categoricos), nomes canonicos
    y: np.ndarray              # log(SalePrice)
    numeric: list[str]
    categorical: list[str]
    log: list[str] = field(default_factory=list)
    n_original: int = 0

    @property
    def n(self) -> int:
        return len(self.y)


def canonical(name: str) -> str:
    """'Year Remod/Add' -> 'yearremodadd'; 'YearRemodAdd' -> 'yearremodadd'."""
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


def _is_text(s: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(s)


def load_ames(caminho: str | Path, remover_area_acima_de: float | None = 4000) -> AmesData:
    caminho = Path(caminho)
    if not caminho.is_file():
        raise DataError(
            f"arquivo de dados nao encontrado: {caminho.resolve()}\n"
            "Baixe o CSV do Kaggle e coloque em data/ (veja data/LEIA-ME.md)."
        )
    df = pd.read_csv(caminho)
    log: list[str] = [f"arquivo: {caminho.name} ({len(df)} linhas, {df.shape[1]} colunas)"]
    n_original = len(df)

    # 1) nomes canonicos
    novos = [canonical(c) for c in df.columns]
    repetidos = sorted({c for c in novos if novos.count(c) > 1})
    if repetidos:
        raise DataError(f"colunas colidem depois de canonizar os nomes: {repetidos}")
    df.columns = novos
    if TARGET not in df.columns:
        raise DataError(f"coluna alvo 'SalePrice' nao encontrada. Colunas: {list(df.columns)[:15]}...")

    # 2) texto: tira espacos nas pontas ("WD " -> "WD"); string vazia vira NaN
    for c in df.columns:
        if _is_text(df[c]):
            s = df[c].astype("object")
            s = s.where(s.isna(), s.astype(str).str.strip())
            df[c] = s.replace("", np.nan)

    # 3) identificadores fora
    ids = [c for c in ID_COLUMNS if c in df.columns]
    df = df.drop(columns=ids)
    if ids:
        log.append(f"colunas de identificacao removidas: {ids}")

    # 4) outliers recomendados pelo De Cock (casas muito grandes / vendas atipicas)
    if remover_area_acima_de is not None:
        if "grlivarea" not in df.columns:
            raise DataError("remover_area_acima_de exige a coluna 'Gr Liv Area'")
        mask = df["grlivarea"] > remover_area_acima_de
        df = df.loc[~mask].reset_index(drop=True)
        log.append(f"removidas {int(mask.sum())} casas com area habitavel > {remover_area_acima_de:g} ft2 "
                   "(recomendacao do De Cock)")

    # 5) erro de digitacao conhecido no ano da garagem
    if {"garageyrblt", "yrsold"} <= set(df.columns):
        errado, certo = GARAGE_YEAR_TYPO
        mask = df["garageyrblt"] == errado
        if mask.any():
            df.loc[mask, "garageyrblt"] = certo
            log.append(f"garage_yr_blt {errado} -> {certo} em {int(mask.sum())} linha(s) (erro de digitacao conhecido)")
        futuro = df["garageyrblt"] > df["yrsold"] + 1
        if futuro.any():
            raise DataError(
                "ano da garagem posterior a venda em linhas nao previstas:\n"
                + df.loc[futuro, ["garageyrblt", "yrsold"]].to_string()
            )

    # 6) alvo
    preco = pd.to_numeric(df.pop(TARGET), errors="raise").to_numpy(dtype=float)
    if not np.all(np.isfinite(preco)) or np.any(preco <= 0):
        raise DataError("SalePrice precisa ser finito e positivo em todas as linhas")
    y = np.log(preco)
    log.append("alvo: log(SalePrice)")

    # 7) categorias codificadas como numero
    for c in NOMINAL_NUMERIC:
        if c in df.columns:
            s = df[c]
            df[c] = s.where(s.isna(), s.astype("Int64").astype(str)).astype("object")

    # 8) ordinais -> inteiros
    for c, (mapa, valor_nan) in ORDINAL_MAPS.items():
        if c not in df.columns:
            continue
        s = df[c]
        convertido = s.map(mapa)
        desconhecidos = sorted(set(s[s.notna() & convertido.isna()].astype(str)))
        if desconhecidos:
            raise DataError(f"coluna ordinal '{c}' com valores fora da escala: {desconhecidos}")
        if valor_nan is not None:
            convertido = convertido.fillna(valor_nan)
        df[c] = convertido.astype(float)
    log.append(f"{sum(c in df.columns for c in ORDINAL_MAPS)} colunas ordinais convertidas para escala numerica")

    # 9) tipos finais
    categorical = [c for c in df.columns if _is_text(df[c])]
    numeric = [c for c in df.columns if c not in categorical]
    for c in categorical:
        df[c] = df[c].astype("object")
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
        if df[c].isna().all():
            raise DataError(f"coluna numerica '{c}' sem nenhum valor")
    log.append(f"preditores: {len(numeric)} numericos/ordinais + {len(categorical)} categoricos")
    log.append(f"amostras finais: {len(df)}")

    return AmesData(X=df, y=y, numeric=numeric, categorical=categorical, log=log, n_original=n_original)
