# wnn-ames/wnn_ames/data.py
"""Carga e limpeza do Ames Housing (De Cock, 2011) e, para confirmar resultados fora do Ames, do
Parkinson's Telemonitoring (UCI; Tsanas et al., 2010): `load_dataset` escolhe pelo [dados] da
configuracao.

Aceita tanto o arquivo completo do De Cock (AmesHousing.csv, 2930 linhas,
nomes como "Gr Liv Area") quanto o train.csv da competicao do Kaggle
(1460 linhas, nomes como "GrLivArea"): os nomes de coluna sao canonizados
para minusculas sem separadores ("grlivarea") antes de qualquer uso.

Todas as decisoes de limpeza ficam registradas em `AmesData.log`.
"""
from __future__ import annotations

import hashlib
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
    """Preditores e alvo de um conjunto (o nome ficou do Ames, o primeiro e principal)."""
    X: pd.DataFrame            # preditores (numericos + categoricos), nomes canonicos
    y: np.ndarray              # Ames: log(SalePrice); Parkinson's: pontos do UPDRS
    numeric: list[str]
    categorical: list[str]
    log: list[str] = field(default_factory=list)
    n_original: int = 0
    alvo_log: bool = True      # True: metricas tambem na escala original (exp), como US$ no Ames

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


# --------------------------------------------------------------------------- #
# Parkinson's Telemonitoring (UCI, id 189): 5875 gravacoes de voz de 42 pacientes
# --------------------------------------------------------------------------- #
# sha256 de parkinsons_updrs.data dentro do zip oficial da UCI (baixado em 08/12/2026)
PARKINSONS_SHA256 = "f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39"
PARKINSONS_COLUNAS = (
    "subject#", "age", "sex", "test_time", "motor_UPDRS", "total_UPDRS",
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
    "NHR", "HNR", "RPDE", "DFA", "PPE",
)
# as 16 medidas de voz: o objetivo declarado do conjunto e prever o UPDRS so a partir delas
PARKINSONS_VOZ = PARKINSONS_COLUNAS[6:]


def load_parkinsons(caminho: str | Path, alvo: str = "total_UPDRS", conferir_hash: bool = True) -> AmesData:
    """Le o parkinsons_updrs.data da UCI. Preditores: as 16 medidas de voz (paciente, idade, sexo,
    tempo no estudo e o outro UPDRS ficam de fora). Alvo em pontos da escala, sem log."""
    caminho = Path(caminho)
    if not caminho.is_file():
        raise DataError(f"arquivo de dados nao encontrado: {caminho.resolve()}\n"
                        "Baixe o zip da UCI e extraia parkinsons_updrs.data em data/ (veja data/LEIA-ME.md).")
    if alvo not in ("total_UPDRS", "motor_UPDRS"):
        raise DataError(f"alvo do parkinsons precisa ser total_UPDRS ou motor_UPDRS, veio {alvo!r}")
    if conferir_hash:
        h = hashlib.sha256(caminho.read_bytes()).hexdigest()
        if h != PARKINSONS_SHA256:
            raise DataError(f"{caminho.name} nao e o arquivo oficial da UCI (sha256 {h[:16]}..., esperado "
                            f"{PARKINSONS_SHA256[:16]}...); veja data/LEIA-ME.md")
    df = pd.read_csv(caminho)
    if tuple(df.columns) != PARKINSONS_COLUNAS:
        raise DataError(f"colunas diferentes das do arquivo da UCI: {list(df.columns)}")
    if df.isna().any().any():
        raise DataError("o arquivo da UCI nao tem faltantes; este tem")
    n_original = len(df)
    y = pd.to_numeric(df[alvo], errors="raise").to_numpy(dtype=float)
    if not np.all(np.isfinite(y)):
        raise DataError(f"{alvo} precisa ser finito em todas as linhas")
    X = df[list(PARKINSONS_VOZ)].astype(float)
    X.columns = [canonical(c) for c in X.columns]
    if X.columns.duplicated().any():
        raise DataError(f"medidas de voz colidem depois de canonizar os nomes: {list(X.columns)}")
    log = [f"arquivo: {caminho.name} ({n_original} gravacoes, {df['subject#'].nunique()} pacientes)",
           f"alvo: {alvo} em pontos da escala (sem log)",
           "preditores: as 16 medidas de voz; paciente, idade, sexo, tempo no estudo e o outro UPDRS fora",
           f"amostras finais: {len(X)}"]
    return AmesData(X=X, y=y, numeric=list(X.columns), categorical=[], log=log, n_original=n_original,
                    alvo_log=False)


def load_dataset(caminho: str | Path, dados) -> AmesData:
    """Carrega o conjunto do [dados] da configuracao (`config.DataConfig`)."""
    if dados.conjunto == "ames":
        return load_ames(caminho, dados.remover_area_acima_de)
    if dados.conjunto == "parkinsons":
        return load_parkinsons(caminho, dados.alvo)
    raise DataError(f"conjunto desconhecido: {dados.conjunto!r}")

