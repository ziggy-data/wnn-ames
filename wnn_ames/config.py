# wnn-ames/wnn_ames/config.py
"""Leitura e validacao do arquivo de configuracao (TOML).

Fail-fast: chave desconhecida, chave faltando ou tipo errado interrompem a
execucao antes de qualquer treino.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Erro de configuracao detectado antes do experimento comecar."""


CONJUNTOS = ("ames", "parkinsons")
ALVOS_PARKINSONS = ("total_UPDRS", "motor_UPDRS")


@dataclass(frozen=True)
class DataConfig:
    caminho: str
    remover_area_acima_de: float | None
    conjunto: str = "ames"          # "ames" (alvo log(SalePrice)) ou "parkinsons" (alvo em pontos do UPDRS)
    alvo: str | None = None         # so no parkinsons: total_UPDRS ou motor_UPDRS


@dataclass(frozen=True)
class ProtocolConfig:
    folds: int
    repeticoes: int
    folds_internos: int
    semente: int


@dataclass(frozen=True)
class RunConfig:
    workers: int
    tarefas_por_processo: int
    saida: str
    workers_crew: int | None = None   # processos na fase da CReW (vaza memoria); padrao = workers


@dataclass(frozen=True)
class WNNConfig:
    sem_voto: str  # "media_treino" ou "erro"


@dataclass(frozen=True)
class Config:
    dados: DataConfig
    protocolo: ProtocolConfig
    execucao: RunConfig
    wnn: WNNConfig
    modelos: dict[str, dict[str, Any]]
    origem: str
    bruto: dict[str, Any]

    def model_hash(self, modelo: str) -> str:
        """Hash de tudo o que define os resultados de UM modelo: dados, protocolo, [wnn],
        a secao do modelo e, se ele herda de outro, a secao do pai.

        [execucao] fica de fora (numero de processos nao muda nenhum numero) e as secoes
        dos outros modelos tambem: mudar a grade da ReW nao invalida os baselines.
        """
        if modelo not in self.modelos:
            raise ConfigError(f"modelo '{modelo}' nao esta na configuracao")
        secoes = {"dados": self.bruto["dados"], "protocolo": self.bruto["protocolo"],
                  "wnn": self.bruto["wnn"], "modelo": self.modelos[modelo]}
        pai = self.modelos[modelo].get("herda_de")
        if pai is not None:
            if pai not in self.modelos:
                raise ConfigError(f"[modelos.{modelo}] herda_de='{pai}' nao existe")
            secoes["pai"] = self.modelos[pai]
        texto = json.dumps(secoes, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(texto.encode("ascii")).hexdigest()[:16]


_SECOES = {"dados", "protocolo", "execucao", "wnn", "modelos"}


def _exigir(secao: str, d: dict[str, Any], chaves: dict[str, tuple[type, ...]],
            opcionais: dict[str, tuple[type, ...]] | None = None) -> None:
    opcionais = opcionais or {}
    desconhecidas = set(d) - set(chaves) - set(opcionais)
    if desconhecidas:
        raise ConfigError(f"[{secao}] chaves desconhecidas: {sorted(desconhecidas)}")
    faltando = set(chaves) - set(d)
    if faltando:
        raise ConfigError(f"[{secao}] chaves faltando: {sorted(faltando)}")
    for nome, tipos in {**chaves, **opcionais}.items():
        if nome in d and not isinstance(d[nome], tipos):
            raise ConfigError(f"[{secao}] '{nome}' deveria ser {tipos}, veio {type(d[nome]).__name__}")
        # bool e subclasse de int em Python: nao aceitar True onde se espera numero
        if nome in d and isinstance(d[nome], bool) and bool not in tipos:
            raise ConfigError(f"[{secao}] '{nome}' nao pode ser booleano")


def load_config(caminho: str | Path) -> Config:
    caminho = Path(caminho)
    if not caminho.is_file():
        raise ConfigError(f"arquivo de configuracao nao encontrado: {caminho}")
    with caminho.open("rb") as f:
        bruto = tomllib.load(f)

    desconhecidas = set(bruto) - _SECOES
    if desconhecidas:
        raise ConfigError(f"secoes desconhecidas: {sorted(desconhecidas)}")
    faltando = _SECOES - set(bruto)
    if faltando:
        raise ConfigError(f"secoes faltando: {sorted(faltando)}")

    d = bruto["dados"]
    _exigir("dados", d, {"caminho": (str,)},
            {"remover_area_acima_de": (int, float), "conjunto": (str,), "alvo": (str,)})
    conjunto = d.get("conjunto", "ames")
    if conjunto not in CONJUNTOS:
        raise ConfigError(f"[dados] conjunto desconhecido '{conjunto}'; use {CONJUNTOS}")
    if conjunto == "ames" and "alvo" in d:
        raise ConfigError("[dados] 'alvo' so vale para o parkinsons; no ames o alvo e sempre log(SalePrice)")
    if conjunto == "parkinsons":
        if d.get("alvo") not in ALVOS_PARKINSONS:
            raise ConfigError(f"[dados] o parkinsons exige alvo em {ALVOS_PARKINSONS}, veio {d.get('alvo')!r}")
        if "remover_area_acima_de" in d:
            raise ConfigError("[dados] remover_area_acima_de so vale para o ames")
    dados = DataConfig(caminho=d["caminho"], remover_area_acima_de=d.get("remover_area_acima_de"),
                       conjunto=conjunto, alvo=d.get("alvo"))

    p = bruto["protocolo"]
    _exigir("protocolo", p, {"folds": (int,), "repeticoes": (int,), "folds_internos": (int,), "semente": (int,)})
    if p["folds"] < 2 or p["folds_internos"] < 2:
        raise ConfigError("[protocolo] folds e folds_internos precisam ser >= 2")
    if p["repeticoes"] < 1:
        raise ConfigError("[protocolo] repeticoes precisa ser >= 1")
    protocolo = ProtocolConfig(**p)

    e = bruto["execucao"]
    _exigir("execucao", e, {"workers": (int,), "tarefas_por_processo": (int,), "saida": (str,)},
            {"workers_crew": (int,)})
    if e["workers"] < 1 or e["tarefas_por_processo"] < 1 or e.get("workers_crew", 1) < 1:
        raise ConfigError("[execucao] workers, workers_crew e tarefas_por_processo precisam ser >= 1")
    execucao = RunConfig(**e)

    w = bruto["wnn"]
    _exigir("wnn", w, {"sem_voto": (str,)})
    if w["sem_voto"] not in ("media_treino", "erro"):
        raise ConfigError("[wnn] sem_voto precisa ser 'media_treino' ou 'erro'")
    wnn = WNNConfig(**w)

    modelos = bruto["modelos"]
    if not isinstance(modelos, dict) or not modelos:
        raise ConfigError("[modelos] precisa ter pelo menos um modelo")
    for nome, m in modelos.items():
        if not isinstance(m, dict) or "tipo" not in m:
            raise ConfigError(f"[modelos.{nome}] precisa ter a chave 'tipo'")

    return Config(dados=dados, protocolo=protocolo, execucao=execucao, wnn=wnn,
                  modelos=modelos, origem=str(caminho), bruto=bruto)
