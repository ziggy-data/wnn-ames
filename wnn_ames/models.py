# wnn-ames/wnn_ames/models.py
"""Especificacao dos modelos comparados e das grades de hiperparametros.

Cada modelo vira um `ModelSpec` com:
- candidates(context): lista de Candidate. `fit_params` exigem treino novo;
  `predict_params` sao variantes avaliadas a partir do MESMO treino (ex.: a
  funcao de media da ReW, trocada com setMeanFunc sem retreinar);
- fit / predict: pipeline completo (pre-processamento ajustado so no treino);
- describe: tamanho serializado e informacoes extras.

Todos os modelos recebem exatamente a mesma tabela de preditores.
"""
from __future__ import annotations

import itertools
import pickle
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .binarize import ENCODINGS, Binarizer
from .preprocess import AmesPreprocessor
from .extensoes import CALIBRACOES, SIGNED_MEANS, ReWBoost, ReWCalibrada, ReWComite, ReWResiduo
from .rew import NUMPY_MEANS, ReWNumpy
from .wnn import MEANS, UNSUPPORTED_MEANS, CReWRegressor, ReWRegressor

BACKENDS = ("wisardpkg", "numpy")   # numpy: wnn_ames/rew.py, mesmas predicoes da biblioteca + medias novas


@dataclass(frozen=True)
class Candidate:
    fit_params: dict[str, Any]
    predict_params: tuple[dict[str, Any], ...] = ({},)


class ModelSpec:
    kind = "base"                 # "baseline" ou "wnn"
    parent: str | None = None     # modelo de quem herda hiperparametros (fase 2)

    def __init__(self, name: str, numeric: list[str], categorical: list[str], opts: dict[str, Any]):
        self.name = name
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.opts = opts

    def candidates(self, context: dict[str, Any] | None) -> list[Candidate]:
        raise NotImplementedError

    def fit(self, X: pd.DataFrame, y: np.ndarray, fit_params: dict, seed: int):
        raise NotImplementedError

    def predict(self, fitted, X: pd.DataFrame, predict_params: dict) -> np.ndarray:
        return np.asarray(fitted.predict(X), dtype=float)

    def describe(self, fitted) -> dict[str, Any]:
        return {"tamanho_bytes": len(pickle.dumps(fitted, protocol=pickle.HIGHEST_PROTOCOL))}

    def _prep(self) -> AmesPreprocessor:
        return AmesPreprocessor(self.numeric, self.categorical)


def _check_keys(name: str, opts: dict, required: set[str], optional: set[str] = frozenset()) -> None:
    keys = set(opts) - {"tipo"}
    unknown = keys - required - set(optional)
    if unknown:
        raise ValueError(f"[modelos.{name}] chaves desconhecidas: {sorted(unknown)}")
    missing = required - keys
    if missing:
        raise ValueError(f"[modelos.{name}] chaves faltando: {sorted(missing)}")


def _grid(**listas) -> list[dict[str, Any]]:
    nomes = list(listas)
    for n, v in listas.items():
        if not isinstance(v, list) or not v:
            raise ValueError(f"grade '{n}' precisa ser lista nao vazia, veio {v!r}")
    return [dict(zip(nomes, combo, strict=True)) for combo in itertools.product(*listas.values())]


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
class MeanSpec(ModelSpec):
    kind = "baseline"

    def __init__(self, name, numeric, categorical, opts):
        super().__init__(name, numeric, categorical, opts)
        _check_keys(name, opts, set())

    def candidates(self, context):
        return [Candidate({})]

    def fit(self, X, y, fit_params, seed):
        return Pipeline([("prep", self._prep()), ("modelo", DummyRegressor(strategy="mean"))]).fit(X, y)


class RidgeSpec(ModelSpec):
    """Ridge com alpha escolhido por validacao cruzada leave-one-out eficiente (RidgeCV),
    so com os dados de treino do fold."""
    kind = "baseline"

    def __init__(self, name, numeric, categorical, opts):
        super().__init__(name, numeric, categorical, opts)
        _check_keys(name, opts, {"alphas"})
        self.alphas = [float(a) for a in opts["alphas"]]

    def candidates(self, context):
        return [Candidate({})]

    def fit(self, X, y, fit_params, seed):
        return Pipeline([("prep", self._prep()), ("modelo", RidgeCV(alphas=self.alphas))]).fit(X, y)

    def describe(self, fitted):
        d = super().describe(fitted)
        d["alpha_escolhido"] = float(fitted.named_steps["modelo"].alpha_)
        return d


class RandomForestSpec(ModelSpec):
    kind = "baseline"

    def __init__(self, name, numeric, categorical, opts):
        super().__init__(name, numeric, categorical, opts)
        _check_keys(name, opts, {"n_estimators", "max_features", "min_samples_leaf"})
        self.grid = _grid(max_features=opts["max_features"], min_samples_leaf=opts["min_samples_leaf"])

    def candidates(self, context):
        return [Candidate(g) for g in self.grid]

    def fit(self, X, y, fit_params, seed):
        rf = RandomForestRegressor(n_estimators=int(self.opts["n_estimators"]), n_jobs=1,
                                   random_state=seed, **fit_params)
        return Pipeline([("prep", self._prep()), ("modelo", rf)]).fit(X, y)


class XGBoostSpec(ModelSpec):
    kind = "baseline"

    def __init__(self, name, numeric, categorical, opts):
        super().__init__(name, numeric, categorical, opts)
        _check_keys(name, opts, {"max_depth", "n_estimators", "learning_rate", "subsample", "colsample_bytree"})
        self.grid = _grid(max_depth=opts["max_depth"], n_estimators=opts["n_estimators"])

    def candidates(self, context):
        return [Candidate(g) for g in self.grid]

    def fit(self, X, y, fit_params, seed):
        from xgboost import XGBRegressor  # import tardio: so quem usa paga o custo
        xgb = XGBRegressor(learning_rate=float(self.opts["learning_rate"]), subsample=float(self.opts["subsample"]),
                           colsample_bytree=float(self.opts["colsample_bytree"]), tree_method="hist",
                           n_jobs=1, random_state=seed, **fit_params)
        return Pipeline([("prep", self._prep()), ("modelo", xgb)]).fit(X, y)


class GradientBoostingSpec(ModelSpec):
    """GradientBoosting do scikit-learn: o 'GradientBoost' usado como baseline no artigo da ReW."""
    kind = "baseline"

    def __init__(self, name, numeric, categorical, opts):
        super().__init__(name, numeric, categorical, opts)
        _check_keys(name, opts, {"max_depth", "n_estimators", "learning_rate"}, {"subsample"})
        self.grid = _grid(max_depth=opts["max_depth"], n_estimators=opts["n_estimators"])

    def candidates(self, context):
        return [Candidate(g) for g in self.grid]

    def fit(self, X, y, fit_params, seed):
        gb = GradientBoostingRegressor(learning_rate=float(self.opts["learning_rate"]),
                                       subsample=float(self.opts.get("subsample", 1.0)),
                                       random_state=seed, **fit_params)
        return Pipeline([("prep", self._prep()), ("modelo", gb)]).fit(X, y)


class MLPSpec(ModelSpec):
    kind = "baseline"

    def __init__(self, name, numeric, categorical, opts):
        super().__init__(name, numeric, categorical, opts)
        _check_keys(name, opts, {"camadas", "alpha", "max_iter"})
        camadas = [tuple(int(n) for n in c) for c in opts["camadas"]]
        self.grid = _grid(hidden_layer_sizes=camadas, alpha=[float(a) for a in opts["alpha"]])

    def candidates(self, context):
        return [Candidate(g) for g in self.grid]

    def fit(self, X, y, fit_params, seed):
        mlp = MLPRegressor(early_stopping=True, max_iter=int(self.opts["max_iter"]), random_state=seed, **fit_params)
        # alvo padronizado: log(preco) ~ 12 atrapalha a inicializacao da rede
        modelo = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
        return Pipeline([("prep", self._prep()), ("modelo", modelo)]).fit(X, y)


# --------------------------------------------------------------------------- #
# Redes sem peso
# --------------------------------------------------------------------------- #
@dataclass
class FittedWNN:
    prep: AmesPreprocessor
    binarizer: Binarizer
    model: Any
    extras: dict = field(default_factory=dict)


def _check_means(name: str, medias: list[str], backend: str = "wisardpkg") -> list[str]:
    if backend == "numpy":
        desconhecidas = [m for m in medias if m not in NUMPY_MEANS]
        if desconhecidas:
            raise ValueError(f"[modelos.{name}] medias desconhecidas {desconhecidas}; use {list(NUMPY_MEANS)}")
        return list(medias)
    for m in medias:
        if m in UNSUPPORTED_MEANS:
            raise ValueError(f"[modelos.{name}] media '{m}' nao suportada: {UNSUPPORTED_MEANS[m]}")
        if m not in MEANS:
            raise ValueError(f"[modelos.{name}] media desconhecida '{m}'; use {sorted(MEANS)}")
    return list(medias)


class _WNNSpec(ModelSpec):
    kind = "wnn"

    def __init__(self, name, numeric, categorical, opts, no_vote: str):
        super().__init__(name, numeric, categorical, opts)
        self.no_vote = no_vote

    def _binarize_fit(self, X, encoding, bits, y=None, importancia: float = 0.0):
        prep = self._prep().fit(X)
        blocos = prep.transform_blocks(X)
        binz = Binarizer(encoding, bits, importancia=importancia).fit(blocos, y)
        return prep, binz, binz.transform(blocos)

    def predict(self, fitted: FittedWNN, X, predict_params):
        B = fitted.binarizer.transform(fitted.prep.transform_blocks(X))
        p = fitted.model.predict(B, mean=predict_params.get("media"))
        fitted.extras["sem_voto"] = fitted.model.last_no_vote_
        fitted.extras["n_predito"] = fitted.model.last_n_
        return p

    def describe(self, fitted: FittedWNN):
        auxiliares = len(pickle.dumps((fitted.prep, fitted.binarizer), protocol=pickle.HIGHEST_PROTOCOL))
        d = {"tamanho_bytes": fitted.model.size_bytes() + auxiliares,
             "memoria_biblioteca_bytes": fitted.model.memory_bytes()}
        d.update(fitted.model.describe())
        return d


def _check_min_one(name: str, valores, tuplas) -> list[int]:
    """minOne da ReW: a RAM ignora o endereco com menos de `min_one` bits 1 (1 = ignora so o endereco
    todo zero). Inteiros entre 0 e a menor tupla da grade."""
    if not isinstance(valores, list) or not valores:
        raise ValueError(f"[modelos.{name}] min_one precisa ser lista nao vazia de inteiros, veio {valores!r}")
    ruins = [v for v in valores if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= min(tuplas)]
    if ruins:
        raise ValueError(f"[modelos.{name}] min_one {ruins} invalido: use inteiros entre 0 e a menor tupla "
                         f"({min(tuplas)})")
    return [int(v) for v in valores]


class ReWSpec(_WNNSpec):
    def __init__(self, name, numeric, categorical, opts, no_vote):
        super().__init__(name, numeric, categorical, opts, no_vote)
        _check_keys(name, opts, {"codificacao", "bits", "tupla", "media"}, {"backend", "importancia", "min_one"})
        if opts["codificacao"] not in ENCODINGS:
            raise ValueError(f"[modelos.{name}] codificacao desconhecida; use {ENCODINGS}")
        self.backend = opts.get("backend", "wisardpkg")
        if self.backend not in BACKENDS:
            raise ValueError(f"[modelos.{name}] backend desconhecido '{self.backend}'; use {BACKENDS}")
        self.encoding = opts["codificacao"]
        # sem as chaves opcionais: grade e parametros identicos aos da referencia
        grade = {"bits": opts["bits"], "tupla": opts["tupla"]}
        if "importancia" in opts:     # bits por variavel ~ |Spearman|^gamma (gamma = 0: todas iguais)
            grade["importancia"] = [float(g) for g in opts["importancia"]]
        if "min_one" in opts:         # minOne da ReW (proximo passo 4 dos slides)
            if self.backend != "numpy":
                raise ValueError(f"[modelos.{name}] min_one exige backend = \"numpy\" (o ReWRegressor da "
                                 f"wisardpkg nao repassa minOne)")
            grade["min_one"] = _check_min_one(name, opts["min_one"], opts["tupla"])
        self.grid = _grid(**grade)
        self.means = _check_means(name, opts["media"], self.backend)

    def candidates(self, context):
        variantes = tuple({"media": m} for m in self.means)
        return [Candidate(g, variantes) for g in self.grid]

    def fit(self, X, y, fit_params, seed):
        prep, binz, B = self._binarize_fit(X, self.encoding, int(fit_params["bits"]), y,
                                           float(fit_params.get("importancia", 0.0)))
        extra = {"min_one": int(fit_params["min_one"])} if "min_one" in fit_params else {}
        classe = ReWNumpy if self.backend == "numpy" else ReWRegressor
        modelo = classe(int(fit_params["tupla"]), mean=self.means[0], seed=seed, no_vote=self.no_vote,
                        **extra).fit(B, y)
        return FittedWNN(prep, binz, modelo)


class CReWSpec(_WNNSpec):
    """ClusReW: herda codificacao, bits, tupla e media da ReW escolhida no MESMO fold
    externo (busca condicional) e busca so os parametros de agrupamento."""

    def __init__(self, name, numeric, categorical, opts, no_vote):
        super().__init__(name, numeric, categorical, opts, no_vote)
        _check_keys(name, opts, {"herda_de", "limite", "min_score", "threshold"})
        self.parent = opts["herda_de"]
        self.grid = _grid(limite=opts["limite"], min_score=opts["min_score"], threshold=opts["threshold"])

    def candidates(self, context):
        if not context or not {"codificacao", "bits", "tupla", "media"} <= set(context):
            raise ValueError(f"{self.name}: contexto herdado de '{self.parent}' incompleto: {context}")
        return [Candidate({**g, **context}) for g in self.grid]

    def fit(self, X, y, fit_params, seed):
        prep, binz, B = self._binarize_fit(X, fit_params["codificacao"], int(fit_params["bits"]), y,
                                           float(fit_params.get("importancia", 0.0)))
        modelo = CReWRegressor(int(fit_params["tupla"]), min_score=float(fit_params["min_score"]),
                               threshold=int(fit_params["threshold"]), limit=int(fit_params["limite"]),
                               mean=fit_params["media"], seed=seed, no_vote=self.no_vote).fit(B, y)
        return FittedWNN(prep, binz, modelo)


class _ExtensaoSpec(_WNNSpec):
    """Base das extensoes da ReW (extensoes.py): ReW em numpy, codificacao fixa, grade de bits, tupla e
    (opcional) importancia; medias como variantes de predicao quando a extensao permite."""
    chaves: set[str] = set()
    medias_com_sinal = False

    def __init__(self, name, numeric, categorical, opts, no_vote):
        super().__init__(name, numeric, categorical, opts, no_vote)
        _check_keys(name, opts, {"codificacao", "bits", "tupla", "media", *self.chaves}, {"importancia"})
        if opts["codificacao"] not in ENCODINGS:
            raise ValueError(f"[modelos.{name}] codificacao desconhecida; use {ENCODINGS}")
        self.encoding = opts["codificacao"]
        self.means = _check_means(name, opts["media"], "numpy")
        if self.medias_com_sinal:
            ruins = [m for m in self.means if m not in SIGNED_MEANS]
            if ruins:
                raise ValueError(f"[modelos.{name}] medias {ruins} nao servem para residuos; use {list(SIGNED_MEANS)}")
        self.importancias = [float(g) for g in opts.get("importancia", [0.0])]

    def _grade(self, **extra):
        return _grid(bits=self.opts["bits"], tupla=self.opts["tupla"], importancia=self.importancias, **extra)

    def _binarizar(self, X, y, fit_params):
        return self._binarize_fit(X, self.encoding, int(fit_params["bits"]), y, float(fit_params["importancia"]))


class ReWCalibradaSpec(_ExtensaoSpec):
    """ReW + calibracao (isotonica ou linear) nas predicoes leave-one-out do treino."""
    chaves = {"calibracao"}

    def __init__(self, name, numeric, categorical, opts, no_vote):
        super().__init__(name, numeric, categorical, opts, no_vote)
        if opts["calibracao"] not in CALIBRACOES:
            raise ValueError(f"[modelos.{name}] calibracao desconhecida; use {CALIBRACOES}")

    def candidates(self, context):
        return [Candidate(g, tuple({"media": m} for m in self.means)) for g in self._grade()]

    def fit(self, X, y, fit_params, seed):
        prep, binz, B = self._binarizar(X, y, fit_params)
        modelo = ReWCalibrada(int(fit_params["tupla"]), self.means, metodo=self.opts["calibracao"], seed=seed,
                              no_vote=self.no_vote).fit(B, y)
        return FittedWNN(prep, binz, modelo)


class ReWComiteSpec(_ExtensaoSpec):
    """Comite de `membros` ReWs com mapeamentos diferentes (media das predicoes); medias como variantes."""
    chaves = {"membros"}

    def __init__(self, name, numeric, categorical, opts, no_vote):
        super().__init__(name, numeric, categorical, opts, no_vote)
        m = opts["membros"]
        if isinstance(m, bool) or not isinstance(m, int) or m < 2:
            raise ValueError(f"[modelos.{name}] membros precisa ser inteiro >= 2 (1 membro e a ReW sozinha), "
                             f"veio {m!r}")

    def candidates(self, context):
        return [Candidate(g, tuple({"media": m} for m in self.means)) for g in self._grade()]

    def fit(self, X, y, fit_params, seed):
        prep, binz, B = self._binarizar(X, y, fit_params)
        modelo = ReWComite(int(fit_params["tupla"]), int(self.opts["membros"]), mean=self.means[0], seed=seed,
                           no_vote=self.no_vote).fit(B, y)
        return FittedWNN(prep, binz, modelo)


class ReWResiduoSpec(_ExtensaoSpec):
    """Ridge + lambda * ReW treinada nos residuos fora da amostra do Ridge."""
    chaves = {"alphas"}
    medias_com_sinal = True

    def candidates(self, context):
        return [Candidate(g, tuple({"media": m} for m in self.means)) for g in self._grade()]

    def fit(self, X, y, fit_params, seed):
        prep, binz, B = self._binarizar(X, y, fit_params)
        modelo = ReWResiduo(int(fit_params["tupla"]), self.means, self.opts["alphas"], seed=seed,
                            no_vote=self.no_vote).fit(prep.transform(X), B, y)
        return FittedWNN(prep, binz, modelo)

    def predict(self, fitted, X, predict_params):
        B = fitted.binarizer.transform(fitted.prep.transform_blocks(X))
        p = fitted.model.predict(fitted.prep.transform(X), B, mean=predict_params.get("media"))
        fitted.extras["sem_voto"] = fitted.model.last_no_vote_
        fitted.extras["n_predito"] = fitted.model.last_n_
        return p


class ReWBoostSpec(_ExtensaoSpec):
    """Boosting de ReWs; o numero de estagios e variante de predicao (um treino com o maximo)."""
    chaves = {"estagios", "eta"}
    medias_com_sinal = True

    def __init__(self, name, numeric, categorical, opts, no_vote):
        super().__init__(name, numeric, categorical, opts, no_vote)
        self.estagios = sorted(int(m) for m in opts["estagios"])
        if not self.estagios or self.estagios[0] < 1:
            raise ValueError(f"[modelos.{name}] estagios precisa ser lista de inteiros >= 1")

    def candidates(self, context):
        variantes = tuple({"estagios": m} for m in self.estagios)
        return [Candidate(g, variantes) for g in self._grade(eta=[float(e) for e in self.opts["eta"]],
                                                            media=self.means)]

    def fit(self, X, y, fit_params, seed):
        prep, binz, B = self._binarizar(X, y, fit_params)
        modelo = ReWBoost(int(fit_params["tupla"]), estagios=self.estagios[-1], eta=float(fit_params["eta"]),
                          mean=fit_params["media"], seed=seed, no_vote=self.no_vote).fit(B, y)
        return FittedWNN(prep, binz, modelo)

    def predict(self, fitted, X, predict_params):
        B = fitted.binarizer.transform(fitted.prep.transform_blocks(X))
        p = fitted.model.predict(B, estagios=predict_params.get("estagios"))
        fitted.extras["sem_voto"] = fitted.model.last_no_vote_
        fitted.extras["n_predito"] = fitted.model.last_n_
        return p


SPECS = {
    "media": MeanSpec,
    "ridge": RidgeSpec,
    "random_forest": RandomForestSpec,
    "xgboost": XGBoostSpec,
    "gradient_boosting": GradientBoostingSpec,
    "mlp": MLPSpec,
    "rew": ReWSpec,
    "crew": CReWSpec,
    "rew_calibrada": ReWCalibradaSpec,
    "rew_comite": ReWComiteSpec,
    "rew_residuo": ReWResiduoSpec,
    "rew_boost": ReWBoostSpec,
}


def build_specs(modelos: dict[str, dict], numeric: list[str], categorical: list[str],
                no_vote: str) -> dict[str, ModelSpec]:
    specs: dict[str, ModelSpec] = {}
    for nome, opts in modelos.items():
        tipo = opts.get("tipo")
        if tipo not in SPECS:
            raise ValueError(f"[modelos.{nome}] tipo desconhecido '{tipo}'; use {sorted(SPECS)}")
        cls = SPECS[tipo]
        if issubclass(cls, _WNNSpec):
            specs[nome] = cls(nome, numeric, categorical, opts, no_vote)
        else:
            specs[nome] = cls(nome, numeric, categorical, opts)
    for nome, spec in specs.items():
        if spec.parent is not None:
            pai = specs.get(spec.parent)
            if pai is None or not isinstance(pai, ReWSpec):
                raise ValueError(f"[modelos.{nome}] herda_de='{spec.parent}' precisa apontar para um modelo tipo 'rew'")
            sem_na_biblioteca = [m for m in pai.means if m not in MEANS]
            if sem_na_biblioteca:
                raise ValueError(f"[modelos.{nome}] herda de '{spec.parent}', que busca medias que a ClusReW da "
                                 f"wisardpkg nao tem: {sem_na_biblioteca}")
            if "min_one" in pai.opts:
                raise ValueError(f"[modelos.{nome}] herda de '{spec.parent}', que usa min_one; a ClusReW da "
                                 f"wisardpkg nao repassa minOne")
    return specs


def inherited_context(parent_spec: ModelSpec, parent_best: dict[str, Any]) -> dict[str, Any]:
    """Hiperparametros que a CReW herda da ReW escolhida no mesmo fold."""
    if not isinstance(parent_spec, ReWSpec):
        raise TypeError("so ReW pode ser pai de CReW")
    contexto = {"codificacao": parent_spec.encoding, "bits": int(parent_best["bits"]),
                "tupla": int(parent_best["tupla"]), "media": parent_best["media"]}
    if "importancia" in parent_best:
        contexto["importancia"] = float(parent_best["importancia"])
    return contexto
