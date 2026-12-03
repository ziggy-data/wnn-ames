# wnn-ames/tests/test_modelos.py
"""Especificacoes de modelos novas: GradientBoosting (baseline do artigo) e o backend numpy da ReW."""
import numpy as np
import pytest

from wnn_ames.data import load_ames
from wnn_ames.models import build_specs


def _ajustar(spec, d):
    (cand,) = spec.candidates(None)
    fitted = spec.fit(d.X, d.y, cand.fit_params, seed=0)
    return spec.predict(fitted, d.X, cand.predict_params[0])


def test_gradient_boosting_ajusta_e_prediz(ames_like_csv):
    csv, _ = ames_like_csv
    d = load_ames(csv, 4000)
    specs = build_specs({"gb": {"tipo": "gradient_boosting", "max_depth": [2], "n_estimators": [20],
                                "learning_rate": 0.1}}, d.numeric, d.categorical, "media_treino")
    p = _ajustar(specs["gb"], d)
    assert p.shape == d.y.shape and np.all(np.isfinite(p))
    with pytest.raises(ValueError, match="desconhecidas"):
        build_specs({"gb": {"tipo": "gradient_boosting", "max_depth": [2], "n_estimators": [20],
                            "learning_rate": 0.1, "loss": "huber"}}, d.numeric, d.categorical, "media_treino")


def test_rew_numpy_aceita_medias_novas_e_recusa_desconhecidas(ames_like_csv):
    csv, _ = ames_like_csv
    d = load_ames(csv, 4000)
    rew = {"tipo": "rew", "codificacao": "termometro_quantis", "bits": [8], "tupla": [8], "backend": "numpy"}
    specs = build_specs({"rew": {**rew, "media": ["mediana"]}}, d.numeric, d.categorical, "media_treino")
    assert np.all(np.isfinite(_ajustar(specs["rew"], d)))
    with pytest.raises(ValueError, match="medias desconhecidas"):
        build_specs({"rew": {**rew, "media": ["moda"]}}, d.numeric, d.categorical, "media_treino")
    with pytest.raises(ValueError, match="nao suportada"):              # a biblioteca recusa a mediana
        build_specs({"rew": {**rew, "media": ["mediana"], "backend": "wisardpkg"}},
                    d.numeric, d.categorical, "media_treino")
    with pytest.raises(ValueError, match="ClusReW da wisardpkg nao tem"):
        build_specs({"rew": {**rew, "media": ["mediana"]},
                     "crew": {"tipo": "crew", "herda_de": "rew", "limite": [2], "min_score": [0.0],
                              "threshold": [10]}}, d.numeric, d.categorical, "media_treino")
    with pytest.raises(ValueError, match="backend desconhecido"):
        build_specs({"rew": {**rew, "media": ["simples"], "backend": "cuda"}}, d.numeric, d.categorical,
                    "media_treino")


def test_min_one_vai_para_a_grade_e_para_a_rew_numpy(ames_like_csv):
    csv, _ = ames_like_csv
    d = load_ames(csv, 4000)
    rew = {"tipo": "rew", "codificacao": "termometro_quantis", "bits": [8], "tupla": [8],
           "media": ["simples"], "backend": "numpy"}
    spec = build_specs({"r": {**rew, "min_one": [1]}}, d.numeric, d.categorical, "media_treino")["r"]
    (cand,) = spec.candidates(None)
    assert cand.fit_params == {"bits": 8, "tupla": 8, "min_one": 1}
    fitted = spec.fit(d.X, d.y, cand.fit_params, seed=0)
    assert fitted.model.min_one == 1
    sem = build_specs({"r": rew}, d.numeric, d.categorical, "media_treino")["r"]
    assert sem.candidates(None)[0].fit_params == {"bits": 8, "tupla": 8}      # sem a chave: igual a referencia
    for ruim in ([-1], [9], [True], [1.0], []):
        with pytest.raises(ValueError, match="min_one"):
            build_specs({"r": {**rew, "min_one": ruim}}, d.numeric, d.categorical, "media_treino")
    with pytest.raises(ValueError, match="exige backend"):
        build_specs({"r": {**rew, "min_one": [1], "backend": "wisardpkg"}}, d.numeric, d.categorical,
                    "media_treino")
    with pytest.raises(ValueError, match="nao repassa minOne"):
        build_specs({"r": {**rew, "min_one": [1]},
                     "c": {"tipo": "crew", "herda_de": "r", "limite": [2], "min_score": [0.0], "threshold": [10]}},
                    d.numeric, d.categorical, "media_treino")


def test_comite_valida_membros(ames_like_csv):
    csv, _ = ames_like_csv
    d = load_ames(csv, 4000)
    base = {"tipo": "rew_comite", "codificacao": "termometro_quantis", "bits": [8], "tupla": [8],
            "media": ["simples", "exponencial"]}
    spec = build_specs({"c": {**base, "membros": 3}}, d.numeric, d.categorical, "media_treino")["c"]
    (cand,) = spec.candidates(None)
    assert [pp["media"] for pp in cand.predict_params] == ["simples", "exponencial"]
    fitted = spec.fit(d.X, d.y, cand.fit_params, seed=0)
    assert len(fitted.model.membros_) == 3
    for ruim in (1, 0, 2.5, True, "3"):
        with pytest.raises(ValueError, match="membros"):
            build_specs({"c": {**base, "membros": ruim}}, d.numeric, d.categorical, "media_treino")
    with pytest.raises(ValueError, match="faltando"):
        build_specs({"c": base}, d.numeric, d.categorical, "media_treino")
