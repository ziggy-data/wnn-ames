# wnn-ames/wnn_ames/protocol.py
"""Protocolo de avaliacao: validacao cruzada repetida com busca interna.

- Externo: `repeticoes` x KFold(`folds`), particoes IDENTICAS para todos os
  modelos (comparacao pareada).
- Interno: em cada fold externo, KFold(`folds_internos`) so no treino externo
  escolhe os hiperparametros pelo menor RMSE medio; depois o modelo e
  retreinado no treino externo inteiro e avaliado uma unica vez no teste.

Sementes derivadas de (semente, repeticao, fold, etapa) com SeedSequence:
cada numero do experimento e reprodutivel.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .models import ModelSpec

ETAPA_INTERNA = 1
ETAPA_REFIT = 999


@dataclass(frozen=True)
class Split:
    rep: int
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray


def derive_seed(*partes: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in partes]).generate_state(1)[0])


def make_splits(n: int, folds: int, repeticoes: int, semente: int) -> list[Split]:
    splits = []
    for rep in range(repeticoes):
        kf = KFold(n_splits=folds, shuffle=True, random_state=derive_seed(semente, rep))
        for fold, (tr, te) in enumerate(kf.split(np.arange(n))):
            splits.append(Split(rep, fold, tr, te))
    return splits


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


# metricas na escala original (exp do alvo): so fazem sentido com alvo em log
METRICAS_ESCALA_ORIGINAL = ("mae_usd", "rmse_usd", "vies_usd", "medae_usd", "msle", "mape")


def metrics(y_log: np.ndarray, p_log: np.ndarray, alvo_log: bool = True) -> dict[str, float]:
    """Metricas em log(preco) e em US$. Alem de RMSE, MAE e R2, as que a tese do artigo da ReW pede:
    erro medio (vies: > 0 superestima), mediana do erro absoluto e MSLE (sobre o preco, com log1p);
    e o erro percentual absoluto medio (MAPE), comum em precos de imoveis. Com alvo_log=False (alvo
    ja na escala original, como o UPDRS), as metricas da escala original saem NaN."""
    e = y_log - p_log
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((y_log - y_log.mean()) ** 2))
    if not alvo_log:
        return {"rmse": math.sqrt(ss_res / len(e)), "mae": float(np.mean(np.abs(e))), "r2": 1.0 - ss_res / ss_tot,
                "vies": float(np.mean(p_log - y_log)), "medae": float(np.median(np.abs(e))),
                **{k: float("nan") for k in METRICAS_ESCALA_ORIGINAL}}
    preco, preco_p = np.exp(y_log), np.exp(p_log)
    return {
        "rmse": math.sqrt(ss_res / len(e)),
        "mae": float(np.mean(np.abs(e))),
        "r2": 1.0 - ss_res / ss_tot,
        "mae_usd": float(np.mean(np.abs(preco - preco_p))),
        "rmse_usd": float(np.sqrt(np.mean((preco - preco_p) ** 2))),
        "vies": float(np.mean(p_log - y_log)),
        "vies_usd": float(np.mean(preco_p - preco)),
        "medae": float(np.median(np.abs(e))),
        "medae_usd": float(np.median(np.abs(preco - preco_p))),
        "msle": float(np.mean((np.log1p(preco) - np.log1p(preco_p)) ** 2)),
        "mape": float(np.mean(np.abs(preco - preco_p) / preco)),
    }


def _key(fit_params: dict, predict_params: dict) -> str:
    return json.dumps({**fit_params, **predict_params}, sort_keys=True, default=str)


def run_task(spec: ModelSpec, X: pd.DataFrame, y: np.ndarray, split: Split, folds_internos: int,
             semente: int, context: dict[str, Any] | None = None, alvo_log: bool = True) -> dict[str, Any]:
    tr, te = split.train_idx, split.test_idx
    Xtr, ytr = X.iloc[tr], y[tr]
    cands = spec.candidates(context)
    n_variantes = sum(len(c.predict_params) for c in cands)

    # ---- busca interna --------------------------------------------------
    t0 = time.perf_counter()
    busca: list[dict[str, Any]] = []
    sem_voto_busca = 0
    n_pred_busca = 0
    if n_variantes == 1:
        best_fit, best_pred = cands[0].fit_params, cands[0].predict_params[0]
    else:
        kf = KFold(n_splits=folds_internos, shuffle=True,
                   random_state=derive_seed(semente, split.rep, split.fold, ETAPA_INTERNA))
        scores: dict[str, tuple[dict, dict, list[float]]] = {}
        for i, (a, b) in enumerate(kf.split(np.arange(len(tr)))):
            seed_i = derive_seed(semente, split.rep, split.fold, ETAPA_INTERNA, i)
            for c in cands:
                fitted = spec.fit(Xtr.iloc[a], ytr[a], c.fit_params, seed_i)
                for pp in c.predict_params:
                    pred = spec.predict(fitted, Xtr.iloc[b], pp)
                    scores.setdefault(_key(c.fit_params, pp), (c.fit_params, pp, []))[2].append(rmse(ytr[b], pred))
                    extras = getattr(fitted, "extras", {})
                    sem_voto_busca += int(extras.get("sem_voto", 0))
                    n_pred_busca += int(extras.get("n_predito", 0))
                del fitted
        ordem = sorted(scores.values(), key=lambda v: (float(np.mean(v[2])), _key(v[0], v[1])))
        best_fit, best_pred = ordem[0][0], ordem[0][1]
        busca = [{"params": {**fp, **pp}, "rmse_interno": float(np.mean(s)), "rmse_interno_dp": float(np.std(s))}
                 for fp, pp, s in ordem]
    t_busca = time.perf_counter() - t0

    # ---- retreino no treino externo e avaliacao no teste ------------------
    seed_r = derive_seed(semente, split.rep, split.fold, ETAPA_REFIT)
    t1 = time.perf_counter()
    fitted = spec.fit(Xtr, ytr, best_fit, seed_r)
    t_treino = time.perf_counter() - t1
    t2 = time.perf_counter()
    pred = spec.predict(fitted, X.iloc[te], best_pred)
    t_pred = time.perf_counter() - t2
    if not np.all(np.isfinite(pred)):
        raise FloatingPointError(f"{spec.name}: predicao nao finita no teste (rep {split.rep}, fold {split.fold})")

    info = spec.describe(fitted)
    extras = getattr(fitted, "extras", {})
    resultado = {
        "modelo": spec.name,
        "familia": spec.kind,
        "rep": split.rep,
        "fold": split.fold,
        "n_treino": int(len(tr)),
        "n_teste": int(len(te)),
        **metrics(y[te], pred, alvo_log),
        "tempo_busca_s": t_busca,
        "tempo_treino_s": t_treino,
        "tempo_predicao_s": t_pred,
        "params": {**best_fit, **best_pred},
        "n_candidatos": n_variantes,
        "busca": busca,
        "info": info,
        "contexto": context or {},
    }
    if spec.kind == "wnn":
        resultado["sem_voto_teste"] = int(extras.get("sem_voto", 0))
        resultado["sem_voto_busca"] = sem_voto_busca
        resultado["n_predito_busca"] = n_pred_busca
    resultado["_pred"] = {"idx": te.tolist(), "y": y[te].tolist(), "pred": pred.tolist()}
    return resultado
