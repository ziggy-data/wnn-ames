# wnn-ames/wnn_ames/worker.py
"""Codigo que roda dentro dos processos de trabalho.

Fica num modulo proprio (e nao em run.py) para ser importavel por nome nos
processos criados com 'spawn' (padrao no Windows).
"""
from __future__ import annotations

import os

# Um thread por processo: o paralelismo e entre tarefas, nao dentro delas.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import hashlib  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import load_config  # noqa: E402
from .data import AmesData, load_dataset  # noqa: E402
from .models import build_specs  # noqa: E402
from .protocol import Split, run_task  # noqa: E402

_STATE: dict[str, Any] = {}


def data_fingerprint(data: AmesData) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(data.X, index=True).to_numpy().tobytes())
    h.update(np.ascontiguousarray(data.y).tobytes())
    return h.hexdigest()[:16]


def init_worker(config_path: str, data_path: str, expected_fingerprint: str) -> None:
    cfg = load_config(config_path)
    data = load_dataset(data_path, cfg.dados)
    fp = data_fingerprint(data)
    if fp != expected_fingerprint:
        raise RuntimeError("dados lidos pelo processo de trabalho diferem dos do processo principal "
                           f"({fp} != {expected_fingerprint})")
    specs = build_specs(cfg.modelos, data.numeric, data.categorical, cfg.wnn.sem_voto)
    _STATE.clear()
    _STATE.update(cfg=cfg, data=data, specs=specs)


def work(model: str, rep: int, fold: int, train_idx: list[int], test_idx: list[int],
         context: dict[str, Any] | None) -> dict[str, Any]:
    if not _STATE:
        raise RuntimeError("processo de trabalho sem estado: init_worker nao rodou")
    cfg, data, specs = _STATE["cfg"], _STATE["data"], _STATE["specs"]
    split = Split(rep, fold, np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int))
    return run_task(specs[model], data.X, data.y, split, cfg.protocolo.folds_internos, cfg.protocolo.semente, context,
                    data.alvo_log)
