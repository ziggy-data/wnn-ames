# wnn-ames/experimentos/conferir_rew_numpy.py
"""Confere, no Ames, que a ReW em numpy (wnn_ames/rew.py) da as mesmas predicoes da ReW da
wisardpkg, e compara os tempos. Usa os folds e as sementes do experimento principal.

    python experimentos/conferir_rew_numpy.py --dados data/AmesHousing.csv --folds 2
"""
from __future__ import annotations

import wnn_ames.worker  # noqa: F401,I001  (1 thread por processo: antes do numpy)

import argparse
import sys
import time

import numpy as np

from wnn_ames.binarize import Binarizer
from wnn_ames.data import load_ames
from wnn_ames.preprocess import AmesPreprocessor
from wnn_ames.protocol import ETAPA_REFIT, derive_seed, make_splits
from wnn_ames.rew import COMPAT_MEANS, ReWNumpy
from wnn_ames.wnn import ReWRegressor

CONFIGS = [  # (codificacao, bits, tupla): as escolhidas com mais frequencia no experimento principal
    ("termometro_quantis", 512, 40),
    ("termometro_linear", 512, 56),
    ("onehot_quantis", 2, 16),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default="data/AmesHousing.csv")
    ap.add_argument("--folds", type=int, default=2, help="quantos folds da repeticao 0 conferir")
    args = ap.parse_args()
    dados = load_ames(args.dados, 4000)
    falhas = 0
    for split in make_splits(len(dados.y), 5, 1, 2026)[: args.folds]:
        Xtr, Xte = dados.X.iloc[split.train_idx], dados.X.iloc[split.test_idx]
        ytr = dados.y[split.train_idx]
        prep = AmesPreprocessor(dados.numeric, dados.categorical).fit(Xtr)
        btr, bte = prep.transform_blocks(Xtr), prep.transform_blocks(Xte)
        semente = derive_seed(2026, split.rep, split.fold, ETAPA_REFIT)
        for cod, bits, tupla in CONFIGS:
            binz = Binarizer(cod, bits).fit(btr)
            Btr, Bte = binz.transform(btr), binz.transform(bte)
            t0 = time.perf_counter()
            lib = ReWRegressor(tupla, mean="simples", seed=semente).fit(Btr, ytr)
            t_lib_fit = time.perf_counter() - t0
            t0 = time.perf_counter()
            nos = ReWNumpy(tupla, mean="simples", seed=semente).fit(Btr, ytr)
            t_nos_fit = time.perf_counter() - t0
            for media in COMPAT_MEANS:
                t0 = time.perf_counter()
                p_lib = lib.predict(Bte, mean=media)
                t_lib = time.perf_counter() - t0
                t0 = time.perf_counter()
                p_nos = nos.predict(Bte, mean=media)
                t_nos = time.perf_counter() - t0
                dif = np.abs(p_nos - p_lib)
                rel = float(np.max(dif / np.abs(p_lib)))
                iguais = int(np.sum(p_nos == p_lib))
                ok = rel <= 1e-13 and lib.last_no_vote_ == nos.last_no_vote_
                falhas += not ok
                print(f"fold {split.fold} {cod:18s} {bits:3d} bits tupla {tupla:2d} {media:11s} "
                      f"iguais {iguais:3d}/{len(p_lib)}  dif. rel. max {rel:.1e}  sem voto {nos.last_no_vote_}  "
                      f"predicao {t_lib:.2f}s (lib) {t_nos:.2f}s (numpy)  {'ok' if ok else 'DIFERENTE'}")
            print(f"   treino {t_lib_fit:.2f}s (lib) {t_nos_fit:.2f}s (numpy); {Btr.shape[1]} bits, "
                  f"{nos.n_rams_} RAMs, {nos.size_bytes() / 2**20:.1f} MB nas tabelas numpy; "
                  f"JSON da lib {lib.size_bytes() / 2**20:.1f} MB")
    print("CONFERENCIA:", "OK" if falhas == 0 else f"{falhas} DIFERENCA(S)")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
