# wnn-ames/experimentos/proximos_passos.py
"""Triagem dos proximos passos do slide de conclusoes, sobre a ReW termometro por quantis.

Todas as variantes usam a configuracao que a busca interna mais escolheu no experimento
principal (bits = 512 por variavel, tupla = 40, media exponencial: 43 de 50 folds) e os mesmos
folds externos (semente 2026). Nao ha busca interna: a comparacao e entre variantes, pareada
por fold, sempre contra a mesma ReW base.

  base        ReW sozinha, com a semente do refit do experimento principal (nos folds em que a
              busca escolheu essa configuracao, as predicoes sao as mesmas do experimento)
  calib_lin   base + calibracao linear y = a + b*p, ajustada em predicoes fora da amostra do
              proprio treino (5-fold interno); corrige o encolhimento para o centro
  calib_iso   idem, com regressao isotonica
  comite_M    media (em log) de M ReWs com mapeamentos diferentes, M = 2..5; o 1o membro e a base
  minone      ReW com minOne = 1: enderecos so com zeros nao votam
  bits_imp    bits por variavel proporcionais a |Spearman(x, y)| no treino, com o mesmo total
              de bits da base (minimo de 16 por variavel)
  bits_imp2   idem, proporcionais a Spearman ao quadrado (concentra mais bits nas mais fortes)
  bits_imp_calib_lin / bits_imp_calib_iso
              bits_imp + calibracao, ajustada nas predicoes fora da amostra de ReWs bits_imp

A triagem escolhe o que vale levar ao protocolo completo; ela olha o teste de cada fold, entao
nao serve para escolher hiperparametros (o expoente de bits_imp, por exemplo) para o relatorio.

Uso, da raiz do projeto:
    python experimentos/proximos_passos.py --repeticoes 2 --processos 2

Grava <saida>/folds.jsonl (metricas e predicoes por fold), <saida>/resumo.csv e o log.
Fail-fast como o run.py: qualquer erro num fold aborta tudo com o traceback.
"""
from __future__ import annotations

import wnn_ames.worker  # noqa: F401  (1 thread por processo: define as variaveis antes do numpy)

import argparse
import json
import logging
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from wnn_ames import pool
from wnn_ames.binarize import Binarizer
from wnn_ames.data import load_ames
from wnn_ames.preprocess import AmesPreprocessor
from wnn_ames.protocol import ETAPA_REFIT, derive_seed, make_splits, metrics
from wnn_ames.stats import corrected_resampled_ttest, holm
from wnn_ames.wnn import ReWRegressor, _dataset, check_address_size, make_mapping, make_mean, wp

SEMENTE = 2026
FOLDS = 5
BITS, TUPLA, MEDIA = 512, 40, "exponencial"
K_CALIB = 5
M_COMITE = 5
MIN_BITS = 16
ETAPA_CALIB = 777
VARIANTES = ["base", "calib_lin", "calib_iso", *[f"comite_{m}" for m in range(2, M_COMITE + 1)],
             "minone", "bits_imp", "bits_imp2", "bits_imp_calib_lin", "bits_imp_calib_iso"]
EXPOENTES = {"imp": 1.0, "imp2": 2.0}

log = logging.getLogger("proximos_passos")
_ESTADO: dict = {}


# ----------------------------------------------------------------------------- modelos
class ReWComExtras(ReWRegressor):
    """ReWRegressor que repassa kwargs extras para a wisardpkg (ex.: minOne)."""

    def __init__(self, address_size: int, mean: str, seed: int, extras: dict):
        super().__init__(address_size, mean=mean, seed=seed)
        self.extras = dict(extras)

    def fit(self, B, y):
        B, y = self._check_fit_inputs(B, y)
        check_address_size(self.address_size, B.shape[1])
        mapping = make_mapping(B.shape[1], self.address_size, np.random.default_rng(self.seed))
        self.model_ = wp.RegressionWisard(self.address_size, mapping=mapping, mean=make_mean(self.mean),
                                          **self.extras)
        self.model_.train(_dataset(B, y))
        self.n_rams_ = len(mapping) // self.address_size
        self._finish_fit(B, y, self.mean)
        return self


def bits_por_importancia(Xn: np.ndarray, y: np.ndarray, total: int, minimo: int, expoente: float = 1.0) -> np.ndarray:
    """Divide `total` bits entre as variaveis: `minimo` para cada uma e o resto proporcional a
    |Spearman(x, y)| ** expoente, com arredondamento pelos maiores restos (soma exatamente `total`)."""
    p = Xn.shape[1]
    if total < minimo * p:
        raise ValueError(f"total de bits ({total}) menor que o minimo por variavel x {p} variaveis")
    rho = np.zeros(p)
    for j in range(p):
        if np.ptp(Xn[:, j]) > 0:
            rho[j] = abs(spearmanr(Xn[:, j], y).statistic)
    if not np.all(np.isfinite(rho)) or rho.sum() <= 0:
        raise ValueError("importancias invalidas (Spearman nao finito ou todas zero)")
    peso = rho ** expoente
    cota = (total - minimo * p) * peso / peso.sum()
    bits = np.floor(cota).astype(int)
    falta = (total - minimo * p) - bits.sum()
    bits[np.argsort(-(cota - bits))[:falta]] += 1
    bits += minimo
    if bits.sum() != total:
        raise AssertionError("divisao de bits inconsistente")
    return bits


class BinarizadorPorVariavel:
    """Termometro por quantis com um numero de bits por variavel numerica."""

    def __init__(self, bits: np.ndarray):
        self.bits = np.asarray(bits, dtype=int)

    def fit(self, blocos):
        Xn = np.asarray(blocos.num, dtype=float)
        if Xn.shape[1] != len(self.bits) or not np.all(np.isfinite(Xn)):
            raise ValueError("blocos incompativeis com a divisao de bits")
        self.limiares_ = [np.quantile(Xn[:, j], np.arange(1, b + 1) / (b + 1)) for j, b in enumerate(self.bits)]
        return self

    def transform(self, blocos) -> np.ndarray:
        Xn = np.asarray(blocos.num, dtype=float)
        if not np.all(np.isfinite(Xn)):
            raise ValueError("valores nao finitos na binarizacao")
        partes = [(Xn[:, j][:, None] > t[None, :]) for j, t in enumerate(self.limiares_)]
        return np.hstack([*partes, blocos.ind, blocos.cat]).astype(np.uint8)


# ----------------------------------------------------------------------------- trabalho
def _init(caminho_dados: str, limite_area: float) -> None:
    dados = load_ames(caminho_dados, limite_area)
    _ESTADO.update(dados=dados)


def _blocos(Xtr, outros, numeric, categorical):
    prep = AmesPreprocessor(numeric, categorical).fit(Xtr)
    return prep.transform_blocks(Xtr), [prep.transform_blocks(X) for X in outros]


def _binarizador(tipo: str, blocos, y: np.ndarray):
    """Binarizador ajustado SO com os dados recebidos (no fold interno, so com a parte de treino)."""
    if tipo == "base":
        return Binarizer("termometro_quantis", BITS).fit(blocos)
    bits = bits_por_importancia(blocos.num, y, total=BITS * blocos.num.shape[1], minimo=MIN_BITS,
                                expoente=EXPOENTES[tipo])
    return BinarizadorPorVariavel(bits).fit(blocos)


def _fora_da_amostra(Xtr, ytr, tipo: str, rep: int, fold: int, num, cat) -> np.ndarray:
    """Predicoes de ReW para cada amostra do treino, por K-fold interno (binarizador e ReW
    ajustados sem a amostra predita)."""
    oof = np.full(len(ytr), np.nan)
    kf = KFold(K_CALIB, shuffle=True, random_state=derive_seed(SEMENTE, rep, fold, ETAPA_CALIB))
    for i, (a, b) in enumerate(kf.split(np.arange(len(ytr)))):
        ba, (bb,) = _blocos(Xtr.iloc[a], [Xtr.iloc[b]], num, cat)
        bz = _binarizador(tipo, ba, ytr[a])
        m_i = ReWRegressor(TUPLA, mean=MEDIA, seed=derive_seed(SEMENTE, rep, fold, ETAPA_CALIB, i))
        oof[b] = _prever(m_i.fit(bz.transform(ba), ytr[a]), bz.transform(bb))[0]
        del m_i
    if not np.all(np.isfinite(oof)):
        raise AssertionError("predicoes fora da amostra incompletas")
    return oof


def _calibrar(oof: np.ndarray, ytr: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    lin = LinearRegression().fit(oof[:, None], ytr)
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof, ytr)
    return lin.predict(p[:, None]), iso.predict(p), {"a": float(lin.intercept_), "b": float(lin.coef_[0])}


def _prever(modelo: ReWRegressor, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predicao e mascara de "sem voto" (nenhuma RAM conhece o endereco: a biblioteca devolve 0.0),
    com a mesma politica do experimento: a amostra recebe a media do treino."""
    p = np.asarray(modelo.model_.predict(_dataset(B)), dtype=float)
    if not np.all(np.isfinite(p)):
        raise FloatingPointError(f"predicao nao finita ({int((~np.isfinite(p)).sum())} de {len(p)})")
    sem_voto = p == 0.0
    p[sem_voto] = modelo.y_mean_
    return p, sem_voto


def _vies_extremos(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Vies medio (predito / real - 1) no quintil mais barato e no mais caro do teste."""
    q1, q4 = np.quantile(y, [0.2, 0.8])
    baixo, alto = y <= q1, y >= q4
    return float(np.exp(np.mean(p[baixo] - y[baixo])) - 1), float(np.exp(np.mean(p[alto] - y[alto])) - 1)


def tarefa(rep: int, fold: int, idx_treino: list[int], idx_teste: list[int]) -> dict:
    dados = _ESTADO["dados"]
    X, y = dados.X, dados.y
    tr, te = np.asarray(idx_treino), np.asarray(idx_teste)
    Xtr, ytr, Xte, yte = X.iloc[tr], y[tr], X.iloc[te], y[te]
    num, cat = dados.numeric, dados.categorical
    pred: dict[str, np.ndarray] = {}
    tempo: dict[str, float] = {}
    sem_voto: dict[str, int] = {}

    btr, (bte,) = _blocos(Xtr, [Xte], num, cat)
    binz = Binarizer("termometro_quantis", BITS).fit(btr)
    Btr, Bte = binz.transform(btr), binz.transform(bte)
    semente_base = derive_seed(SEMENTE, rep, fold, ETAPA_REFIT)

    # base e comite (o membro 0 e a propria base); no comite, "sem voto" = nenhum membro votou
    soma, todos_sem_voto, acumulado = np.zeros(len(te)), np.ones(len(te), dtype=bool), 0.0
    for m in range(M_COMITE):
        t0 = time.perf_counter()
        semente = semente_base if m == 0 else derive_seed(SEMENTE, rep, fold, ETAPA_REFIT, m)
        modelo = ReWRegressor(TUPLA, mean=MEDIA, seed=semente).fit(Btr, ytr)
        p, sv = _prever(modelo, Bte)
        del modelo
        acumulado += time.perf_counter() - t0
        soma += p
        todos_sem_voto &= sv
        nome = "base" if m == 0 else f"comite_{m + 1}"
        pred[nome], tempo[nome], sem_voto[nome] = soma / (m + 1), acumulado, int(todos_sem_voto.sum())

    # calibracao da base: predicoes fora da amostra do treino (K-fold interno)
    t0 = time.perf_counter()
    oof = _fora_da_amostra(Xtr, ytr, "base", rep, fold, num, cat)
    pred["calib_lin"], pred["calib_iso"], calib = _calibrar(oof, ytr, pred["base"])
    tempo["calib_lin"] = tempo["calib_iso"] = time.perf_counter() - t0 + tempo["base"]
    sem_voto["calib_lin"] = sem_voto["calib_iso"] = sem_voto["base"]

    # minOne = 1
    t0 = time.perf_counter()
    m1 = ReWComExtras(TUPLA, MEDIA, semente_base, {"minOne": 1}).fit(Btr, ytr)
    pred["minone"], sv = _prever(m1, Bte)
    sem_voto["minone"] = int(sv.sum())
    tempo["minone"] = time.perf_counter() - t0
    del m1

    # bits proporcionais a importancia (mesmo total de bits numericos da base)
    for tipo in EXPOENTES:
        t0 = time.perf_counter()
        bpv = _binarizador(tipo, btr, ytr)
        mi = ReWRegressor(TUPLA, mean=MEDIA, seed=semente_base).fit(bpv.transform(btr), ytr)
        nome = f"bits_{tipo}"
        pred[nome], sv = _prever(mi, bpv.transform(bte))
        sem_voto[nome], tempo[nome] = int(sv.sum()), time.perf_counter() - t0
        del mi
        if tipo == "imp":
            ordem = np.argsort(-bpv.bits)[:5]
            bits_top = {num[j]: int(bpv.bits[j]) for j in ordem}

    # bits_imp + calibracao (fora da amostra com o mesmo binarizador, ajustado em cada fold interno)
    t0 = time.perf_counter()
    oof = _fora_da_amostra(Xtr, ytr, "imp", rep, fold, num, cat)
    pred["bits_imp_calib_lin"], pred["bits_imp_calib_iso"], calib_imp = _calibrar(oof, ytr, pred["bits_imp"])
    tempo["bits_imp_calib_lin"] = tempo["bits_imp_calib_iso"] = time.perf_counter() - t0 + tempo["bits_imp"]
    sem_voto["bits_imp_calib_lin"] = sem_voto["bits_imp_calib_iso"] = sem_voto["bits_imp"]

    variantes = {}
    for nome in VARIANTES:
        p = pred[nome]
        if not np.all(np.isfinite(p)):
            raise FloatingPointError(f"{nome}: predicao nao finita")
        vb, va = _vies_extremos(yte, p)
        variantes[nome] = {**metrics(yte, p), "vies_baratas": vb, "vies_caras": va,
                           "sem_voto": int(sem_voto[nome]), "tempo_s": float(tempo.get(nome, np.nan))}
    return {"rep": rep, "fold": fold, "n_treino": len(tr), "n_teste": len(te), "calib": calib, "calib_imp": calib_imp,
            "bits_top": bits_top, "variantes": variantes,
            "_pred": {"idx": te.tolist(), "y": yte.tolist(), **{n: pred[n].tolist() for n in VARIANTES}}}


# ----------------------------------------------------------------------------- resumo
def resumir(registros: list[dict], repeticoes: int) -> pd.DataFrame:
    linhas = []
    base = np.array([r["variantes"]["base"]["rmse"] for r in registros])
    n_tr = float(np.mean([r["n_treino"] for r in registros]))
    n_te = float(np.mean([r["n_teste"] for r in registros]))
    for nome in VARIANTES:
        v = np.array([r["variantes"][nome]["rmse"] for r in registros])
        linha = {"variante": nome, "rmse": v.mean(), "dif_vs_base": (v - base).mean(),
                 "melhor_que_base_folds": int((v < base).sum()), "folds": len(v),
                 "vies_baratas": np.mean([r["variantes"][nome]["vies_baratas"] for r in registros]),
                 "vies_caras": np.mean([r["variantes"][nome]["vies_caras"] for r in registros]),
                 "sem_voto_pct": 100 * np.sum([r["variantes"][nome]["sem_voto"] for r in registros])
                 / np.sum([r["n_teste"] for r in registros])}
        if nome != "base":
            t = corrected_resampled_ttest(v, base, n_tr, n_te, k=FOLDS, r=repeticoes)
            linha.update(p=t.p, ic95_inf=t.ic95[0], ic95_sup=t.ic95[1])
        linhas.append(linha)
    resumo = pd.DataFrame(linhas)
    # Holm sobre as comparacoes com a base (todas as variantes da triagem sao testadas juntas)
    outras = resumo["variante"] != "base"
    resumo.loc[outras, "p_holm"] = holm(resumo.loc[outras, "p"].to_numpy())
    return resumo


def conferir_base(arquivo: Path, referencia: Path) -> str:
    """Nos folds em que a busca do experimento principal escolheu a mesma configuracao da base, as
    predicoes da base precisam ser identicas as gravadas la (mesma semente, mesmos dados)."""
    escolhas = {}
    for linha in (referencia / "resultados" / "rew_termo_quantis.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(linha)
        escolhas[(r["rep"], r["fold"])] = (r["params"]["bits"], r["params"]["tupla"], r["params"]["media"])
    preds_ref = {}
    for linha in (referencia / "predicoes" / "rew_termo_quantis.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(linha)
        preds_ref[(r["rep"], r["fold"])] = r["pred"]
    iguais = comparados = 0
    for linha in arquivo.read_text(encoding="utf-8").splitlines():
        r = json.loads(linha)
        chave = (r["rep"], r["fold"])
        if escolhas.get(chave) == (BITS, TUPLA, MEDIA):
            comparados += 1
            iguais += r["_pred"]["base"] == preds_ref[chave]
    if iguais != comparados:
        raise AssertionError(f"a base difere do experimento principal em {comparados - iguais} de {comparados} folds")
    return f"base identica ao experimento principal nos {comparados} folds com a mesma configuracao"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default="data/AmesHousing.csv")
    ap.add_argument("--repeticoes", type=int, default=2, help="repeticoes do 5-fold (as primeiras do experimento)")
    ap.add_argument("--processos", type=int, default=2)
    ap.add_argument("--saida", default="results/proximos_passos")
    args = ap.parse_args(argv)
    if not 1 <= args.repeticoes <= 10:
        raise SystemExit("--repeticoes precisa estar entre 1 e 10 (as do experimento principal)")

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    arquivo = saida / "folds.jsonl"
    if arquivo.exists():
        raise SystemExit(f"{arquivo} ja existe; apague a pasta {saida} a mao ou use outra --saida")
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(saida / "execucao.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)

    caminho = str(Path(args.dados).resolve())
    dados = load_ames(caminho, 4000)
    splits = [s for s in make_splits(dados.n, FOLDS, 10, SEMENTE) if s.rep < args.repeticoes]
    log.info(f"{len(splits)} folds ({args.repeticoes} x {FOLDS}), {args.processos} processo(s); "
             f"base: termometro_quantis, {BITS} bits, tupla {TUPLA}, media {MEDIA}")

    registros = []
    try:
        with closing(pool.executar(splits, tarefa, lambda s: (s.rep, s.fold, s.train_idx.tolist(), s.test_idx.tolist()),
                                   processos=args.processos, por_processo=1, inicializador=_init,
                                   args_inicializador=(caminho, 4000))) as resultados:
            for i, (s, r) in enumerate(resultados, 1):
                with arquivo.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r) + "\n")
                r.pop("_pred")
                registros.append(r)
                v = r["variantes"]
                log.info(f"[{i:>2}/{len(splits)}] rep {s.rep} fold {s.fold}  base {v['base']['rmse']:.4f}  "
                         + "  ".join(f"{n} {v[n]['rmse'] - v['base']['rmse']:+.4f}" for n in VARIANTES[1:])
                         + f"  calib b={r['calib']['b']:.3f}")
    except pool.TarefaFalhou as exc:
        log.error(f"FALHA no fold {exc.tarefa.rep}/{exc.tarefa.fold}:\n{exc.detalhe}")
        raise SystemExit(1) from None
    except pool.ExecucaoTravada as exc:
        log.error(f"FALHA: {exc}")
        raise SystemExit(1) from None

    referencia = Path("results/experimento")
    if referencia.exists():
        log.info(conferir_base(arquivo, referencia))
    registros.sort(key=lambda r: (r["rep"], r["fold"]))
    if referencia.exists():
        ref = pd.read_csv(referencia / "resultados.csv")
        ref = ref[ref["rep"] < args.repeticoes]
        medias = ref.groupby("modelo")["rmse"].mean().sort_values()
        log.info("experimento principal nos mesmos folds (com busca interna): "
                 + ", ".join(f"{m} {v:.4f}" for m, v in medias.items() if m != "media"))
    resumo = resumir(registros, args.repeticoes)
    resumo.to_csv(saida / "resumo.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        log.info("resumo (dif_vs_base < 0 = melhor que a base; p = t corrigido pareado):\n"
                 + resumo.to_string(index=False))


if __name__ == "__main__":
    main()
