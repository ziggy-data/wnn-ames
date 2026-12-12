# wnn-ames/experimentos/triagem_especialistas.py
"""Triagem dos especialistas nas pontas (ideia da professora depois da apresentacao): ReWs treinadas so
nas casas mais baratas e so nas mais caras, chamadas quando a previsao cai numa das pontas.

Motivo: o comite de 5 ReWs (proposta 2) nao melhorou a ReW, e o erro da ReW se concentra nas pontas
(superestima as baratas e subestima as caras). A calibracao isotonica (proposta 3) ja ataca esse vies;
a pergunta aqui e se um especialista por ponta faz melhor do que ela.

Mesmos 50 folds do experimento principal (10 x 5-fold, semente 2026) e a configuracao fixa das triagens
anteriores (termometro por quantis, 512 bits por variavel, tupla 40, media exponencial). Sem busca
interna: a comparacao e entre variantes, pareada por fold.

  base          ReW sozinha (a mesma 'exponencial' de triagem_trabalhos_futuros.py)
  comite5       media de 5 ReWs com mapeamentos diferentes (ReWComite; o 1o membro e a base)
  calib_iso     base + calibracao isotonica nas predicoes leave-one-out do treino (ReWCalibrada)
  esp20         calib_iso no meio; a casa cuja previsao calibrada cai nos 20% mais baratos (ou mais caros)
                do treino recebe a previsao do especialista daquela ponta, treinado so nos 20% mais
                baratos (ou mais caros) do treino. Troca rigida.
  esp40         idem, com especialistas treinados nos 40% de cada ponta (margem para erro de acionamento);
                o acionamento continua nos 20%
  esp40_suave   esp40 com troca gradual: peso do especialista 0 no quantil 40% (60%) e 1 no 20% (80%)
  oraculo20/40  diagnostico, NAO e modelo: os mesmos especialistas acionados pelo preco real do teste.
                Mede quanto se perde por acionar pela previsao.

Cada especialista tem binarizador proprio (limiares nos quantis das casas dele) e a tupla escolhida por
leave-one-out exato no proprio treino, entre TUPLAS_ESP. Os cortes de preco (quantis 20, 40, 60 e 80% do
y de treino) sao do fold. Os especialistas nao sao calibrados: o teste e da ideia como ela e.

Saidas em <saida>/: folds.jsonl (metricas, acionamento, especialistas e predicoes por fold), resumo.csv
(por variante: RMSE medio, desvio-padrao, minimo e maximo nos folds; diferenca contra a base e contra a
calib_iso com IC 95%, t corrigido e Holm), vies_quintis.csv (erro relativo medio por quinto do preco
real) e execucao.log. Conferencia: base e calib_iso precisam bater, fold a fold, com
results/triagem_trabalhos_futuros/folds.jsonl, quando esse arquivo existir.

Uso, da raiz do projeto:
    python experimentos/triagem_especialistas.py --processos 2 --saida results/triagem_especialistas

Fail-fast como o run.py: qualquer erro num fold aborta tudo com o traceback.
"""
from __future__ import annotations

import wnn_ames.worker  # noqa: F401,I001  (1 thread por processo: antes do numpy)

import argparse
import json
import logging
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from wnn_ames import pool
from wnn_ames.binarize import Binarizer
from wnn_ames.data import load_ames
from wnn_ames.extensoes import ReWCalibrada, ReWComite
from wnn_ames.preprocess import AmesPreprocessor, Blocks
from wnn_ames.protocol import ETAPA_REFIT, derive_seed, make_splits, metrics
from wnn_ames.rew import ReWNumpy
from wnn_ames.stats import corrected_resampled_ttest, holm

SEMENTE = 2026
FOLDS = 5
BITS, TUPLA, BASE = 512, 40, "exponencial"
MEMBROS = 5
TUPLAS_ESP = (16, 24, 32, 40)          # grade das tuplas dos especialistas (escolha por leave-one-out)
ETAPA_ESP = 888                        # parte da semente dos especialistas (777 = 5-fold interno das triagens)
PONTA = 0.20                           # acionamento: quantis 20% e 80% do y de treino
LARGURAS = {"20": 0.20, "40": 0.40}    # treino dos especialistas: 20% ou 40% de cada ponta
SUAVE_DE = 0.40                        # esp40_suave: peso cresce do quantil 40% (60%) ate o 20% (80%)
VARIANTES = ("base", "comite5", "calib_iso", "esp20", "esp40", "esp40_suave", "oraculo20", "oraculo40")
DIAGNOSTICO = ("oraculo20", "oraculo40")
CONTRA_BASE = ("comite5", "calib_iso", "esp20", "esp40", "esp40_suave")   # familia de Holm contra a base
CONTRA_CALIB = ("esp20", "esp40", "esp40_suave")                         # familia de Holm contra a calib_iso
REFERENCIA = Path("results/triagem_trabalhos_futuros/folds.jsonl")
REF_NOMES = {"base": "exponencial", "calib_iso": "calib_iso_loo"}
TOL_REFERENCIA = 1e-9

log = logging.getLogger("especialistas")
_ESTADO: dict = {}


def _init(caminho: str) -> None:
    _ESTADO["dados"] = load_ames(caminho, 4000)


def _linhas(b: Blocks, idx: np.ndarray) -> Blocks:
    return Blocks(num=b.num[idx], ind=b.ind[idx], cat=b.cat[idx])


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def _especialista(btr: Blocks, ytr: np.ndarray, bte: Blocks, linhas: np.ndarray, semente: int) -> dict:
    """ReW treinada so nas `linhas` do treino, com binarizador proprio e a tupla de menor RMSE
    leave-one-out no proprio treino. Devolve a predicao para TODO o teste (o acionamento vem depois)."""
    if len(linhas) < 50:
        raise ValueError(f"especialista com so {len(linhas)} casas de treino")
    sub, ys = _linhas(btr, linhas), ytr[linhas]
    binz = Binarizer("termometro_quantis", BITS).fit(sub)
    Bs = binz.transform(sub)
    rmse_loo, melhor, modelo = {}, None, None
    for t in TUPLAS_ESP:
        rew = ReWNumpy(t, mean=BASE, seed=derive_seed(semente, t)).fit(Bs, ys)
        rmse_loo[t] = _rmse(ys, rew.predict_loo(Bs, ys))
        if melhor is None or rmse_loo[t] < rmse_loo[melhor]:
            melhor, modelo = t, rew
    p = modelo.predict(binz.transform(bte))
    return {"pred": p, "tupla": int(melhor), "rmse_loo": {str(t): v for t, v in rmse_loo.items()},
            "n_treino": int(len(ys)), "sem_voto_teste": int(modelo.last_no_vote_),
            "y_min": float(ys.min()), "y_max": float(ys.max())}


def _misturar(p_meio: np.ndarray, esp_baratas: np.ndarray, esp_caras: np.ndarray,
              peso_baratas: np.ndarray, peso_caras: np.ndarray) -> np.ndarray:
    """p_meio onde os pesos sao 0; o especialista da ponta onde o peso e 1; mistura linear no meio."""
    if np.any((peso_baratas > 0) & (peso_caras > 0)):
        raise AssertionError("casa acionada para as duas pontas ao mesmo tempo")
    if np.any((peso_baratas < 0) | (peso_baratas > 1) | (peso_caras < 0) | (peso_caras > 1)):
        raise AssertionError("peso de especialista fora de [0, 1]")
    return p_meio + peso_baratas * (esp_baratas - p_meio) + peso_caras * (esp_caras - p_meio)


def _vies_extremos(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Erro relativo medio em US$ nos 20% mais baratos e nos 20% mais caros do teste (como nas outras triagens)."""
    q1, q4 = np.quantile(y, [0.2, 0.8])
    rel = np.exp(p - y) - 1.0
    return float(rel[y <= q1].mean()), float(rel[y >= q4].mean())


def _por_faixa(y: np.ndarray, p: np.ndarray) -> dict:
    """RMSE (em log) nas baratas, no meio e nas caras do teste e o erro relativo medio por quinto do preco."""
    q1, q4 = np.quantile(y, [0.2, 0.8])
    baratas, caras = y <= q1, y >= q4
    meio = ~(baratas | caras)
    quinto = np.searchsorted(np.quantile(y, [0.2, 0.4, 0.6, 0.8]), y, side="left")   # 0..4
    rel = np.exp(p - y) - 1.0
    vies_q = []
    for q in range(5):
        sel = quinto == q
        if not sel.any():
            raise AssertionError(f"quinto {q + 1} do preco vazio no teste")
        vies_q.append(float(rel[sel].mean()))
    return {"rmse_baratas": _rmse(y[baratas], p[baratas]), "rmse_meio": _rmse(y[meio], p[meio]),
            "rmse_caras": _rmse(y[caras], p[caras]), "vies_quintis": vies_q}


def _acionadas(peso_baratas: np.ndarray, peso_caras: np.ndarray, real_baratas: np.ndarray,
               real_caras: np.ndarray) -> dict:
    b, c = peso_baratas > 0, peso_caras > 0
    return {"baratas": int(b.sum()), "caras": int(c.sum()),
            "certas_baratas": int((b & real_baratas).sum()), "certas_caras": int((c & real_caras).sum())}


def tarefa(rep: int, fold: int, idx_treino: list[int], idx_teste: list[int]) -> dict:
    d = _ESTADO["dados"]
    tr, te = np.asarray(idx_treino), np.asarray(idx_teste)
    Xtr, ytr, Xte, yte = d.X.iloc[tr], d.y[tr], d.X.iloc[te], d.y[te]
    semente = derive_seed(SEMENTE, rep, fold, ETAPA_REFIT)
    prep = AmesPreprocessor(d.numeric, d.categorical).fit(Xtr)
    btr, bte = prep.transform_blocks(Xtr), prep.transform_blocks(Xte)
    binz = Binarizer("termometro_quantis", BITS).fit(btr)
    Btr, Bte = binz.transform(btr), binz.transform(bte)
    pred, tempo = {}, {}

    # base (a mesma das triagens anteriores)
    t0 = time.perf_counter()
    rew = ReWNumpy(TUPLA, mean=BASE, seed=semente).fit(Btr, ytr)
    pred["base"] = rew.predict(Bte)
    tempo["base"] = time.perf_counter() - t0
    sem_voto_base = int(rew.last_no_vote_)
    del rew

    # comite de 5 (proposta 2)
    t0 = time.perf_counter()
    pred["comite5"] = ReWComite(TUPLA, MEMBROS, mean=BASE, seed=semente).fit(Btr, ytr).predict(Bte)
    tempo["comite5"] = time.perf_counter() - t0

    # calibracao isotonica no leave-one-out (proposta 3)
    t0 = time.perf_counter()
    cal = ReWCalibrada(TUPLA, [BASE], metodo="isotonica", seed=semente).fit(Btr, ytr)
    p_cal = cal.predict(Bte)
    tempo["calib_iso"] = time.perf_counter() - t0
    pred["calib_iso"] = p_cal
    inclinacao = float(cal.inclinacoes_[BASE])
    del cal

    # cortes de preco do treino
    q20, q40, q60, q80 = (float(v) for v in np.quantile(ytr, [PONTA, SUAVE_DE, 1.0 - SUAVE_DE, 1.0 - PONTA]))
    if not q20 < q40 < q60 < q80:
        raise AssertionError(f"quantis do preco fora de ordem: {q20}, {q40}, {q60}, {q80}")

    # especialistas: um por ponta, para cada largura de treino
    esp, info_esp, tempo_esp = {}, {}, {}
    for i, (chave, largura) in enumerate(LARGURAS.items()):
        t0 = time.perf_counter()
        corte_b, corte_c = np.quantile(ytr, [largura, 1.0 - largura])
        lados = {"baratas": np.flatnonzero(ytr <= corte_b), "caras": np.flatnonzero(ytr >= corte_c)}
        info_esp[chave] = {}
        for j, (lado, linhas) in enumerate(lados.items()):
            r = _especialista(btr, ytr, bte, linhas, derive_seed(SEMENTE, rep, fold, ETAPA_ESP, i, j))
            esp[(chave, lado)] = r.pop("pred")
            info_esp[chave][lado] = r
        tempo_esp[chave] = time.perf_counter() - t0

    # acionamento rigido pela previsao calibrada (nos 20% de cada ponta)
    peso_b, peso_c = (p_cal <= q20).astype(float), (p_cal >= q80).astype(float)
    for chave in LARGURAS:
        pred[f"esp{chave}"] = _misturar(p_cal, esp[(chave, "baratas")], esp[(chave, "caras")], peso_b, peso_c)
        tempo[f"esp{chave}"] = tempo["calib_iso"] + tempo_esp[chave]
    # acionamento suave, so com os especialistas de 40% (que viram as casas da faixa de transicao)
    suave_b = np.clip((q40 - p_cal) / (q40 - q20), 0.0, 1.0)
    suave_c = np.clip((p_cal - q60) / (q80 - q60), 0.0, 1.0)
    pred["esp40_suave"] = _misturar(p_cal, esp[("40", "baratas")], esp[("40", "caras")], suave_b, suave_c)
    tempo["esp40_suave"] = tempo["calib_iso"] + tempo_esp["40"]
    # oraculo (diagnostico): acionamento pelo preco real
    real_b, real_c = yte <= q20, yte >= q80
    for chave in LARGURAS:
        pred[f"oraculo{chave}"] = _misturar(p_cal, esp[(chave, "baratas")], esp[(chave, "caras")],
                                            real_b.astype(float), real_c.astype(float))

    acionamento = {
        "calibrada": _acionadas(peso_b, peso_c, real_b, real_c),
        "crua": _acionadas((pred["base"] <= q20).astype(float), (pred["base"] >= q80).astype(float), real_b, real_c),
        "reais": {"baratas": int(real_b.sum()), "caras": int(real_c.sum())},
    }

    variantes = {}
    for nome in VARIANTES:
        p = pred[nome]
        if not np.all(np.isfinite(p)):
            raise FloatingPointError(f"{nome}: predicao nao finita (rep {rep}, fold {fold})")
        baratas, caras = _vies_extremos(yte, p)
        variantes[nome] = {**metrics(yte, p), "vies_baratas": baratas, "vies_caras": caras, **_por_faixa(yte, p),
                           "tempo_s": float(tempo.get(nome, np.nan))}
    return {"rep": rep, "fold": fold, "n_treino": len(tr), "n_teste": len(te), "variantes": variantes,
            "cortes": {"q20": q20, "q40": q40, "q60": q60, "q80": q80}, "acionamento": acionamento,
            "especialistas": info_esp, "inclinacao_loo": inclinacao, "sem_voto_base": sem_voto_base,
            "_pred": {"idx": te.tolist(), "y": yte.tolist(), **{n: pred[n].tolist() for n in VARIANTES},
                      **{f"esp{c}_{lado}": esp[(c, lado)].tolist() for c, lado in esp}}}


def resumir(registros: list[dict], repeticoes: int) -> pd.DataFrame:
    registros = sorted(registros, key=lambda r: (r["rep"], r["fold"]))
    n_tr = float(np.mean([r["n_treino"] for r in registros]))
    n_te = float(np.mean([r["n_teste"] for r in registros]))

    def serie(nome: str, campo: str = "rmse") -> np.ndarray:
        return np.array([r["variantes"][nome][campo] for r in registros], dtype=float)

    linhas = []
    for nome in VARIANTES:
        v = serie(nome)
        linha = {"variante": nome, "diagnostico": nome in DIAGNOSTICO, "rmse": v.mean(), "rmse_dp": v.std(ddof=1),
                 "rmse_min": v.min(), "rmse_max": v.max()}
        for campo in ("rmse_baratas", "rmse_meio", "rmse_caras", "vies_baratas", "vies_caras"):
            linha[campo] = serie(nome, campo).mean()
        linha["tempo_s"] = float(np.mean(serie(nome, "tempo_s"))) if nome not in DIAGNOSTICO else np.nan
        for ref, nome_ref, comparadas in (("base", "base", CONTRA_BASE + DIAGNOSTICO),
                                          ("calib", "calib_iso", CONTRA_CALIB + DIAGNOSTICO)):
            if nome not in comparadas:
                continue
            b = serie(nome_ref)
            t = corrected_resampled_ttest(v, b, n_tr, n_te, k=FOLDS, r=repeticoes)
            linha.update({f"dif_vs_{ref}": t.diferenca_media, f"ic95_inf_vs_{ref}": t.ic95[0],
                          f"ic95_sup_vs_{ref}": t.ic95[1], f"p_vs_{ref}": t.p,
                          f"melhores_que_{ref}": int((v < b).sum())})
        linhas.append(linha)
    resumo = pd.DataFrame(linhas)
    for ref, familia in (("base", CONTRA_BASE), ("calib", CONTRA_CALIB)):
        sel = resumo.variante.isin(familia)
        resumo.loc[sel, f"p_holm_vs_{ref}"] = holm(resumo.loc[sel, f"p_vs_{ref}"].to_numpy())
    return resumo


def vies_por_quinto(registros: list[dict]) -> pd.DataFrame:
    linhas = []
    for nome in VARIANTES:
        M = np.array([r["variantes"][nome]["vies_quintis"] for r in registros], dtype=float)   # (folds, 5)
        for q in range(5):
            linhas.append({"variante": nome, "quinto": q + 1, "vies_medio": M[:, q].mean(),
                           "vies_dp": M[:, q].std(ddof=1)})
    return pd.DataFrame(linhas)


def conferir(registros: list[dict], referencia: Path) -> str:
    """base e calib_iso precisam ser as mesmas da triagem dos trabalhos futuros (mesmas sementes e folds)."""
    if not referencia.is_file():
        return f"sem {referencia}: base e calib_iso nao conferidas"
    ref = {}
    for linha in referencia.read_text(encoding="utf-8").splitlines():
        r = json.loads(linha)
        ref[(r["rep"], r["fold"])] = r["variantes"]
    dif = 0.0
    for r in registros:
        chave = (r["rep"], r["fold"])
        if chave not in ref:
            raise AssertionError(f"fold {chave} ausente em {referencia}")
        for nome, nome_ref in REF_NOMES.items():
            dif = max(dif, abs(r["variantes"][nome]["rmse"] - ref[chave][nome_ref]["rmse"]))
    if dif > TOL_REFERENCIA:
        raise AssertionError(f"base/calib_iso diferem de {referencia} (dif. max. {dif:.2e})")
    return f"base e calib_iso iguais a {referencia} em todos os folds (dif. max. {dif:.1e})"


def _razao(a: float, b: float) -> float:
    return a / b if b else float("nan")


def log_acionamento(registros: list[dict]) -> None:
    ac = [r["acionamento"] for r in registros]
    reais_b = sum(a["reais"]["baratas"] for a in ac)
    reais_c = sum(a["reais"]["caras"] for a in ac)
    for fonte in ("calibrada", "crua"):
        b = sum(a[fonte]["baratas"] for a in ac)
        c = sum(a[fonte]["caras"] for a in ac)
        cb = sum(a[fonte]["certas_baratas"] for a in ac)
        cc = sum(a[fonte]["certas_caras"] for a in ac)
        log.info("acionamento pela previsao %s: %.1f baratas e %.1f caras por fold (reais: %.1f e %.1f); "
                 "acerto %.0f%% e %.0f%%; cobertura %.0f%% e %.0f%%", fonte, b / len(ac), c / len(ac),
                 reais_b / len(ac), reais_c / len(ac), 100 * _razao(cb, b), 100 * _razao(cc, c),
                 100 * _razao(cb, reais_b), 100 * _razao(cc, reais_c))
    for chave in LARGURAS:
        for lado in ("baratas", "caras"):
            tuplas = Counter(r["especialistas"][chave][lado]["tupla"] for r in registros)
            n = np.mean([r["especialistas"][chave][lado]["n_treino"] for r in registros])
            sem = np.mean([r["especialistas"][chave][lado]["sem_voto_teste"] for r in registros])
            log.info("especialista %s%% %s: %.0f casas de treino; tuplas escolhidas %s; sem voto no teste %.1f/fold",
                     chave, lado, n, dict(sorted(tuplas.items())), sem)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default="data/AmesHousing.csv")
    ap.add_argument("--repeticoes", type=int, default=10)
    ap.add_argument("--processos", type=int, default=2)
    ap.add_argument("--saida", default="results/triagem_especialistas")
    ap.add_argument("--so-resumo", action="store_true")
    args = ap.parse_args(argv)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    arquivo = saida / "folds.jsonl"
    if arquivo.exists() and not args.so_resumo:
        raise SystemExit(f"{arquivo} ja existe: use outra --saida, apague a pasta ou use --so-resumo")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(saida / "execucao.log", encoding="utf-8")])
    if args.so_resumo:
        registros = [json.loads(linha) for linha in arquivo.read_text(encoding="utf-8").splitlines()]
    else:
        dados = load_ames(args.dados, 4000)
        splits = make_splits(len(dados.y), FOLDS, args.repeticoes, SEMENTE)
        caminho = str(Path(args.dados).resolve())
        log.info("%d folds (%d x %d), %d processo(s); tuplas dos especialistas %s", len(splits), args.repeticoes,
                 FOLDS, args.processos, TUPLAS_ESP)
        registros = []
        try:
            with closing(pool.executar(splits, tarefa, lambda s: (s.rep, s.fold, s.train_idx.tolist(),
                                                                  s.test_idx.tolist()),
                                       processos=args.processos, por_processo=4, inicializador=_init,
                                       args_inicializador=(caminho,))) as resultados:
                for i, (s, r) in enumerate(resultados, 1):
                    with arquivo.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    registros.append(r)
                    v = r["variantes"]
                    cal = v["calib_iso"]["rmse"]
                    a = r["acionamento"]["calibrada"]
                    log.info("[%2d/%d] rep %d fold %d  base %.4f  calib %+.4f  comite5 %+.4f | contra calib: "
                             "esp20 %+.4f  esp40 %+.4f  suave %+.4f  oraculo40 %+.4f | acionadas %d+%d",
                             i, len(splits), s.rep, s.fold, v["base"]["rmse"], cal - v["base"]["rmse"],
                             v["comite5"]["rmse"] - v["base"]["rmse"], v["esp20"]["rmse"] - cal,
                             v["esp40"]["rmse"] - cal, v["esp40_suave"]["rmse"] - cal,
                             v["oraculo40"]["rmse"] - cal, a["baratas"], a["caras"])
        except pool.TarefaFalhou as exc:   # o traceback do processo vem em exc.detalhe
            log.error("FALHA no fold %d/%d:\n%s", exc.tarefa.rep, exc.tarefa.fold, exc.detalhe)
            return 1
        except pool.ExecucaoTravada as exc:
            log.error("execucao interrompida: %s", exc)
            return 1
    repeticoes = len({r["rep"] for r in registros})
    if len(registros) != repeticoes * FOLDS:
        raise AssertionError(f"{len(registros)} folds no arquivo; esperava {repeticoes * FOLDS}")
    log.info(conferir(registros, REFERENCIA))
    resumo = resumir(registros, repeticoes)
    resumo.to_csv(saida / "resumo.csv", index=False, encoding="utf-8")
    vies_por_quinto(registros).to_csv(saida / "vies_quintis.csv", index=False, encoding="utf-8")
    colunas = ["variante", "rmse", "rmse_dp", "dif_vs_base", "p_holm_vs_base", "dif_vs_calib", "ic95_inf_vs_calib",
               "ic95_sup_vs_calib", "melhores_que_calib", "p_holm_vs_calib", "vies_baratas", "vies_caras"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log.info("resumo (dif < 0 = melhor; oraculos sao diagnostico):\n%s",
                 resumo[colunas].round(4).to_string(index=False))
    log_acionamento(registros)
    log.info("inclinacao da calibracao (LOO) na base: %.3f", np.mean([r["inclinacao_loo"] for r in registros]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
