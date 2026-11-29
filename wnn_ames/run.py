# wnn-ames/wnn_ames/run.py
"""Executa o experimento completo.

    python -m wnn_ames.run --config configs/experimento.toml

- Fase 1: modelos independentes (baselines e ReWs).
- Fase 2: CReW, que herda codificacao/bits/tupla/media da ReW escolhida no
  mesmo fold externo.

Cada tarefa = (modelo, repeticao, fold externo), com busca interna completa.
As tarefas rodam em processos que sao reciclados a cada N tarefas: a
ClusRegressionWisard vaza memoria e o vazamento morre com o processo.

Fail-fast: a primeira excecao em qualquer tarefa e impressa com o traceback
do processo de trabalho, as demais tarefas sao canceladas e o programa sai
com codigo 1. Resultados ja concluidos ficam salvos (um arquivo por modelo em
<saida>/resultados/ e <saida>/predicoes/) e a execucao retoma de onde parou
quando o comando e repetido. Cada linha guarda o hash da configuracao DAQUELE
modelo: mudar a grade da ReW nao invalida os baselines; resultados de um
modelo cuja configuracao mudou nao sao misturados (o programa para e diz
quais arquivos apagar).
"""
from __future__ import annotations

from . import worker  # noqa: F401  (define as variaveis de threads antes do numpy)

import argparse
import json
import logging
import multiprocessing as mp
import sys
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .analysis import flatten, summary_table
from .config import Config, load_config
from .data import load_ames
from .models import build_specs, inherited_context
from .protocol import Split, make_splits

log = logging.getLogger("wnn_ames")

DIR_RESULTADOS = "resultados"
DIR_PREDICOES = "predicoes"


@dataclass
class Task:
    model: str
    split: Split
    context: dict[str, Any] | None = None

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.model, self.split.rep, self.split.fold)

    def args(self) -> tuple:
        return (self.model, self.split.rep, self.split.fold, self.split.train_idx.tolist(),
                self.split.test_idx.tolist(), self.context)


def _setup_logging(saida: Path) -> None:
    saida.mkdir(parents=True, exist_ok=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    arquivo = logging.FileHandler(saida / "execucao.log", encoding="utf-8")
    arquivo.setFormatter(fmt)
    log.addHandler(console)
    log.addHandler(arquivo)


def _load_done(saida: Path, cfg: Config, dados_hash: str) -> dict[tuple[str, int, int], dict]:
    feitos: dict[tuple[str, int, int], dict] = {}
    pasta = saida / DIR_RESULTADOS
    if not pasta.exists():
        return feitos
    desatualizados = []
    for caminho in sorted(pasta.glob("*.jsonl")):
        modelo = caminho.stem
        if modelo not in cfg.modelos:
            log.warning(f"{caminho} nao corresponde a nenhum modelo da configuracao; ignorado")
            continue
        esperado = cfg.model_hash(modelo)
        with caminho.open(encoding="utf-8") as f:
            linhas = [json.loads(linha) for linha in f if linha.strip()]
        if any(r.get("config_hash") != esperado or r.get("dados_hash") != dados_hash for r in linhas):
            desatualizados.append(modelo)
            continue
        for r in linhas:
            feitos[(r["modelo"], r["rep"], r["fold"])] = r
    if desatualizados:
        arquivos = "\n".join(f"  {saida / d / (m + '.jsonl')}" for m in desatualizados for d in (DIR_RESULTADOS, DIR_PREDICOES))
        raise SystemExit(
            "ERRO: a configuracao (ou os dados) destes modelos mudou desde que os resultados foram gravados: "
            f"{desatualizados}.\nPara recalcular so eles, apague manualmente:\n{arquivos}\n"
            "(a CReW herda da ReW: se a ReW mudou, a CReW tambem aparece aqui). "
            "Ou use outra pasta de saida (--saida).")
    return feitos


def _params_str(params: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in params.items()) or "-"


def _abort(ex: ProcessPoolExecutor) -> None:
    # pega os processos ANTES do shutdown (ele zera ex._processes)
    processos = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for proc in processos:
        if proc.is_alive():
            proc.terminate()


def _record(res: dict, saida: Path, cfg: Config, dados_hash: str) -> dict:
    modelo = res["modelo"]
    pred = res.pop("_pred")
    (saida / DIR_PREDICOES).mkdir(parents=True, exist_ok=True)
    (saida / DIR_RESULTADOS).mkdir(parents=True, exist_ok=True)
    with (saida / DIR_PREDICOES / f"{modelo}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"modelo": modelo, "rep": res["rep"], "fold": res["fold"], **pred}) + "\n")
    res.update(config_hash=cfg.model_hash(modelo), dados_hash=dados_hash,
               concluido_em=datetime.now().isoformat(timespec="seconds"))
    with (saida / DIR_RESULTADOS / f"{modelo}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


class _ETA:
    """Tempo restante: duracao media de cada modelo (medida no processo de trabalho)
    vezes as tarefas que faltam desse modelo, dividido pelo numero de processos."""

    def __init__(self, tasks: list[Task], workers: int):
        self.faltam = Counter(t.model for t in tasks)
        self.duracoes: dict[str, list[float]] = defaultdict(list)
        self.workers = max(1, workers)

    def update(self, res: dict) -> float:
        self.faltam[res["modelo"]] -= 1
        self.duracoes[res["modelo"]].append(res["tempo_busca_s"] + res["tempo_treino_s"] + res["tempo_predicao_s"])
        todas = [d for v in self.duracoes.values() for d in v]
        geral = sum(todas) / len(todas)
        segundos = sum(n * (sum(self.duracoes[m]) / len(self.duracoes[m]) if self.duracoes[m] else geral)
                       for m, n in self.faltam.items())
        return segundos / self.workers / 60


def _progress_line(i: int, total: int, res: dict, minutos_restantes: float) -> str:
    extra = ""
    if res.get("familia") == "wnn":
        extra = f"  sem voto {res['sem_voto_teste']}/{res['n_teste']}"
    return (f"[{i:>4}/{total}] {res['modelo']:<22s} rep {res['rep']:>2} fold {res['fold']}  "
            f"RMSE {res['rmse']:.4f}  {_params_str(res['params'])}  busca {res['tempo_busca_s']:.1f}s  "
            f"treino {res['tempo_treino_s']:.2f}s{extra}  faltam ~{minutos_restantes:.0f} min")


def _run_phase(nome: str, tasks: list[Task], args_init: tuple, workers: int, max_tasks: int,
               saida: Path, cfg: Config, dados_hash: str, serial: bool) -> list[dict]:
    if not tasks:
        log.info(f"{nome}: nada a fazer (tudo concluido)")
        return []
    log.info(f"{nome}: {len(tasks)} tarefas, {1 if serial else workers} processo(s)")
    eta = _ETA(tasks, 1 if serial else workers)
    saidas = []
    if serial:
        worker.init_worker(*args_init)
        for i, t in enumerate(tasks, 1):
            res = _record(worker.work(*t.args()), saida, cfg, dados_hash)
            saidas.append(res)
            log.info(_progress_line(i, len(tasks), res, eta.update(res)))
        return saidas

    ctx = mp.get_context("spawn")
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=max_tasks,
                             initializer=worker.init_worker, initargs=args_init)
    try:
        futures = {ex.submit(worker.work, *t.args()): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            try:
                res = fut.result()
            except BaseException as exc:  # inclui erros de inicializacao do processo
                detalhe = "".join(traceback.format_exception(exc))
                log.error(f"FALHA na tarefa {t.key}:\n{detalhe}")
                _abort(ex)
                raise SystemExit(1) from None
            res = _record(res, saida, cfg, dados_hash)
            saidas.append(res)
            log.info(_progress_line(i, len(tasks), res, eta.update(res)))
    except KeyboardInterrupt:
        log.error("interrompido pelo usuario; resultados ja concluidos foram salvos")
        _abort(ex)
        raise SystemExit(130) from None
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    return saidas


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Experimento ReW/ClusReW x baselines no Ames Housing")
    ap.add_argument("--config", required=True, help="arquivo TOML (ex.: configs/experimento.toml)")
    ap.add_argument("--dados", help="caminho do CSV (sobrepoe [dados].caminho)")
    ap.add_argument("--saida", help="pasta de resultados (sobrepoe [execucao].saida)")
    ap.add_argument("--workers", type=int, help="processos em paralelo (sobrepoe [execucao].workers)")
    ap.add_argument("--workers-crew", type=int, help="processos na fase da CReW (sobrepoe [execucao].workers_crew)")
    ap.add_argument("--serial", action="store_true", help="roda tudo no processo principal (depuracao)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    saida = Path(args.saida or cfg.execucao.saida)
    _setup_logging(saida)
    workers = args.workers or cfg.execucao.workers
    workers_crew = args.workers_crew or cfg.execucao.workers_crew or workers
    caminho_dados = str(Path(args.dados or cfg.dados.caminho).resolve())

    log.info(f"configuracao: {cfg.origem}")
    data = load_ames(caminho_dados, cfg.dados.remover_area_acima_de)
    for linha in data.log:
        log.info(f"dados | {linha}")
    dados_hash = worker.data_fingerprint(data)
    specs = build_specs(cfg.modelos, data.numeric, data.categorical, cfg.wnn.sem_voto)  # valida antes de rodar

    p = cfg.protocolo
    splits = make_splits(data.n, p.folds, p.repeticoes, p.semente)
    log.info(f"protocolo: {p.repeticoes} x {p.folds}-fold externo ({len(splits)} folds), "
             f"{p.folds_internos}-fold interno, semente {p.semente}")

    feitos = _load_done(saida, cfg, dados_hash)
    if feitos:
        log.info(f"retomando: {len(feitos)} tarefas ja concluidas em {saida / DIR_RESULTADOS}")
    args_init = (str(Path(args.config).resolve()), caminho_dados, cfg.dados.remover_area_acima_de, dados_hash)

    fase1 = [m for m, s in specs.items() if s.parent is None]
    fase2 = [m for m, s in specs.items() if s.parent is not None]
    tarefas1 = [Task(m, s) for m in fase1 for s in splits if (m, s.rep, s.fold) not in feitos]
    for r in _run_phase("fase 1", tarefas1, args_init, workers, cfg.execucao.tarefas_por_processo,
                        saida, cfg, dados_hash, args.serial):
        feitos[(r["modelo"], r["rep"], r["fold"])] = r

    tarefas2 = []
    for m in fase2:
        pai = specs[m].parent
        for s in splits:
            if (m, s.rep, s.fold) in feitos:
                continue
            escolhido = feitos[(pai, s.rep, s.fold)]["params"]
            tarefas2.append(Task(m, s, inherited_context(specs[pai], escolhido)))
    # CReW vaza memoria: um processo novo por tarefa (e, se preciso, menos processos em paralelo)
    for r in _run_phase("fase 2 (CReW)", tarefas2, args_init, workers_crew, 1,
                        saida, cfg, dados_hash, args.serial):
        feitos[(r["modelo"], r["rep"], r["fold"])] = r

    atuais = [r for (m, _, _), r in feitos.items() if m in specs]
    df = flatten(atuais)
    df.to_csv(saida / "resultados.csv", index=False, encoding="utf-8")
    log.info(f"resultados por fold: {saida / 'resultados.csv'}")

    resumo = summary_table(df)
    resumo.to_csv(saida / "resumo.csv", encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        log.info("resumo (media sobre os folds externos):\n" + resumo.to_string())


if __name__ == "__main__":
    main()
