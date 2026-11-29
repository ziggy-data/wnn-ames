# wnn-ames/wnn_ames/pool.py
"""Execucao paralela de tarefas em processos reciclados.

As tarefas sao divididas em lotes de ate `por_processo`. Cada lote roda num
ProcessPoolExecutor proprio, com UM processo, encerrado quando o lote termina:
o processo morre junto e leva o vazamento de memoria da ClusReW. Ate `processos`
lotes rodam ao mesmo tempo.

Por que nao `ProcessPoolExecutor(max_tasks_per_child=N)`: no Python 3.14 o
executor nao repoe o processo que atinge o limite e a execucao fica parada para
sempre, sem erro (CPython gh-115634; reproduzido no 3.14.3/Windows e no
3.14.6/Linux; o 3.13 funciona). Aqui nenhum executor precisa repor processo.

Fail-fast:
- excecao numa tarefa ou no inicializador do processo -> TarefaFalhou, com o
  traceback do processo de trabalho;
- processo que morre no meio do lote (falta de memoria, falha no C++) -> o
  executor acusa BrokenProcessPool -> TarefaFalhou;
- vigia: lote com tarefa pendente e sem processo vivo por mais de `vigia_s`
  segundos -> ExecucaoTravada. Nao deveria acontecer; existe para que um
  travamento sem excecao nunca passe em silencio.
Em qualquer saida (fim normal, erro ou Ctrl+C) os processos sao encerrados.
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from multiprocessing.connection import wait as esperar_sentinelas
from typing import Any, TypeVar

T = TypeVar("T")

ESPERA_SAIDA_S = 30.0  # prazo para o processo de um lote concluido sair sozinho antes de ser terminado


class TarefaFalhou(RuntimeError):
    """Uma tarefa, ou o processo que a rodava, falhou."""

    def __init__(self, tarefa: Any, detalhe: str):
        super().__init__(f"falha na tarefa {tarefa!r}")
        self.tarefa = tarefa
        self.detalhe = detalhe


class ExecucaoTravada(RuntimeError):
    """Ha tarefa pendente, mas o processo que deveria roda-la nao existe mais."""


@dataclass
class _Lote:
    executor: ProcessPoolExecutor
    pendentes: set[Future] = field(default_factory=set)
    sem_processo_desde: float | None = None


def _processos(executor: ProcessPoolExecutor) -> list:
    # `_processes` e interno ao ProcessPoolExecutor; tem de ser lido antes do shutdown, que o esvazia
    return list((getattr(executor, "_processes", None) or {}).values())


def _tem_processo_vivo(executor: ProcessPoolExecutor) -> bool:
    return any(p.is_alive() for p in _processos(executor))


def _fechar(lote: _Lote, espera_s: float) -> None:
    """Encerra o executor do lote; processo que nao sai em `espera_s` segundos e terminado."""
    processos = _processos(lote.executor)
    lote.executor.shutdown(wait=False, cancel_futures=True)
    vivos = [p for p in processos if p.exitcode is None]
    if vivos and espera_s > 0:
        esperar_sentinelas([p.sentinel for p in vivos], timeout=espera_s)
    for p in vivos:
        if p.exitcode is None:
            p.terminate()


def verificar_travamento(lotes: dict[int, _Lote], agora: float, vigia_s: float,
                         processo_vivo: Callable[[Any], bool] = _tem_processo_vivo) -> None:
    """ExecucaoTravada se algum lote tem tarefa pendente e esta sem processo vivo ha mais de `vigia_s`."""
    for numero, lote in lotes.items():
        if not lote.pendentes or processo_vivo(lote.executor):
            lote.sem_processo_desde = None
            continue
        if lote.sem_processo_desde is None:
            lote.sem_processo_desde = agora
        elif agora - lote.sem_processo_desde > vigia_s:
            raise ExecucaoTravada(
                f"o lote {numero} tem {len(lote.pendentes)} tarefa(s) pendente(s) e nenhum processo vivo "
                f"ha {agora - lote.sem_processo_desde:.0f} s: a execucao travou")


def executar(tarefas: Sequence[T], funcao: Callable[..., Any], argumentos: Callable[[T], tuple], *,
             processos: int, por_processo: int,
             inicializador: Callable[..., None] | None = None, args_inicializador: tuple = (),
             intervalo_s: float = 2.0, vigia_s: float = 60.0) -> Iterator[tuple[T, Any]]:
    """Roda `funcao(*argumentos(t))` para cada tarefa e devolve (tarefa, resultado) na ordem de conclusao.

    `funcao` e `inicializador` precisam ser importaveis por nome (os processos sao criados com
    'spawn'). Use dentro de `contextlib.closing(...)`: assim os processos sao encerrados mesmo
    se o laco parar no meio.
    """
    if processos < 1 or por_processo < 1:
        raise ValueError(f"processos e por_processo precisam ser >= 1 (vieram {processos} e {por_processo})")
    if intervalo_s <= 0 or vigia_s <= 0:
        raise ValueError("intervalo_s e vigia_s precisam ser > 0")
    lotes = deque(tarefas[i:i + por_processo] for i in range(0, len(tarefas), por_processo))
    return _executar(lotes, funcao, argumentos, processos, inicializador, args_inicializador, intervalo_s, vigia_s)


def _executar(fila: deque, funcao: Callable[..., Any], argumentos: Callable[[Any], tuple], processos: int,
              inicializador: Callable[..., None] | None, args_inicializador: tuple,
              intervalo_s: float, vigia_s: float) -> Iterator[tuple[Any, Any]]:
    contexto = mp.get_context("spawn")
    ativos: dict[int, _Lote] = {}
    origem: dict[Future, tuple[int, Any]] = {}
    numeros = itertools.count()

    def abrir_lotes() -> None:
        while fila and len(ativos) < processos:
            numero, grupo = next(numeros), fila.popleft()
            lote = _Lote(ProcessPoolExecutor(max_workers=1, mp_context=contexto,
                                             initializer=inicializador, initargs=args_inicializador))
            ativos[numero] = lote  # registrado antes de submeter: o finally encerra mesmo se o submit falhar
            for tarefa in grupo:
                futuro = lote.executor.submit(funcao, *argumentos(tarefa))
                lote.pendentes.add(futuro)
                origem[futuro] = (numero, tarefa)

    try:
        abrir_lotes()
        while origem:
            prontos, _ = wait(origem, timeout=intervalo_s, return_when=FIRST_COMPLETED)
            # sucessos primeiro: o que terminou bem e entregue (e gravado) antes de abortar
            for futuro in sorted(prontos, key=lambda f: f.exception() is not None):
                numero, tarefa = origem.pop(futuro)
                lote = ativos[numero]
                lote.pendentes.discard(futuro)
                erro = futuro.exception()
                if erro is not None:
                    raise TarefaFalhou(tarefa, "".join(traceback.format_exception(erro))) from erro
                yield tarefa, futuro.result()
                if not lote.pendentes:
                    _fechar(ativos.pop(numero), ESPERA_SAIDA_S)
            verificar_travamento(ativos, time.monotonic(), vigia_s)
            abrir_lotes()
    finally:
        for lote in ativos.values():
            _fechar(lote, 0)
