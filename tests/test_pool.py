# wnn-ames/tests/test_pool.py
"""Execucao paralela (wnn_ames/pool.py): reciclagem de processos e fail-fast.

As funcoes que rodam nos processos ficam no nivel do modulo: com 'spawn' elas
sao importadas por nome no processo novo.
"""
import multiprocessing as mp
import os
import time
from collections import Counter
from contextlib import closing

import pytest

from wnn_ames import pool


def _pid(i):
    return os.getpid()


def _falha_na_3(i):
    if i == 3:
        raise ValueError(f"falha proposital na tarefa {i}")
    return i


def _morre(i):
    os._exit(7)  # simula o processo morto por falta de memoria ou por falha no C++


def _inicializador_quebrado():
    raise RuntimeError("inicializador quebrado")


def _args(i):
    return (i,)


def _rodar(tarefas, funcao, **kw):
    with closing(pool.executar(tarefas, funcao, _args, **kw)) as resultados:
        return list(resultados)


def _sem_processos_filhos(limite_s=10.0):
    fim = time.monotonic() + limite_s
    while mp.active_children() and time.monotonic() < fim:
        time.sleep(0.1)
    return not mp.active_children()


def test_todas_terminam_e_cada_processo_roda_no_maximo_por_processo():
    # 10 tarefas, 4 por processo e 2 em paralelo: com max_tasks_per_child=4 o Python 3.14 trava aqui
    resultados = _rodar(range(10), _pid, processos=2, por_processo=4)
    assert sorted(t for t, _ in resultados) == list(range(10))
    tarefas_por_pid = Counter(pid for _, pid in resultados)
    assert len(tarefas_por_pid) == 3          # lotes de 4 + 4 + 2, um processo novo por lote
    assert max(tarefas_por_pid.values()) <= 4
    assert _sem_processos_filhos()


def test_excecao_na_tarefa_aborta_com_o_traceback_do_processo():
    with pytest.raises(pool.TarefaFalhou) as erro:
        _rodar(range(6), _falha_na_3, processos=2, por_processo=2)
    assert erro.value.tarefa == 3
    assert "falha proposital na tarefa 3" in erro.value.detalhe
    assert _sem_processos_filhos()


def test_processo_que_morre_aborta_em_vez_de_travar():
    inicio = time.monotonic()
    with pytest.raises(pool.TarefaFalhou) as erro:
        _rodar(range(3), _morre, processos=1, por_processo=3)
    assert "BrokenProcessPool" in erro.value.detalhe
    assert time.monotonic() - inicio < 30
    assert _sem_processos_filhos()


def test_falha_no_inicializador_aborta():
    with pytest.raises(pool.TarefaFalhou):
        _rodar(range(2), _pid, processos=1, por_processo=2, inicializador=_inicializador_quebrado)
    assert _sem_processos_filhos()


def test_parametros_invalidos_falham_na_chamada():
    with pytest.raises(ValueError):
        pool.executar([1], _pid, _args, processos=0, por_processo=1)
    with pytest.raises(ValueError):
        pool.executar([1], _pid, _args, processos=1, por_processo=0)


class _ExecutorFalso:
    _processes = {}


def _lotes_com_pendencia():
    return {0: pool._Lote(_ExecutorFalso(), pendentes={object()})}


def test_vigia_aborta_lote_pendente_sem_processo_vivo():
    lotes = _lotes_com_pendencia()
    morto = lambda executor: False  # noqa: E731
    pool.verificar_travamento(lotes, agora=100.0, vigia_s=60, processo_vivo=morto)   # comeca a contar
    pool.verificar_travamento(lotes, agora=150.0, vigia_s=60, processo_vivo=morto)   # 50 s: ainda tolera
    with pytest.raises(pool.ExecucaoTravada, match="nenhum processo vivo"):
        pool.verificar_travamento(lotes, agora=161.0, vigia_s=60, processo_vivo=morto)


def test_vigia_zera_a_contagem_quando_ha_processo_vivo():
    lotes = _lotes_com_pendencia()
    pool.verificar_travamento(lotes, 100.0, 60, processo_vivo=lambda executor: False)
    pool.verificar_travamento(lotes, 150.0, 60, processo_vivo=lambda executor: True)
    assert lotes[0].sem_processo_desde is None
    pool.verificar_travamento(lotes, 300.0, 60, processo_vivo=lambda executor: False)  # recomeca, nao aborta
    assert lotes[0].sem_processo_desde == 300.0
