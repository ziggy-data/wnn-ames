# wnn-ames/experimentos/reproducoes_wisardpkg.py
"""Reproducoes minimas dos comportamentos da wisardpkg (develop, c51b395) relatados em
docs/relatos-wisardpkg.md. Cada linha impressa traz o valor obtido e o esperado.

    python experimentos/reproducoes_wisardpkg.py
"""
import base64
import gc
import json
import os
import time

import numpy as np
import wisardpkg as wp

try:
    import psutil
except ImportError:  # so o item 6 precisa
    psutil = None


def rew(n_bits: int, tupla: int, amostras, ys, **kw):
    modelo = wp.RegressionWisard(tupla, mapping=list(range(n_bits)), **kw)
    modelo.train(wp.DataSet(amostras, [float(v) for v in ys]))
    return modelo


def prever(modelo, amostras):
    return modelo.predict(wp.DataSet(amostras))


def main() -> None:
    print("wisardpkg", wp.__version__)

    # 1. Median: indice errado e NaN quando nenhuma RAM conhece o endereco
    treino = [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]]  # 3 RAMs de 2 bits
    ys = [10, 30, 35]                                                    # medias no endereco 11: 25, 20, 10
    print("1a Median de [25, 20, 10]:", prever(rew(6, 2, treino, ys, mean=wp.Median()), [[1] * 6]), "(esperado 20)")
    n = 200
    for nome, media in (("Median", wp.Median()), ("SimpleMean", wp.SimpleMean())):
        print(f"1b {nome}, nenhuma RAM conhece o endereco:",
              prever(rew(n, 2, [[1] * n], [12.0], mean=media), [[0] * n]), "(as demais medias devolvem 0.0)")

    # 2. GeometricMean: o produto das medias estoura antes da raiz
    n = 700  # 350 RAMs
    print("2  GeometricMean de 350 RAMs com media 12:",
          prever(rew(n, 2, [[1] * n], [12.0], mean=wp.GeometricMean()), [[1] * n]), "(esperado 12)")

    # 3. ExponentialMean: a soma comeca em 1
    print("3  ExponentialMean de uma RAM com media 0.5:",
          prever(rew(2, 2, [[1, 1]], [0.5], mean=wp.ExponentialMean()), [[1, 1]]), "(esperado 0.5)")

    # 4. tupla > 64: o bit 65 nao entra no endereco (unsigned long long)
    a, b = [0] * 65, [0] * 64 + [1]
    print("4  tupla 65, entradas que diferem so no bit 65:", prever(rew(65, 65, [a, b], [10.0, 20.0]), [a, b]),
          "(esperado [10, 20], ou erro)")

    # 5. ignoreZero=True vira minZero = 1 e descarta os enderecos so com UNS
    zeros, uns = [0, 0, 0, 0], [1, 1, 1, 1]
    print("5  ignoreZero=True, treino 0000->10 e 1111->20:",
          prever(rew(4, 4, [zeros, uns], [10.0, 20.0], ignoreZero=True), [zeros, uns]), "(esperado [0.0, 20.0])")
    print("   minOne=1, mesmo treino:", prever(rew(4, 4, [zeros, uns], [10.0, 20.0], minOne=1), [zeros, uns]))

    # 6. ClusRegressionWisard nao libera as RegressionWisard internas
    if psutil is None:
        print("6  (instale psutil para medir a memoria)")
    else:
        rng = np.random.default_rng(0)
        bits = rng.integers(0, 2, (1000, 4000)).astype(np.uint8)
        enchimento = bytes([(-bits.shape[1]) % 8])
        linhas = [base64.b64encode(enchimento + r.tobytes()).decode("ascii")
                  for r in np.packbits(bits, axis=1, bitorder="big")]
        alvo = [float(v) for v in 10 + rng.random(1000)]
        proc = psutil.Process(os.getpid())
        mapa = list(range(4000))
        for nome, criar in (("RegressionWisard", lambda: wp.RegressionWisard(20, mapping=mapa)),
                            ("ClusRegressionWisard", lambda: wp.ClusRegressionWisard(20, 0.0, 100, 5, mapping=mapa))):
            gc.collect()
            antes = proc.memory_info().rss
            for _ in range(5):
                modelo = criar()
                modelo.train(wp.DataSet(linhas, alvo))
                del modelo
                gc.collect()
            print(f"6  {nome}: memoria depois de 5 ciclos criar/treinar/apagar: "
                  f"+{(proc.memory_info().rss - antes) / 2**20:.0f} MB")

    # 7. mapeamento padrao semeado por time(NULL)
    dados = wp.DataSet([[1, 0] * 16, [0, 1] * 16], [1.0, 2.0])
    time.sleep(1.0 - (time.time() % 1.0) + 0.05)   # comeca no inicio de um segundo
    m1 = wp.RegressionWisard(8)
    m1.train(dados)
    m2 = wp.RegressionWisard(8)
    m2.train(dados)
    time.sleep(1.1)
    m3 = wp.RegressionWisard(8)
    m3.train(dados)
    mapa = [json.loads(m.json())["mapping"] for m in (m1, m2, m3)]
    print("7  criar+treinar duas vezes no mesmo segundo -> mesmo mapeamento:", mapa[0] == mapa[1],
          "| um segundo depois:", mapa[0] == mapa[2], "(esperado False, False)")
    rng = np.random.default_rng(1)
    cluster = wp.ClusRegressionWisard(8, 0.9, 1, 6)
    cluster.train(wp.DataSet(rng.integers(0, 2, (300, 64)).tolist(), [float(v) for v in 10 * rng.random(300)]))
    internas = json.loads(cluster.json())["data"]
    print(f"7b ClusRegressionWisard: {len(internas)} RegressionWisard internas, "
          f"{len({json.dumps(r['mapping']) for r in internas})} mapeamento(s) distinto(s)")

    # 8. getVotes existe no C++ mas nao e exposto em Python
    print("8  RegressionWisard tem getVotes em Python:", hasattr(wp.RegressionWisard(4), "getVotes"))


if __name__ == "__main__":
    main()
