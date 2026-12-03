<!-- wnn-ames/docs/relatos-wisardpkg.md -->
# Relatos para a wisardpkg (rascunhos)

Comportamentos da `wisardpkg` (branch develop, commit `c51b395`, versão 2.0.0a7) encontrados neste
trabalho, prontos para virar issues em <https://github.com/IAZero/wisardpkg/issues> ou para levar à
Profa. Priscila. **Nada foi enviado.** Cada item tem a reprodução mínima em
`experimentos/reproducoes_wisardpkg.py` (saída abaixo: Linux, Python 3.13, gcc 13) e o trecho do fonte
onde está a causa, conferido no commit `c51b395`. No Windows (Python 3.14.3, MSVC 14.52) a saída é a
mesma em todos os itens, menos o tamanho do vazamento do item 6: +110 MB em vez de +57 MB (o alocador
de memória é outro).

Os textos das issues estão em inglês, como o repositório da biblioteca. Os itens 1, 5 e 6 afetam
diretamente quem usa ReW/ClusReW; os demais são casos de borda.

**Versão para publicar (03/12/2026):** `docs/issues-wisardpkg/`, uma issue por arquivo, cada uma com uma
reprodução que roda sozinha (sem o código deste projeto, que os mantenedores não veem) e a saída obtida
ao rodá-la. É o passo 5 dos próximos passos aprovados. O repositório da biblioteca não tinha nenhuma
issue até essa data, e o `develop` continuava em `c51b395`.

```text
$ python experimentos/reproducoes_wisardpkg.py
wisardpkg 2.0.0a7
1a Median de [25, 20, 10]: [25.0] (esperado 20)
1b Median, nenhuma RAM conhece o endereco: [nan] (as demais medias devolvem 0.0)
1b SimpleMean, nenhuma RAM conhece o endereco: [0.0] (as demais medias devolvem 0.0)
2  GeometricMean de 350 RAMs com media 12: [inf] (esperado 12)
3  ExponentialMean de uma RAM com media 0.5: [0.9740769841801067] (esperado 0.5)
4  tupla 65, entradas que diferem so no bit 65: [15.0, 15.0] (esperado [10, 20], ou erro)
5  ignoreZero=True, treino 0000->10 e 1111->20: [10.0, 0.0] (esperado [0.0, 20.0])
   minOne=1, mesmo treino: [0.0, 20.0]
6  RegressionWisard: memoria depois de 5 ciclos criar/treinar/apagar: +0 MB
6  ClusRegressionWisard: memoria depois de 5 ciclos criar/treinar/apagar: +57 MB
7  criar+treinar duas vezes no mesmo segundo -> mesmo mapeamento: True | um segundo depois: False (esperado False, False)
7b ClusRegressionWisard: 6 RegressionWisard internas, 1 mapeamento(s) distinto(s)
8  RegressionWisard tem getVotes em Python: False
```

---

## 1. `Median()` returns the wrong element, NaN, or reads out of bounds

**Where:** `src/models/regressionwisard/meanfunctions.cc`, `Median::calculate` (lines 81–95).

- Every RAM enters the vector, including RAMs that never saw the address:
  `outputRams[i][1] / outputRams[i][0]` is `0/0 = NaN`, and `std::sort` with NaN has an unspecified
  order. When no RAM knows the address, `Median` returns NaN, while every other mean returns `0.0`.
- Off-by-one indices: for odd sizes it reads `means[(n-1)/2 + 1]` instead of `means[(n-1)/2]`, so the
  median of `[25, 20, 10]` is 25; for even sizes it averages `means[n/2]` and `means[n/2+1]` instead of
  `means[n/2-1]` and `means[n/2]`. With 1 or 2 RAMs both branches read past the end of the vector.

**Suggested fix:** skip RAMs whose counter is 0 (as `GeometricMean` and `ExponentialMean` do), return
0 when none is left, and use the usual indices.

## 2. `GeometricMean()` overflows to `inf` with a few hundred RAMs

**Where:** `GeometricMean::calculate` (lines 194–211) multiplies the per-RAM means
(`gmean *= amean`) and only takes the root at the end (`pow(gmean, 1.0/counter)`). With targets around
12, the product passes `DBL_MAX` at about 286 RAMs; with 350 RAMs the prediction is `inf` instead of 12.

**Suggested fix:** accumulate logarithms: `exp(sum(log(amean)) / counter)`.

## 3. `ExponentialMean()` starts the sum at 1

**Where:** `ExponentialMean::calculate` (line 233) initializes `double emean = 1;`, so it returns
`log((1 + sum(exp(m_i))) / c)`. A single RAM with mean 0.5 predicts `log(1 + e^0.5) = 0.974`. The bias
is negligible when `exp(m_i)` is large, but not for targets near 0 or negative.

**Suggested fix:** `double emean = 0;`.

## 4. `RegressionWisard` accepts address sizes above 64 and ignores the extra bits

**Where:** `src/models/regressionwisard/regressionram.cc`, `getIndex` (lines 111–126), builds the
address in an `unsigned long long` (`addr_t`) with `p *= 2`. After 64 bits `p` wraps to 0, so bit 65
and the following ones never change the address: with `addressSize = 65`, two inputs that differ only
in the last bit share the address and both predict their mean (15). The only check on the address size
is the lower bound in `regressionwisard.cc:233` ("The address size cann't be lesser than 2!").

The classification RAM already has the guard: `checkLimitAddressSize` in `src/models/wisard/ram.cc`
(lines 155–161) throws "The base power to addressSize passed the limit of 2^64!" for base 2 and
`addressSize > 64`. (By reading the code, its second branch, for base ≠ 2, compares an `addr_t` with
the largest `addr_t` and can never be true. Not tested.)

**Suggested fix:** call the same check from the `RegressionRAM` constructor.

## 5. `ignoreZero=True` means opposite things in classification and regression

**Where:** `src/wrappers/regressionwisardwrapper.cc:48` and `clusregressionwisardwrapper.cc:49`:
`minZero = ignoreZero ? 1 : minZero;`. In `RegressionRAM::getIndex` an address is skipped when the
number of zeros is below `minZero` (`(mapping.size() - countOne) < minZero`), so `minZero = 1` skips
the address made only of **ones**. Trained with `0000 -> 10` and `1111 -> 20`, the model predicts
`[10, 0.0]`; `minOne = 1` gives `[0.0, 20]`.

In classification, `ignoreZero` skips address 0, the one made only of zeros (`ram.cc:25`, documented in
`docs/models/wisard.md`: "enable or disable the wisard to read the address zero in each RAM"). The
regression models have no page in `docs/`, and the wrapper's comment (`// TODO: Remove ignoreZero. Use
instead minZero = 1`) suggests the replacement was meant to be equivalent, which it is not.

**Suggested fix:** `minOne = ignoreZero ? 1 : minOne;` (matches the classification meaning), or
document the regression behavior and point to `minOne=1`.

## 6. `ClusRegressionWisard` leaks its internal `RegressionWisard`s

**Where:** `src/models/clusregressionwisard/clusregressionwisard.cc`: the member is
`std::map<int, RegressionWisard*> rews;`, filled with `new RegressionWisard(...)` (lines 48 and 223),
and the destructor (lines 54–56) only calls `rews.clear()`, which does not free the pointers. In the
reproduction, creating, training and deleting the model five times grows the process by 57 MB, while
the plain `RegressionWisard` does not grow. In our experiment (about 25 thousand input bits,
`limit=10`), the process grew by about 250 MB per trained model, even after `del` and `gc.collect()`.
In a hyperparameter search the only workaround is to fit each model in a fresh process.

**Suggested fix:** `delete` each pointer in the destructor (and in anything that replaces `rews`), or
store `std::unique_ptr<RegressionWisard>`.

## 7. The default mapping is seeded with `time(NULL)`

**Where:** `src/common/utils.cc:1–5`: `randint(min, max, isSeed=true)` calls `std::srand(time(NULL))`
and returns `min + rand() % (max - min + 1)`. The `RegressionWisard` constructor calls
`srand(randint(0, 100000))` (`regressionwisard.cc:55`), and the default mapping is built on the
first `train()` (`setRAMShuffle`, called at line 78) with `random_shuffle` (line 213), which draws
from `rand()`. So the mapping is a function of the clock second:

- two models, each created and trained within the same second, get the same mapping (the usual pattern
  inside a cross-validation loop or a hyperparameter search);
- the internal models of a `ClusRegressionWisard` are created during `train()` (line 223) and usually
  get the same mapping as well (6 internal models, 1 distinct mapping in the reproduction), which
  removes part of the diversity the clustering is meant to add;
- on Windows, `RAND_MAX` is 32767, so `randint(0, 100000)` never exceeds 32767.

Passing `mapping=` avoids it for `RegressionWisard`; for `ClusRegressionWisard`, `mapping=` goes to
every internal model, so they still share one mapping.

**Suggested fix:** build the mapping with a `std::mt19937` (already used in
`src/mapping/randommapping.cc`), with an optional `seed` keyword, and give each internal model of a
`ClusRegressionWisard` its own draw.

## 8. `getVotes` is not exposed in Python

`RegressionWisard::getVotes` (`regressionwisard.cc:107–114`) returns, for each RAM, how many training
samples hit the input's address, but it is not bound in `src/wisard_bind.cc` (lines 240–246 bind only
the constructors, `train` and `setMeanFunc` for this class). From Python, the only sign that no RAM
voted is the `0.0` prediction, which is ambiguous when 0 is a valid target. Binding `getVotes` (or
returning NaN for "no vote", as an option) would make it explicit.
