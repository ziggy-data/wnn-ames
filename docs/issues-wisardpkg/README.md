<!-- wnn-ames/docs/issues-wisardpkg/README.md -->
# Issues para a wisardpkg (prontas para publicar)

Passo 5 dos próximos passos aprovados (slide 11): reportar à wisardpkg os comportamentos encontrados.
Cada arquivo é uma issue para <https://github.com/IAZero/wisardpkg/issues/new>: o título está na
primeira linha e o corpo vem depois do `---`. As reproduções são independentes do projeto (só
`wisardpkg`; a 6 e a 7 usam também `numpy`/`psutil`) e a saída mostrada é a obtida ao rodá-las em
03/12/2026. Contexto em português e status em `docs/relatos-wisardpkg.md`.

Em 03/12/2026 o repositório não tinha nenhuma issue (aberta ou fechada) e o `develop` continuava
no commit `c51b395` (= tag `v2.0.0a7`), o mesmo analisado aqui.

| # | Issue |
|---|---|
| 1 | [RegressionWisard: Median() returns the wrong element, and NaN when no RAM has seen the address](1-median.md) |
| 2 | [RegressionWisard: GeometricMean() overflows to inf with a few hundred RAMs](2-geometricmean.md) |
| 3 | [RegressionWisard: ExponentialMean() starts the sum at 1](3-exponentialmean.md) |
| 4 | [RegressionWisard accepts addressSize > 64 and silently ignores the extra bits](4-address-size.md) |
| 5 | [RegressionWisard: ignoreZero=True skips the all-ones address (the opposite of Wisard)](5-ignorezero.md) |
| 6 | [ClusRegressionWisard leaks its internal RegressionWisard models](6-clusregression-leak.md) |
| 7 | [Default mapping is seeded with time(NULL): models created in the same second share it](7-time-seeded-mapping.md) |
| 8 | [Feature request: expose RegressionWisard.getVotes in Python](8-getvotes.md) |
