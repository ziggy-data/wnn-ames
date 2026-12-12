<!-- wnn-ames/README.md -->
# Redes neurais sem peso para regressão tabular — Ames Housing

Trabalho individual da disciplina de Redes Neurais Sem Peso (PESC/COPPE/UFRJ),
Profa. Priscila Machado Vieira Lima. Autor: Reinaldo A. Simoes (rsimoes@cos.ufrj.br).

Compara a **Regression WiSARD (ReW)** e a **ClusRegression WiSARD (ClusReW)**
da `wisardpkg` (branch develop) com modelos com pesos na previsão de
`log(SalePrice)` do Ames Housing, e mede o efeito da binarização.

Perguntas da proposta:

1. ReW e ClusReW competem com modelos com pesos em dados tabulares?
2. Qual é o custo de treino e de inferência de cada modelo?
3. Qual é o impacto da binarização (termômetro linear × termômetro por quantis × one-hot)?

## Estrutura

```
wnn-ames/
├── .github/workflows/testes.yml  # CI: ruff, pytest e notebook no Windows (3.14) e no Linux (3.13)
├── configs/
│   ├── experimento.toml   # experimento completo (10 x 5-fold, grades completas)
│   ├── proximos_passos.toml # próximos passos aprovados (slide 11) no protocolo completo
│   ├── parkinsons.toml    # confirmação dos passos 1 e 3 no Parkinson's Telemonitoring (UCI)
│   ├── trabalhos_futuros.toml # extensões da ReW no protocolo completo (mesmos folds)
│   └── rapido.toml        # teste do ambiente em ~1 min (números NÃO vão para o relatório)
├── data/LEIA-ME.md        # onde colocar o CSV do Kaggle
├── docs/
│   ├── roteiro.md         # plano: reproduzir e estender o artigo da ReW (fases e andamento)
│   ├── resumo-extensoes.md # resumo de tudo o que veio depois da entrega
│   ├── protocolo-artigo.md # o protocolo do artigo no Ames
│   ├── trabalhos-futuros.md # triagens e protocolo completo dos trabalhos futuros
│   ├── online.md          # aprendizado online (prequencial)
│   ├── proximos-passos.md # próximos passos aprovados: triagem e protocolo completo
│   ├── confirmacao-parkinsons.md # os passos 1 e 3 fora do Ames
│   ├── apresentacao.md    # a apresentação de 10 minutos, o retorno da professora e os especialistas
│   ├── relatos-wisardpkg.md # relatos da wisardpkg: contexto e status
│   └── issues-wisardpkg/  # as 8 issues prontas para publicar (reproduções independentes)
├── experimentos/          # scripts exploratórios: protocolo do artigo, triagens, online,
│                          #   conferência da ReW em numpy, reproduções dos relatos, comparação
├── notebooks/relatorio.ipynb
├── results/               # execuções versionadas: a de referência do relatório (experimento/) e as
│                          #   que a apresentação usa (as outras ficam fora do git)
├── tests/                 # pytest: dados, configuração, binarização, wrappers da wisardpkg, estatística,
│                          #         execução paralela (pool e ponta a ponta) e funções da triagem
├── wnn_ames/
│   ├── data.py            # carga e limpeza (aceita o CSV do De Cock e o train.csv do Kaggle)
│   ├── preprocess.py      # imputação + indicadores + one-hot, ajustados só no treino do fold
│   ├── binarize.py        # termômetros linear e por quantis, one-hot por quantis, bits por importância
│   ├── wnn.py             # wrappers fail-fast da ReW e da ClusReW (mapeamento com semente)
│   ├── rew.py             # ReW em numpy: mesmas predições da wisardpkg, votos, leave-one-out, treino incremental
│   ├── extensoes.py       # calibração LOO, comitê, Ridge + ReW nos resíduos, boosting, ClusReW própria
│   ├── models.py          # modelos comparados e grades de hiperparâmetros
│   ├── protocol.py        # CV repetida + busca interna + métricas
│   ├── stats.py           # t corrigido de Nadeau-Bengio, Holm, Friedman/Nemenyi
│   ├── run.py             # execução paralela, fail-fast, retomada por modelo
│   ├── pool.py            # processos reciclados a cada N tarefas, fail-fast e vigia de travamento
│   ├── worker.py          # código dos processos de trabalho
│   └── analysis.py        # tabelas, testes e figuras (usado também pelo notebook)
├── pyproject.toml         # pacote (pip install -e .), pytest e ruff
├── requirements.txt       # dependências
├── requirements-lock.txt  # versões exatas que reproduziram os resultados (usar com -c)
└── CHANGELOG.md           # histórico de mudanças
```

## Instalação no Windows (PowerShell)

Testado com Python 3.14 (Windows 11) e 3.13 (Linux). O venv fica na pasta do projeto, em
`.venv` (o git ignora); se o projeto estiver no OneDrive, crie o venv fora dele.

```powershell
cd <pasta do projeto>\wnn-ames
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --only-binary=:all: -r requirements.txt -c requirements-lock.txt
```

O `-c requirements-lock.txt` fixa as versões exatas que reproduziram os resultados (o arquivo
explica como atualizar). O `--only-binary=:all:` faz o pip parar na hora se não houver pacote
pronto (wheel) para a sua versão do Python, em vez de tentar compilar do fonte por minutos.
Se o `Activate.ps1` for bloqueado: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

A `wisardpkg` é compilada a partir do fonte e precisa do compilador C++ do Visual Studio Build
Tools (a instalação pede permissão de administrador):

```powershell
winget install --id Microsoft.VisualStudio.BuildTools -e --source winget --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

O commit fixado é o mesmo da branch develop usada na disciplina (`c51b395`, versão 2.0.0a7):

```powershell
pip install --no-build-isolation "wisardpkg @ https://github.com/IAZero/wisardpkg/archive/c51b395c0e85ae007bb7f8699515a3136356ef65.zip"
python -c "import wisardpkg; print(wisardpkg.__version__)"
```

O `--no-build-isolation` exige `pybind11` e `setuptools` já instalados (estão no
`requirements.txt`).

Por fim, instale o próprio projeto em modo editável (o código continua nesta pasta; editar
não exige reinstalar):

```powershell
pip install --no-build-isolation --no-deps -e .
```

**Alternativa: Colab.** Envie a pasta do projeto (ou clone do seu GitHub) e rode
`!pip install pybind11 && pip install --no-build-isolation git+https://github.com/IAZero/wisardpkg.git@c51b395c0e85ae007bb7f8699515a3136356ef65`
antes dos comandos abaixo.

## Resultados já incluídos

`results/experimento/` traz a execução de referência completa (450 resultados = 9 modelos × 50 folds),
e o notebook `notebooks/relatorio.ipynb` já vem executado sobre ela (versão HTML:
`jupyter nbconvert --to html notebooks/relatorio.ipynb`).
Para analisar ou abrir o notebook não é preciso o CSV nem a wisardpkg.

Também estão no git as execuções que a apresentação de 10 minutos usa: `results/proximos_passos_protocolo/`
(as propostas no Ames), `results/parkinsons/` e `results/parkinsons_grade_maior/` (a confirmação no
Parkinson's), `results/triagem_trabalhos_futuros/` (as calibrações), `results/triagem_especialistas/`
(os especialistas nas pontas) e `results/estatisticas_apresentacao/` (estatísticas dos folds e desvios
padrão, de `experimentos/estatisticas_apresentacao.py`). Detalhes em `docs/apresentacao.md`.

Para rodar de novo na sua máquina, use outra pasta e aponte o notebook para ela:

```powershell
python -m wnn_ames.run --config configs/experimento.toml --workers 6 --saida results/experimento_local
```

e, no notebook, troque `PASTA = RAIZ / "results" / "experimento_local"`. O `execucao.log` da
execução de referência registra também a primeira rodada, interrompida para ampliar a grade das ReWs
(os baselines foram reaproveitados; as ReWs foram recalculadas com a grade final).

Com as versões do `requirements-lock.txt`, rodar de novo reproduz a execução de referência (Linux,
Python 3.13), com uma exceção: o XGBoost sorteia linhas e colunas (`subsample`, `colsample_bytree`)
com um gerador que, com a mesma semente, dá sequências diferentes no Linux e no Windows. O
experimento completo rodado no Windows (Python 3.14, em 29/11/2026) confirmou:

- os outros oito modelos escolheram os mesmos hiperparâmetros nos 50 folds e deram o mesmo RMSE
  até a 15ª casa decimal (ReW e ClusReW diferem só no último bit de algumas predições);
- o XGBoost passou de 0,11005 para 0,11038 de RMSE médio e escolheu outros hiperparâmetros em 1 dos
  50 folds; sem o sorteio, ele também sai igual nos dois sistemas;
- as 36 comparações do teste t corrigido com Holm chegaram às mesmas conclusões.

## Dados

Baixe o CSV de <https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset>
e salve como `data/AmesHousing.csv` (detalhes em `data/LEIA-ME.md`).

## Execução

```powershell
python -m pytest -q                                              # 38 testes, ~10 s
python -m ruff check .                                           # verificação do código
python -m wnn_ames.run --config configs/rapido.toml              # teste do ambiente, ~1 min
python -m wnn_ames.run --config configs/experimento.toml --workers 6
python -m wnn_ames.analysis results/experimento                  # resumo, testes e figuras
jupyter notebook notebooks/relatorio.ipynb                       # relatório
```

A cada push no `main` (e em pull requests), o GitHub Actions roda o ruff e os testes no Windows
com Python 3.14 e no Linux com Python 3.13, com as versões do `requirements-lock.txt`, e
reexecuta o notebook sobre `results/experimento` (`.github/workflows/testes.yml`).

`--workers` = processos em paralelo (cada um usa 1 thread). Deixe 1–2 núcleos livres.
A fase da ClusReW usa `workers_crew` processos (padrão 2 no TOML; `--workers-crew` na linha de
comando), porque cada tarefa dela pode passar de 1 GB de RAM por causa de um vazamento da biblioteca.
Uma ReW com 512 bits por variável ocupa ~250 MB enquanto treina.
Tempo de referência: a execução incluída no projeto levou ~1h50 num ambiente Linux de 2 núcleos com
2 processos (~3h05 de CPU no total, ~80% dela nas ReWs/ClusReW de 512 bits). Com 6 processos (e 2 na
fase da ClusReW), espere algo entre 45 min e 1 h. No Windows 11 com um Ryzen 9 7900 (12 núcleos),
com 4 processos (2 na fase da ClusReW) e prioridade abaixo do normal, levou 41 min.

A execução é **fail-fast**: qualquer erro em qualquer tarefa aparece no console na hora,
com o traceback do processo de trabalho, as tarefas restantes são canceladas e o
programa sai com código 1. O mesmo vale se um processo morrer no meio (falta de memória, falha no
C++) e se a execução travar: um vigia aborta quando há tarefa pendente sem nenhum processo vivo por
mais de 60 s.

Os processos são reciclados a cada `tarefas_por_processo` tarefas (1 na ClusReW): cada lote roda
num executor próprio, com um processo, encerrado quando o lote termina (`wnn_ames/pool.py`). O
projeto não usa o `max_tasks_per_child` do `ProcessPoolExecutor`: no Python 3.14 ele deixa a
execução parada, sem erro, quando um processo atinge o limite (CPython gh-115634; reproduzido no
3.14.3 do Windows e no 3.14.6 do Linux).

Tudo o que já terminou fica salvo, um arquivo por modelo, em
`results/<nome>/resultados/<modelo>.jsonl` (métricas, hiperparâmetros, busca interna) e
`results/<nome>/predicoes/<modelo>.jsonl` (predições de teste); repetir o mesmo comando retoma do
ponto onde parou. Cada linha guarda o hash da configuração **daquele modelo**: mudar a grade da
ReW não invalida os baselines. Se a configuração de um modelo mudar, o programa para e lista os
arquivos que você deve apagar à mão para recalcular só esse modelo (a ClusReW herda da ReW, então
entra junto). O log completo vai para `results/<nome>/execucao.log`.

## Desenvolvimento

- Mudanças em uma branch própria, com commits pequenos; antes de juntar ao `main`, rode
  `python -m ruff check .` e `python -m pytest -q` (o CI repete os dois no Windows e no Linux).
- Para atualizar dependências, gere o `requirements-lock.txt` de novo (o cabeçalho do arquivo diz
  como), rode a config rápida e compare com `results/experimento` antes de fazer o commit.
- A versão do pacote fica em `wnn_ames/__init__.py`; registre as mudanças no `CHANGELOG.md`.

## Protocolo

- **Dados:** 2930 vendas; 5 casas com área habitável > 4000 ft² removidas (recomendação
  do De Cock); alvo `log(SalePrice)`; 17 variáveis ordinais (qualidade, acabamento...)
  convertidas para escala numérica; um erro de digitação conhecido corrigido
  (`Garage Yr Blt` 2207 → 2007).
- **Mesma entrada para todos os modelos:** numéricas imputadas pela mediana +
  indicadores de ausência + one-hot das categóricas, tudo ajustado só no treino de cada
  fold. Nas WNNs, as numéricas passam pela binarização; indicadores e one-hot entram
  como bits.
- **Avaliação:** 5-fold repetido 10 vezes (50 folds externos), as mesmas partições para
  todos os modelos. Em cada fold externo, uma busca 3-fold **só no treino** escolhe os
  hiperparâmetros; o modelo é retreinado no treino externo e avaliado uma vez no teste.
- **Métricas:** RMSE, MAE e R² em log; MAE em US$; tempo de treino (pipeline completo,
  com pré-processamento e binarização), tempo de predição por amostra, tamanho do modelo
  serializado, taxa de amostras sem voto (WNNs).
- **Estatística:** teste t corrigido para CV repetida (Nadeau & Bengio, 2003; Bouckaert &
  Frank, 2004) em todos os pares, com correção de Holm. Friedman + Nemenyi entram só
  como ranking descritivo: foram pensados para vários datasets, e folds de um mesmo
  dataset não são independentes.

## Modelos e grades

| modelo | hiperparâmetros buscados |
|---|---|
| Média (trivial) | — |
| Ridge | α em 16 valores de 0,01 a 1000 (RidgeCV, leave-one-out) |
| Random Forest | max_features ∈ {0,2; 0,33; 0,5}, 300 árvores |
| XGBoost | profundidade ∈ {3, 5} × árvores ∈ {800, 1500}, lr 0,03 |
| MLP | camadas ∈ {(128), (256, 128)} × α ∈ {0,1; 1; 10}, early stopping |
| ReW termômetro linear | bits ∈ {64, 128, 256, 512} × tupla ∈ {32, 40, 48, 56, 64} × média ∈ {simples, potência 2, harmônica, exponencial} |
| ReW termômetro quantis | bits ∈ {64, 128, 256, 512} × tupla ∈ {24, 32, 40, 48} × média |
| ReW one-hot quantis | limiares ∈ {2, 3, 4, 6, 8} (a variável ocupa limiares + 1 bits) × tupla ∈ {16, 24, 32, 40, 48} × média |
| ClusReW termômetro quantis | herda codificação, bits, tupla e média da ReW (quantis) escolhida **no mesmo fold**; busca limite ∈ {2, 5} × threshold ∈ {100, 10000}, min_score = 0 |

As faixas vieram de um piloto em 2 folds. Nos termômetros o erro continua caindo até 512 bits
por variável (o máximo testado: ~18 mil bits de entrada e ~570 RAMs com tupla 32), então o ótimo
pode estar além da grade; o limite foi custo de memória e tempo. A tupla ótima fica entre 32 e 64:
acima disso muitas amostras ficam sem voto. A função de média da ReW é trocada com `setMeanFunc`
sem retreinar, então as 4 médias custam um treino só. Na ClusReW o limite de ReWs sempre satura,
minScore ≥ 0,1 não muda nada (os scores típicos ficam abaixo de 0,1) e 0,05 ficou igual a 0 no
piloto.

**ReW em numpy (`backend = "numpy"`).** A ReW também pode rodar com `wnn_ames/rew.py`, uma
reimplementação em numpy com a mesma semântica da biblioteca: no Ames, as médias simples e harmônica
saem iguais bit a bit e a potência 2 e a exponencial diferem no máximo no último bit
(`experimentos/conferir_rew_numpy.py`), com treino e predição ~2× mais rápidos e metade da memória.
Ela expõe os votos por RAM, detecta "sem voto" pela contagem (aceita alvo com sinal, como resíduos),
treina de forma incremental (`partial_fit`) e tem médias que a biblioteca não tem ou erra
(`exponencial_correta`, `mediana`, `geometrica`, `aparada10`, `aparada25`). O padrão continua
`wisardpkg`, e a execução de referência não muda.

## Comportamentos da wisardpkg (develop, c51b395) que afetam este trabalho

Verificados no código C++ e com testes (ver `tests/test_wnn.py`):

1. **Mapeamento semeado por `time(NULL)`**: dois modelos criados no mesmo segundo saem
   iguais. Aqui o mapeamento é gerado com numpy (semente derivada de repetição, fold e
   etapa) e passado em `mapping=`; os resultados são reprodutíveis, e a execução paralela
   dá exatamente os mesmos números da serial.
2. **ClusReW** passa o mesmo `mapping` para todas as ReWs internas.
3. **Sem voto**: se nenhuma RAM conhece o endereço, todas as médias devolvem `0.0`.
   Como o alvo é log(preço) ≈ 10–13,5, `0.0` identifica o caso sem ambiguidade; a
   amostra recebe a média do treino e é contada (`sem_voto_pct` no resumo). Com
   `sem_voto = "erro"` no TOML, o programa para.
4. **`Median()`**: devolve NaN quando alguma RAM não votou e tem erro de índice (a
   mediana de [25, 20, 10] sai 25). Fora da grade.
5. **`GeometricMean()`**: multiplica as médias das RAMs e estoura para `inf` com ~285+
   RAMs quando y ≈ 12. Fora da grade.
6. **`ExponentialMean()`**: começa a soma em 1 em vez de 0 (viés desprezível aqui).
7. **Tupla > 64**: o endereço é `unsigned long long` e estoura em silêncio. O wrapper recusa.
8. **`getVotes` não é exposto em Python** para a ReW; por isso o "sem voto" é detectado
   pelo `0.0`.
9. **`ClusRegressionWisard` não libera as ReWs internas**: de poucos MB a ~250 MB vazados por
   modelo treinado (cresce com os bits e com o limite). As tarefas da ClusReW rodam cada uma num
   processo novo, e o vazamento some com o processo.
10. **`ignoreZero=True`** ativa `minZero = 1`, que descarta endereços só com **uns**, o
    contrário do nome. Não é usado aqui.
11. **Conversão para `DataSet`**: lista de listas de `int` é lenta (2,1 s para 2340 × 18 mil
    bits). O wrapper monta cada linha no formato serializado do `BinInput` (bits empacotados em
    base64) e a conversão cai para 0,05 s, com entrada idêntica (testado em `test_wnn.py`).

Rascunhos de issues em inglês, com reprodução mínima e o trecho do fonte de cada item:
`docs/relatos-wisardpkg.md` e `experimentos/reproducoes_wisardpkg.py` (nada foi enviado).

## Decisões e limitações

- Os tempos são medidos com vários processos rodando em paralelo (1 thread cada); servem
  para comparar modelos entre si, não como tempo absoluto de uma máquina ociosa.
- Tamanho da ReW = JSON da própria biblioteca (RAMs em base64, ~33% maior que binário)
  + pré-processador; baselines = pickle do pipeline.
- A busca da ClusReW é condicional (herda a configuração da ReW): mais barata e sem usar
  o teste, mas não explora combinações que a ReW sozinha não escolheria.
- As grades foram desenhadas com um piloto nos mesmos dados (prática comum, com um leve
  otimismo possível para todos os modelos).
