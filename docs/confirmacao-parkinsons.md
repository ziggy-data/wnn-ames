<!-- wnn-ames/docs/confirmacao-parkinsons.md -->
# Confirmação dos passos 1 e 3 fora do Ames: Parkinson's Telemonitoring

Os passos 1 (bits por importância) e 3 (calibração isotônica) melhoraram a ReW no Ames
(`docs/proximos-passos.md`), mas foram propostos olhando o próprio Ames. Esta rodada repete o mesmo
protocolo num conjunto independente, um dos três da tese do primeiro autor do artigo da ReW.

## Dados

Parkinson's Telemonitoring (UCI, id 189; Tsanas, Little, McSharry e Ramig, *IEEE Transactions on
Biomedical Engineering* 57(4), 2010): 5.875 gravações de voz de 42 pacientes com Parkinson inicial,
de 101 a 168 gravações por paciente (mediana 141), sem faltantes. Arquivo oficial conferido por sha256
(`wnn_ames.data.PARKINSONS_SHA256`; como obter em `data/LEIA-ME.md`).

- **Alvo:** `total_UPDRS`, em pontos da escala (média 29,0; desvio-padrão 10,7; de 7 a 55), sem log.
- **Preditores:** as 16 medidas de voz, que é o objetivo declarado do conjunto. Paciente, idade, sexo,
  tempo no estudo e o `motor_UPDRS` ficam de fora.

## Desenho

`configs/parkinsons.toml`: o protocolo dos slides (10 × 5-fold sorteado, semente 2026, busca interna
3-fold) e as mesmas grades: os cinco baselines (média, Ridge, Random Forest, XGBoost, MLP) e a ReW
termômetro por quantis (bits 64/128/256/512, tupla 24/32/40/48, as 4 médias da biblioteca), em numpy.

| Modelo | O que muda em relação à referência |
|---|---|
| `rew_quantis_numpy` | nada (referência) |
| `rew_p1_importancia` | bits ∝ \|Spearman\|^γ, γ ∈ {0, 1, 2} na busca |
| `rew_p3_calibrada` | calibração isotônica nas predições leave-one-out do treino |
| `rew_p1_p3` | os dois |

Comitê e `minOne` ficam de fora: não ajudaram no Ames.

**Limitação conhecida antes de rodar:** com folds sorteados, o mesmo paciente cai no treino e no teste,
e o UPDRS foi interpolado linearmente entre as consultas. Isso infla o resultado de todos os modelos.
A comparação entre as variantes da ReW continua justa (mesmos folds para todas), mas o erro absoluto não
vale para pacientes novos; para isso seriam precisos folds por paciente.

## Hipóteses (escritas antes de rodar)

- **H1 (passo 1):** melhora a ReW de referência.
- **H3 (passo 3):** melhora a ReW e reduz o viés nos quintis extremos do UPDRS (superestima menos os
  menores e subestima menos os maiores).
- **H5 (1 + 3):** o menor erro entre as ReWs.
- Sem hipótese formal sobre os baselines; com folds sorteados, espera-se Random Forest e XGBoost na frente.

## Critério

- **Primário:** cada passo contra `rew_quantis_numpy`, t corrigido (Nadeau-Bengio), Holm sobre as 3
  comparações. "Melhora" = IC 95% de Δ inteiro abaixo de zero e p de Holm < 0,05; "piora" = IC inteiro
  acima de zero e p de Holm < 0,05; o resto é "sem diferença". É o critério do Ames.
- **Secundário:** todos os pares entre os 9 modelos (Holm), ranking médio de Friedman/Nemenyi, erro e
  viés por quintil do UPDRS (viés = média de previsto / real − 1), escolhas da busca, custo e bits por
  variável no passo 1.

## Como rodar

```powershell
python -m wnn_ames.run --config configs/parkinsons.toml
python experimentos/analise_conjunto.py results/parkinsons --config configs/parkinsons.toml
```

## Resultados (09/12/2026)

Execução completa no PC (Ryzen 9, 4 processos) em `results/parkinsons` (fora do git, como as outras
execuções) e análise com `experimentos/analise_conjunto.py`. A ponte com o PC caiu a 11 tarefas do fim; a
execução retomou de onde parou (439 tarefas já salvas) e terminou sem refazer nenhuma.

### Erro (pontos de UPDRS, média dos 50 folds)

| Modelo | RMSE | DP | R² | Rank médio |
|---|---|---|---|---|
| MLP | 8,016 | 0,213 | 0,437 | 1,00 |
| Random Forest | 8,393 | 0,173 | 0,384 | 2,04 |
| XGBoost | 8,541 | 0,149 | 0,362 | 2,96 |
| P1 + P3 | 8,877 | 0,175 | 0,310 | 4,44 |
| P3: calibração isotônica | 8,885 | 0,170 | 0,309 | 4,58 |
| P1: bits por importância | 9,073 | 0,154 | 0,280 | 6,27 |
| ReW de referência | 9,105 | 0,145 | 0,275 | 6,71 |
| Ridge | 10,176 | 0,173 | 0,094 | 8,00 |
| Média (trivial) | 10,701 | 0,168 | −0,001 | 9,00 |

Friedman: estatística 394,4, p = 3·10⁻⁸⁰; diferença crítica de Nemenyi 1,70. No `resumo.csv`, as colunas
`rmse_log` e `mae_log` estão em pontos de UPDRS (o nome vem do Ames).

### Testes primários (passo − referência, Holm sobre 3)

| Passo | Δ RMSE | IC 95% | Holm p | Melhor / pior em | Veredito |
|---|---|---|---|---|---|
| P1 | −0,032 | −0,092 a +0,027 | 0,28 | 31 / 10 | sem diferença |
| P3 | −0,221 | −0,309 a −0,132 | 2,1·10⁻⁵ | 50 / 0 | melhora |
| P1 + P3 | −0,228 | −0,326 a −0,130 | 4,6·10⁻⁵ | 50 / 0 | melhora |

Os 9 folds que faltam no P1 são empates: a busca escolheu γ = 0, que é a própria referência.

### Hipóteses

- **H1 (passo 1): não confirmada.** O passo 1 tem pouco o que redistribuir. As 16 medidas de voz têm
  \|Spearman\| com o UPDRS entre 0,10 e 0,16 (todos os dados), e a variável que mais ganha bits (HNR) fica
  com 1,36× os bits do uniforme; no Ames, a OverallQual ficava com 3,13× e 31 das 52 variáveis abaixo do
  uniforme. γ escolhido: 2 em 26 folds, 1 em 15, 0 em 9.
- **H3 (passo 3): confirmada.** Melhor em 50 de 50 folds, e o viés cai nos dois quintis extremos: no 1º
  (UPDRS de 7 a 19,5), de +11,9 para +9,6 pontos (+97% para +80% do valor real); no 5º (39,2 a 55), de −11,7
  para −11,1 pontos. No 5º a queda é pequena, e no 4º o viés cresce um pouco (−3,6 para −4,2). Como no Ames,
  com a calibração a busca escolhe tuplas menores (40 em 33 folds; a referência usa 48 em todos).
- **H5 (1 + 3): o menor RMSE entre as ReWs, mas empatado com o P3** (Δ −0,008, IC −0,065 a +0,049,
  Holm p = 0,78 nos 36 pares). Sem o passo 1, o ganho da combinação é o da calibração.
- **Baselines:** o MLP foi o melhor (rank 1,00, à frente em todos os folds), seguido das árvores; a expectativa
  escrita era Random Forest e XGBoost na frente. A melhor ReW fica 0,86 ponto atrás do MLP (Holm
  p = 1·10⁻¹⁰), 0,48 atrás do Random Forest e 0,34 atrás do XGBoost, e 1,30 à frente do Ridge.

### Custo (retreino no treino externo, em relação à referência)

P1: treino 1,0×, busca 3,1× (γ triplica a grade). P3: treino 1,9× (predições leave-one-out e isotônica),
predição 1,07×, busca 1,4×. Tamanho praticamente igual nos quatro (cerca de 11 MB).

### Leitura

- A calibração é o passo que se sustenta: melhora a ReW nos dois conjuntos (47 e 50 de 50 folds) e reduz o
  viés no extremo de baixo. No extremo de cima do Parkinson's o efeito é pequeno; ali todos os modelos
  puxam para a média (o MLP também: −8,8 pontos no 5º quintil), porque as medidas de voz explicam pouco do
  UPDRS (R² até 0,44).
- Os bits por importância dependem do conjunto: ajudam quando a importância das variáveis é desigual (Ames)
  e viram quase o uniforme quando ela é parecida (Parkinson's).

### Limitações

- Folds sorteados com o mesmo paciente no treino e no teste (escrito antes de rodar): o erro absoluto é
  otimista para todos os modelos e não vale para pacientes novos.
- A busca da ReW de referência e do P1 parou no canto da grade (512 bits, tupla 48) em 47 de 50 folds. A
  grade ficou igual à do Ames de propósito, como foi pré-registrado, mas uma grade maior pode melhorar as ReWs
  sem calibração e encurtar a vantagem do P3. Antes de levar o número ao relatório, vale uma rodada com mais
  bits (1.024) e tupla 56, sem passar de 64 (o limite do endereço na wisardpkg).

## Sensibilidade à grade (escrita antes de rodar, 09/12/2026)

Na confirmação, a busca da ReW sem calibração parou no canto da grade (512 bits, tupla 48) em 47 de 50 folds,
enquanto a ReW calibrada escolheu tupla 40 em 33. Se a grade limita mais a referência do que a ReW calibrada,
parte da vantagem do passo 3 pode vir da grade, e não da calibração.

- Mudança única: a grade da ReW vai até 1.024 bits e tupla 56 (bits 64, 128, 256, 512 e 1.024; tupla 24, 32,
  40, 48 e 56), na referência e no passo 3 (`configs/parkinsons_grade_maior.toml`). A tupla para em 56 para
  ficar abaixo do limite de 64 bits do endereço. Mesmos folds, mesmas médias, mesmo critério.
- Só a referência e o passo 3: o passo 1 não melhorou e a combinação empatou com o passo 3. Os baselines
  não mudam (o hash da configuração de cada um é o mesmo) e são reaproveitados da execução anterior.
- **S3 (hipótese):** com a grade maior, o passo 3 continua melhor que a referência. Critério: IC 95% do Δ
  inteiro abaixo de zero e p < 0,05 (um teste só).
- Descritivo: em quantos folds a busca para no canto novo (1.024 bits, tupla 56) e quanto a referência e o
  passo 3 mudam em relação à grade anterior, pareados nos mesmos 50 folds.
- Como será relatado: se o S3 falhar, a apresentação e o relatório dizem que a vantagem do passo 3 no
  Parkinson's depende da grade. Se a busca ainda parar no canto novo na maioria dos folds, isso fica como
  limitação, sem outra rodada.

### Resultado da sensibilidade (09/12/2026)

Execução em `results/parkinsons_grade_maior` (os 250 resultados dos baselines vieram da execução anterior,
com o mesmo hash) e análise com `experimentos/analise_conjunto.py --passos rew_p3_calibrada`.

| Modelo | RMSE (grade maior) | RMSE (grade anterior) | Grade maior − anterior | Melhor em |
|---|---|---|---|---|
| ReW de referência | 9,026 | 9,105 | −0,079 (IC −0,134 a −0,023; p = 0,007) | 46 de 50 |
| P3: calibração | 8,847 | 8,885 | −0,038 (IC −0,096 a +0,021; p = 0,20) | 37 de 50 |

- **S3: confirmada.** Com a grade maior, o passo 3 segue melhor que a referência: Δ −0,18 ponto (IC −0,28 a
  −0,08), p = 7·10⁻⁴, melhor em 50 de 50 folds. A vantagem encolhe um pouco (de −0,22 para −0,18), porque a
  referência ganha mais com a grade maior do que a ReW calibrada.
- A referência escolheu o canto novo (1.024 bits, tupla 56) em 44 de 50 folds: a ReW sem calibração ainda
  pede mais bits e tuplas maiores neste conjunto. Como foi escrito antes, fica como limitação, sem outra
  rodada. A ReW calibrada escolheu 1.024 bits em 46 folds, mas tupla 48 em 34 e 40 em 14 (56 só em 2).
- Os baselines não mudam: o MLP segue 0,83 ponto à frente do P3 com a grade maior (Holm p < 10⁻⁸).
