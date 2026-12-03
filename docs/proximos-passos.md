<!-- wnn-ames/docs/proximos-passos.md -->
# Triagem dos próximos passos da ReW (10 × 5-fold)

Teste rápido das ideias da seção "Próximos passos" dos slides de resultados, antes de decidir se
alguma entra no protocolo completo. **Exploratório:** as variantes foram propostas depois de ver os
resultados do experimento principal. O resultado que vale para o relatório é o da seção
"Protocolo completo (03/12/2026)", no fim deste documento.

```powershell
python experimentos/proximos_passos.py --repeticoes 10 --processos 4 --saida results/proximos_passos
```

Grava `folds.jsonl` (métricas e predições por fold), `resumo.csv` e `execucao.log`. No contêiner
Linux, com 2 processos, levou 15 min.

## Como foi feito

- **Mesma base para todas as variantes:** ReW com termômetro por quantis, 512 bits por variável
  numérica, tupla 40 e média exponencial (a configuração que a busca interna escolheu em 43 dos 50
  folds do experimento principal), sem busca interna.
- **Mesmos folds e sementes do experimento principal** (`make_splits(n, 5, 10, 2026)`, mapeamento com
  a semente do refit). Conferência automática: nos 43 folds em que a busca escolheu essa
  configuração, as predições da base são idênticas às gravadas em `results/experimento`.
- **Tudo ajustado só no treino do fold externo**: imputação, limiares, divisão dos bits e calibração.
- **Variantes:**
  - `calib_lin`, `calib_iso`: regressão linear ou isotônica de y sobre as predições da ReW **fora da
    amostra** no treino (5-fold interno), aplicada às predições do teste.
  - `comite_m`: média de m ReWs iguais à base, com mapeamentos de sementes diferentes.
  - `minone`: `minOne=1` (a RAM ignora o endereço só com zeros).
  - `bits_imp`, `bits_imp2`: mesmo total de bits, dividido entre as variáveis numéricas em
    proporção a |Spearman(x, y)| (ou ao quadrado), com mínimo de 16 bits por variável.
  - `bits_imp_calib_lin`, `bits_imp_calib_iso`: `bits_imp` com as calibrações acima.
- **Teste:** t pareado corrigido (Nadeau-Bengio) de cada variante contra a base, com Holm sobre as 11
  comparações da triagem.

## Resultados

Viés = média de (predito / real − 1) nos 20% mais baratos e nos 20% mais caros de cada teste.
"Sem voto" = predições de teste em que nenhuma RAM conhecia o endereço (recebem a média do treino).

| Variante | RMSE | Δ vs base | IC 95% de Δ | Folds melhores | Viés baratas | Viés caras | p (Holm) | Tempo/fold |
|---|---|---|---|---|---|---|---|---|
| base | 0,1545 | — | — | — | +13,9% | −9,1% | — | 2,0 s |
| calib_lin | 0,1505 | −0,0041 | [−0,0062; −0,0019] | 48/50 | +9,5% | −4,2% | 0,004 | 11,6 s |
| calib_iso | 0,1478 | −0,0068 | [−0,0114; −0,0021] | 48/50 | +6,6% | −5,5% | 0,025 | 11,6 s |
| comite_2 | 0,1534 | −0,0012 | [−0,0023; −0,0000] | 43/50 | +13,9% | −9,0% | 0,19 | 3,9 s |
| comite_5 | 0,1532 | −0,0013 | [−0,0027; −0,0000] | 43/50 | +13,9% | −9,0% | 0,19 | 9,7 s |
| minone | 0,1549 | +0,0003 | [+0,0002; +0,0005] | 0/50 | +14,1% | −9,1% | 0,0004 (pior) | 1,5 s |
| bits_imp | 0,1478 | −0,0068 | [−0,0102; −0,0033] | 48/50 | +11,6% | −7,0% | 0,003 | 1,8 s |
| bits_imp2 | 0,1475 | −0,0070 | [−0,0104; −0,0036] | 49/50 | +11,5% | −6,4% | 0,001 | 1,8 s |
| bits_imp + calib_lin | 0,1461 | −0,0084 | [−0,0127; −0,0041] | 48/50 | +9,2% | −3,6% | 0,003 | 10,1 s |
| bits_imp + calib_iso | **0,1446** | **−0,0100** | [−0,0161; −0,0038] | 48/50 | +6,8% | −4,9% | 0,012 | 10,1 s |

`comite_3` e `comite_4` ficam entre `comite_2` e `comite_5` (todos os números em `resumo.csv`).
Sem voto: 0,075% das predições na base (≈ 0,4 por fold), 0,031% em `bits_imp`, 0,017% em
`comite_5`; não é fonte relevante de erro.

Referência, nos mesmos folds, do experimento principal (com busca interna): XGBoost 0,1101; Ridge
0,1131; MLP 0,1165; Random Forest 0,1282; ReW termômetro quantis 0,1547; ClusReW 0,1561.

## Leitura

1. **A calibração corrige parte do encolhimento.** A reta da calibração tem inclinação 1,104 (1,094 a
   1,114 nos 50 folds): a ReW comprime as previsões cerca de 10% em direção ao centro. A isotônica
   ganha mais que a linear, sinal de que a compressão não é uniforme. Custa 5 treinos a mais por modelo.
2. **Dividir os bits pela importância ganha o mesmo que a calibração, sem custo.** O mecanismo é
   peso, não resolução: com 512 bits por variável, a base tem só 4.445 limiares distintos entre
   26.624 bits numéricos (repetição 0, fold 0); os demais repetem limiares. Na divisão por
   importância, `overallqual` recebe 1.120 bits, mas tem 10 níveis (no máximo 9 limiares fazem
   diferença); `garagecars`, `bsmtqual` e `exterqual` também são discretas. Os bits extras são
   cópias, e mais RAMs passam a ver essas variáveis. `overallqual`, `grlivarea`, `garagecars` e
   `bsmtqual` estão entre as 5 com mais bits nos 50 folds; `exterqual` em 39 e `yearbuilt` em 11.
   O modelo resultante encolhe menos (inclinação da calibração 1,061).
3. **Os dois ganhos se somam em parte:** −0,0068 e −0,0068 separados, −0,0100 juntos.
4. **O comitê quase não ajuda** (−0,0013 com 5 ReWs, não significativo após Holm, 5× o custo): a
   variância do mapeamento não é a principal fonte de erro; o viés de encolhimento é.
5. **`minOne=1` piora em todos os folds** (pouco): com termômetros, o endereço só com zeros quer
   dizer "abaixo de todos estes limiares", que é informação útil para as casas baratas.
6. **A distância até os baselines continua grande:** a melhor variante (0,1446) fecha cerca de um
   quarto da distância entre a ReW (0,1545) e o Ridge (0,1131).

## Limitações

- Configuração fixa, sem busca interna: a comparação é justa entre as variantes (mesmos folds,
  sementes e configuração), mas o RMSE de uma variante com busca própria pode ser outro (por exemplo,
  a tupla ótima pode mudar com os bits por importância).
- Exploratório: as ideias vieram depois de ver os resultados do experimento principal. Para entrar no
  relatório como resultado, a variante precisa rodar no protocolo completo, com busca interna, contra
  os 9 modelos e com Holm junto às 36 comparações existentes.
- O tempo por fold é do contêiner (2 processos) e só serve para comparar as variantes entre si.

## Protocolo completo (03/12/2026)

Os cinco próximos passos do slide 11 dos resultados são o plano aprovado pela professora. A triagem
acima não basta para o relatório (configuração fixa, sem busca interna), então os quatro passos
experimentais rodam agora no **mesmo protocolo dos slides**. O quinto (reportar à wisardpkg) está em
`docs/relatos-wisardpkg.md`.

### Desenho

`configs/proximos_passos.toml`: mesmos 50 folds externos, mesma semente, busca interna 3-fold e a
**mesma grade** da ReW termômetro quantis do experimento principal (bits 64/128/256/512, tupla
24/32/40/48, as 4 médias da biblioteca). Cada modelo muda uma única coisa em relação à referência:

| Modelo | Passo | O que muda |
|---|---|---|
| `rew_quantis_numpy` | referência | nada: a ReW dos slides, em numpy (`wnn_ames/rew.py`) |
| `rew_p1_importancia` | 1 | bits ∝ \|Spearman\|^γ, γ ∈ {0, 1, 2} na busca (γ = 0 é a referência) |
| `rew_p2_comite` | 2 | média de 5 ReWs com mapeamentos diferentes (o membro 0 é a referência) |
| `rew_p3_calibrada` | 3 | calibração isotônica da saída, ajustada nas predições leave-one-out do treino |
| `rew_p4_minone` | 4 | `minOne = 1` |
| `rew_p1_p3` | 1 + 3 | os dois passos que passaram na triagem, juntos |

Os baselines e as outras redes sem peso vêm de `results/experimento`, pareados fold a fold (não são
rodados de novo).

**Por que numpy:** a ReW em numpy dá as mesmas predições da wisardpkg (testes de igualdade e
`experimentos/conferir_rew_numpy.py`), aceita `minOne`, faz o leave-one-out da calibração sem
retreinar e gasta metade da memória. Para não depender só dos testes, a referência entra na rodada:
`experimentos/analise_proximos_passos.py` **para com erro** se ela não escolher os mesmos
hiperparâmetros e não der as mesmas predições (até 1e-9 em log) da ReW da wisardpkg em todos os 50 folds.

### Hipóteses (a partir da triagem, escritas antes de rodar)

- **H1 (passo 1):** melhora a referência (Δ RMSE ≈ −0,007).
- **H2 (passo 2):** ganho pequeno (Δ ≈ −0,001), não significativo, com cerca de 5× o custo.
- **H3 (passo 3):** melhora a referência (Δ ≈ −0,007) e reduz o viés nas pontas: no 1º quintil de
  preço, de cerca de +14% para menos de +10%; no 5º, de cerca de −9% para algo acima de −6%.
- **H4 (passo 4):** piora pouco (Δ ≈ +0,0003).
- **H5 (1 + 3):** o menor erro entre as ReWs (≈ 0,145), ainda significativamente pior que Ridge,
  XGBoost, MLP e Random Forest.

### Critério

- **Primário:** cada passo contra `rew_quantis_numpy`, t corrigido (Nadeau-Bengio), Holm sobre as 5
  comparações. "Melhora" = IC 95% de Δ inteiro abaixo de zero e p de Holm < 0,05; "piora" = IC
  inteiro acima de zero e p de Holm < 0,05; o resto é "sem diferença". É o mesmo critério da triagem.
- **Secundário, como nos slides:** todos os pares entre os 9 modelos do experimento principal e os 5
  passos (91 comparações, Holm) e o ranking médio de Friedman/Nemenyi.
- **Também:** RMSE e viés por quintil de preço (a conta do notebook: predição média de cada casa nas
  10 repetições), escolhas da busca interna, custo (treino, predição e tamanho, em relação à
  referência medida na mesma rodada) e quantos bits cada variável recebe no passo 1.

### Como rodar

```powershell
python -m wnn_ames.run --config configs/proximos_passos.toml
python experimentos/analise_proximos_passos.py results/proximos_passos_protocolo
```

A análise grava as tabelas em `results/proximos_passos_protocolo/analise/`.

### Resultados

Rodada no PC (Ryzen 9 7900, Windows, Python 3.14, 4 processos): 300 tarefas em 71 min, sem erro.
A análise (`analise_console.log`) passou nas duas conferências: mesmos folds e mesmos exemplos de
teste; e a ReW em numpy escolheu os mesmos hiperparâmetros da wisardpkg nos 50 folds, com predições
iguais até 1,8·10⁻¹⁵ e o mesmo RMSE (0,15470). Ou seja, a comparação abaixo é contra exatamente a ReW
dos slides.

**Testes primários** (passo − ReW dos slides; t corrigido; Holm sobre as 5 comparações):

| Passo | RMSE | Δ | IC 95% de Δ | Folds | p (Holm) | Veredito | Hipótese |
|---|---|---|---|---|---|---|---|
| ReW dos slides (referência) | 0,1547 | — | — | — | — | — | — |
| 1: bits por importância | 0,1485 | −0,0062 | [−0,0093; −0,0032] | melhor em 49 | 0,0007 | melhora | H1 confirmada |
| 2: comitê de 5 ReWs | 0,1532 | −0,0015 | [−0,0030; −0,0001] | melhor em 45 | 0,085 | sem diferença | H2 confirmada |
| 3: calibração isotônica | 0,1469 | −0,0078 | [−0,0131; −0,0025] | melhor em 47 | 0,014 | melhora | H3 confirmada |
| 4: minOne = 1 | 0,1549 | +0,0003 | [−0,0001; +0,0006] | pior em 48 | 0,18 | sem diferença | H4 em parte |
| 1 + 3 | 0,1440 | −0,0107 | [−0,0160; −0,0055] | melhor em 49 | 0,0007 | melhora | H5 confirmada |

**Como nos slides** (91 pares entre os 9 modelos do experimento principal e os 5 passos, Holm): contra
a ReW dos slides, o passo 1 (p = 0,004) e o 1 + 3 (p = 0,004) continuam significativos; o passo 3
sozinho fica em p = 0,085 nessa família 18 vezes maior; o 2 (p = 0,47) e o 4 (p = 0,88) não. Todos os
passos continuam piores que XGBoost, Ridge, MLP e Random Forest (Δ ≥ +0,016; p de Holm < 10⁻⁶).
Ranking médio de Friedman (descritivo, 50 folds): XGBoost 1,24; Ridge 2,02; MLP 2,76; Random Forest
3,98; 1 + 3 5,32; 3 6,50; 1 6,66; 2 8,10; ReW dos slides 9,24; ClusReW 10,34; 4 10,42; ReW linear
11,42; ReW one-hot 13,00; média 14,00.

**Viés por quintil de preço** (previsto / real − 1, com a predição média de cada casa nas 10
repetições, a mesma conta do notebook):

| Modelo | 1º (13–124 mil) | 2º | 3º | 4º | 5º (230–625 mil) |
|---|---|---|---|---|---|
| ReW dos slides | +13,9% | −1,1% | −1,6% | −1,6% | −9,2% |
| 1: bits por importância | +12,2% | −1,7% | −1,7% | −1,8% | −6,9% |
| 2: comitê de 5 ReWs | +13,8% | −1,1% | −1,6% | −1,6% | −9,1% |
| 3: calibração isotônica | +6,5% | −0,4% | +0,1% | −0,5% | −5,3% |
| 4: minOne = 1 | +14,0% | −1,1% | −1,6% | −1,6% | −9,1% |
| 1 + 3 | +6,5% | −0,5% | −0,1% | −0,7% | −4,9% |
| XGBoost | +4,5% | −0,3% | −0,7% | −0,7% | −3,0% |
| Ridge | +4,2% | −0,9% | −0,4% | −0,1% | −2,7% |

RMSE (log) por quintil: a calibração troca um pouco do meio pelas pontas (2º quintil de 0,080 para
0,093; 1º de 0,243 para 0,222; 5º de 0,169 para 0,153). Com 1 + 3: 0,220 / 0,092 / 0,106 / 0,106 / 0,145.

**Escolhas da busca interna:**
- Referência: 512 bits em 45 folds, tupla 40 em 48, média exponencial em 50.
- Passo 1: γ = 2 em 34 folds e γ = 1 em 16 (γ = 0, a referência, nunca); tupla 32 e 40 em 25 cada.
- Passo 3: a busca passa a preferir tuplas menores (32 em 31 folds, 24 em 19; 40 nunca) e às vezes
  menos bits (512 em 33). Com a calibração corrigindo o encolhimento, a ReW pode generalizar mais.
- 1 + 3: tupla 32 em 36 e 24 em 14; γ = 1 em 40.
- Passos 2 e 4: as mesmas escolhas da referência.

**Bits do passo 1** (os 40 folds com 512 bits por variável, isto é, 26.624 bits numéricos): média de
1.601 bits para `overallqual` (3,1× o uniforme), 1.312 para `grlivarea`, 1.241 para `garagecars`,
1.229 para `bsmtqual`, 1.198 para `exterqual`, 1.182 para `yearbuilt` e 1.141 para `kitchenqual`; 31 das
52 variáveis ficam abaixo de 512, e as mais fracas (`extercond`, `yrsold`) ficam com 22–25 bits
(mínimo 16).

**Custo** (retreino no treino externo, mesma rodada; entre parênteses, em relação à referência):

| Modelo | Treino (s) | Predição (µs/amostra) | Tamanho (MB) | Busca (s) | Sem voto |
|---|---|---|---|---|---|
| ReW dos slides | 0,72 | 224 | 25,6 | 25 | 0,072% |
| 1: bits por importância | 0,68 (0,94×) | 201 (0,90×) | 24,2 (0,95×) | 77 (3,01×) | 0,027% |
| 2: comitê de 5 ReWs | 3,09 (4,27×) | 897 (4,00×) | 129,6 (5,07×) | 60 (2,35×) | 0,007% |
| 3: calibração isotônica | 1,13 (1,57×) | 198 (0,89×) | 20,1 (0,79×) | 34 (1,32×) | 0,007% |
| 4: minOne = 1 | 0,75 (1,03×) | 240 (1,07×) | 25,6 (1,00×) | 27 (1,05×) | 0,079% |
| 1 + 3 | 0,96 (1,33×) | 153 (0,68×) | 19,1 (0,75×) | 99 (3,87×) | 0,000% |

Tamanho = tabelas das RAMs em memória (a ReW em numpy guarda ~metade do que a wisardpkg usa). A busca do
passo 1 custa 3× porque γ triplica a grade.

### Leitura

1. **Os quatro passos experimentais saíram como a triagem indicava.** 1 e 3 melhoram a ReW; o comitê
   (2) ganha pouco e não passa no critério; o minOne (4) piora em 48 dos 50 folds, mas a diferença é
   tão pequena (+0,0003) que, com a busca interna, o teste corrigido não a distingue de zero (p = 0,18).
   Na triagem, com configuração fixa, ela era significativa.
2. **1 + 3 é a melhor ReW:** 0,1440, −0,0107 (−6,9%) em relação à ReW dos slides, melhor em 49 dos 50
   folds, e o viés nas pontas cai pela metade (+13,9% → +6,5%; −9,2% → −4,9%). Fecha 26% da distância
   até o Ridge (0,1131). Os dois passos se somam em parte (−0,0062 e −0,0078 separados, −0,0107 juntos).
3. **O passo 1 é peso, não resolução,** como na triagem: o total de bits é o mesmo, e as variáveis
   fortes, várias delas discretas (`overallqual` tem 10 níveis), recebem cópias dos limiares e passam a
   aparecer em mais RAMs. Sai de graça: treino, predição e memória ficam iguais.
4. **A calibração muda o que a busca escolhe:** tuplas menores (24–32), que generalizam mais, e em
   parte dos folds menos bits por variável (512 em 33 dos 50). É a escolha de menos bits que deixa o
   modelo médio menor e a predição mais rápida (com 512 bits, a tupla 24 tem até mais RAMs que a 40). O
   custo extra do treino (1,6×) é o leave-one-out.
5. **Por que o comitê não ajuda:** os 5 mapeamentos erram parecido. O erro da ReW é sobretudo viés de
   encolhimento, e a média de várias ReWs só reduz a parte que é variância. Custa 4–5× em tudo.
6. **Por que o minOne piora:** com termômetros, o endereço só com zeros quer dizer "abaixo de todos
   estes limiares". Medido na configuração mais escolhida (512 bits, tupla 40, 3 folds): só 0,07% dos
   endereços do teste são todos zero, quase todos de casas do 1º quintil (0,32% lá, ~0% nos outros).
   Ignorá-los tira pouca informação, mas justamente das casas baratas.
7. **A distância para os modelos com peso continua:** todos os passos seguem significativamente piores
   que XGBoost, Ridge, MLP e Random Forest.

### Limitações

- Os passos foram propostos depois do experimento principal, e a triagem usou os mesmos 50 folds; a
  combinação 1 + 3 saiu da triagem. As hipóteses escritas antes desta rodada evitam escolher depois
  dela, mas não desfazem a seleção anterior. Confirmar exige outro conjunto de dados (fase 5).
- Tempos medidos no PC com 4 processos em paralelo: servem para comparar as linhas da tabela entre si,
  não com os tempos dos slides de resultados.
