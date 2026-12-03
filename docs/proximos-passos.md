<!-- wnn-ames/docs/proximos-passos.md -->
# Triagem dos próximos passos da ReW (10 × 5-fold)

Teste rápido das ideias da seção "Próximos passos" dos slides de resultados, antes de decidir se
alguma entra no protocolo completo. **Exploratório:** as variantes foram propostas depois de ver os
resultados do experimento principal, e nada daqui foi para o pacote, para o notebook ou para o
relatório.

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

(a preencher depois da rodada)
