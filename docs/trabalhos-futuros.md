<!-- wnn-ames/docs/trabalhos-futuros.md -->
# Trabalhos futuros do artigo da ReW: triagem e protocolo completo

Fase 3 do roteiro. As ideias que o artigo (Lusquino Filho et al., 2020) e a tese do primeiro autor
deixam como trabalho futuro foram implementadas sobre a ReW em numpy (`wnn_ames/rew.py`,
`wnn_ames/extensoes.py`) e testadas em duas etapas: uma triagem com configuração fixa e, para as que
passaram, o protocolo completo com busca interna.

## 1. Triagem (configuração fixa, 50 folds)

```powershell
python experimentos/triagem_trabalhos_futuros.py --processos 6 --saida results/triagem_trabalhos_futuros
```

Mesmos 50 folds (10 × 5) e sementes do experimento principal; termômetro por quantis, 512 bits por
variável, tupla 40. Base: a ReW com média exponencial (a escolha do experimento principal).
No PC, com 6 processos, levou 9,5 min; o Ridge refeito aqui bate com o do experimento principal em
todos os folds (diferença máxima 4e-15). Ridge e XGBoost entram pareados fold a fold com o
experimento principal.

| Variante | RMSE | Δ vs base | Folds melhores | p (Holm) | Viés baratas / caras | Δ vs Ridge (p Holm) | Δ vs XGBoost (p Holm) | Treino (s) |
|---|---|---|---|---|---|---|---|---|
| **Base (exponencial)** | 0,1545 | — | — | — | +17,2% / −8,2% | +0,0415 (< 0,001) | +0,0445 (< 0,001) | 1,0 |
| Média simples | 0,1661 | +0,0116 | 0/50 | < 0,001 | +14,9% / −11,3% | | | |
| Potência 2 | 0,1553 | +0,0007 | 11/50 | 0,64 | +14,9% / −9,5% | | | |
| Harmônica | 0,1557 | +0,0012 | 10/50 | 0,62 | +14,2% / −9,9% | | | |
| Aritmética | 0,1554 | +0,0009 | 11/50 | 0,64 | +14,7% / −9,6% | | | |
| Geométrica (correta) | 0,1556 | +0,0010 | 10/50 | 0,64 | +14,4% / −9,8% | | | |
| Exponencial sem o +1 | 0,1545 | 0,0000 | 0/50 | 0,21 | +17,2% / −8,2% | | | |
| Mediana (correta) | 0,1600 | +0,0054 | 0/50 | < 0,001 | +17,1% / −9,9% | | | |
| Média aparada 10% | 0,1569 | +0,0024 | 0/50 | < 0,001 | +16,0% / −9,8% | | | |
| Calibração linear (LOO) | 0,1505 | −0,0041 | 48/50 | 0,007 | +12,5% / −3,1% | | | 1,9 |
| Calibração isotônica (LOO) | 0,1476 | −0,0069 | 48/50 | 0,028 | +9,7% / −4,5% | | | 1,8 |
| Calibração isotônica (5 folds) | 0,1478 | −0,0068 | 48/50 | 0,040 | +9,8% / −4,5% | | | 6,0 |
| Bits por importância (γ = 2) | 0,1475 | −0,0070 | 49/50 | 0,001 | +14,7% / −5,6% | | | 1,0 |
| Importância + isotônica (LOO) | 0,1448 | −0,0097 | 50/50 | 0,014 | +10,2% / −3,8% | +0,0317 (< 0,001) | +0,0347 (< 0,001) | 1,9 |
| Boosting, 5 estágios | 0,1440 | −0,0106 | 49/50 | < 0,001 | +12,5% / −7,8% | | | |
| **Boosting, 10 estágios** | **0,1416** | −0,0129 | 49/50 | 0,001 | +9,0% / −3,6% | +0,0285 (< 0,001) | +0,0315 (< 0,001) | 17,2 |
| Importância + boosting, 5 estágios | 0,1417 | −0,0129 | 50/50 | < 0,001 | +11,8% / −6,1% | | | |
| Importância + boosting, 10 estágios | 0,1488 | −0,0057 | 39/50 | 0,64 | +9,0% / −2,4% | | | 17,0 |
| Ridge | 0,1131 | −0,0415 | 50/50 | < 0,001 | +6,0% / −2,2% | — | +0,0030 (0,43) | 0,2 |
| Ridge + ReW nos resíduos (simples) | 0,1119 | −0,0426 | 50/50 | < 0,001 | +5,7% / −1,9% | −0,0012 (< 0,001) | +0,0018 (1,00) | |
| Ridge + ReW nos resíduos (mediana) | 0,1120 | −0,0426 | 50/50 | < 0,001 | +6,1% / −1,9% | −0,0011 (< 0,001) | +0,0019 (1,00) | |
| **Ridge + ReW nos resíduos, importância** | **0,1116** | −0,0430 | 50/50 | < 0,001 | +5,7% / −2,0% | −0,0015 (0,001) | +0,0015 (1,00) | 3,2 |

Viés = média de (preço previsto / preço real − 1) nos 20% mais baratos e nos 20% mais caros de cada
teste. Holm sobre todas as variantes de cada coluna. Linhas omitidas (aritmética nos resíduos, boosting
com 1 a 3 estágios, aparada 25%) estão em `resumo.csv`; o boosting só passa da base a partir de 5
estágios, porque com η = 0,5 cada estágio dá metade do passo.

### Leitura da triagem

1. **Nenhuma média nova ganha da exponencial**, nem a mediana correta (que o artigo relata como a
   melhor no House Prices). O +1 da exponencial da biblioteca não muda nada com alvos em log(preço).
2. **A calibração no leave-one-out ganha o mesmo que a de 5 folds** (−0,0069 contra −0,0068) com um
   terço do custo: a predição leave-one-out exata da ReW em numpy substitui os 5 treinos extras.
3. **Bits por importância e calibração se somam em parte** (−0,0070 e −0,0069 sozinhos, −0,0097
   juntos), como na primeira triagem.
4. **O boosting de ReWs é a melhor variante só com redes sem peso** (0,1416 com 10 estágios), porque
   cada estágio corrige o encolhimento do anterior; o viés nas pontas cai pela metade. Custa 17× o
   treino da base. Com bits por importância, o boosting já sobreajusta depois de 5 estágios.
5. **Ridge + ReW nos resíduos bate o Ridge** (0,1116 contra 0,1131, significativo depois de Holm) e
   fica estatisticamente empatado com o XGBoost (0,1101; diferença +0,0015, p de Holm 1,0). É o
   primeiro modelo com rede sem peso que chega ao nível dos baselines neste problema: o Ridge pega a
   tendência global e a ReW corrige o que é local, que é o que ela faz bem.

## 2. Protocolo completo

Em andamento: `configs/trabalhos_futuros.toml` (busca interna, mesmos 50 folds) com a ReW com bits por
importância na busca, a ReW calibrada no leave-one-out, Ridge + ReW nos resíduos e o boosting de ReWs.
