<!-- wnn-ames/docs/protocolo-artigo.md -->
# O protocolo do artigo da ReW no Ames

Fase 2.3 do roteiro: rodar os modelos do artigo (Lusquino Filho et al., Neurocomputing 2020) com o
protocolo dele e, ao lado, com uma escolha de configuração honesta.

```powershell
python experimentos/protocolo_artigo.py --processos 4 --saida results/protocolo_artigo
```

No contêiner Linux, com 2 processos, levou 14 min.

## Como foi feito

- **Divisão:** 2/3 para treino e 1/3 para teste (como as 973/480 casas do House Prices do artigo), em
  10 rodadas com sementes diferentes. Ames completo (2.925 casas), não o `train.csv` do Kaggle que o
  artigo usou.
- **Grade das redes, a do artigo:** termômetro de 5 a 30 bits igual para todas as variáveis numéricas
  (linear, como o do artigo, e por quantis), one-hot nas categóricas, tupla de 5 a 30, médias
  simples, potência 2, harmônica, exponencial, mediana e geométrica (as duas últimas corretas, da ReW
  em numpy). n-tuple Regression Network = ReW com média simples. ClusReW: herda a ReW linear da
  rodada e busca limite ∈ {2, 5} × threshold ∈ {10, 100}.
- **Baselines:** GradientBoost (300 ou 1000 árvores) e XGBoost, como no artigo; Ridge e média.
- **Duas escolhas de configuração na mesma grade:** "no teste" é a de menor MAE no próprio teste, o que
  o artigo parece ter feito (relata a melhor configuração e a melhor média); "honesta" é a de menor
  MAE numa validação cruzada de 5 folds só no treino. As duas usam os mesmos modelos já treinados.
- **Métrica:** MAE em log(preço), a do artigo; RMSE e MAE em US$ ao lado. Comparações pelo t corrigido
  para divisões repetidas (Nadeau e Bengio, J = 10), com Holm.

## Resultados

| Modelo | Configurações | MAE, escolha no teste | MAE, escolha honesta | Otimismo | RMSE | MAE (US$) |
|---|---|---|---|---|---|---|
| XGBoost | 4 | 0,0729 | 0,0731 ± 0,0022 | 0,0002 | 0,1120 | 12.446 |
| GradientBoost | 2 | 0,0755 | 0,0755 ± 0,0024 | 0 | 0,1163 | 12.904 |
| Ridge | 1 | 0,0769 | 0,0769 ± 0,0022 | 0 | 0,1145 | 13.118 |
| ReW, termômetro por quantis | 216 | 0,1091 | 0,1097 ± 0,0037 | 0,0006 | 0,1668 | 19.171 |
| ReW, termômetro linear (a do artigo) | 216 | 0,1219 | 0,1228 ± 0,0029 | 0,0010 | 0,1769 | 21.903 |
| ClusReW (herda a ReW linear) | 4 | 0,1266 | 0,1288 ± 0,0045 | 0,0023 | 0,1836 | 22.952 |
| n-tuple Regression Network | 36 | 0,1567 | 0,1637 ± 0,0055 | 0,0070 | 0,2286 | 30.018 |
| Média | 1 | 0,3148 | 0,3148 ± 0,0055 | 0 | 0,4073 | 55.906 |

± = desvio-padrão entre as 10 rodadas. Otimismo = MAE honesto − MAE escolhido no teste. RMSE e
MAE em US$ da escolha honesta.

| Comparação (MAE honesto) | Diferença | IC 95% | p (Holm) |
|---|---|---|---|
| ReW linear − n-tuple | −0,0409 | [−0,0506; −0,0311] | < 0,0001 |
| ClusReW − ReW linear | +0,0060 | [+0,0022; +0,0098] | 0,006 |
| ReW quantis − ReW linear | −0,0131 | [−0,0173; −0,0089] | 0,0001 |
| ReW linear − GradientBoost | +0,0473 | [+0,0414; +0,0532] | < 0,0001 |
| ReW linear − XGBoost | +0,0498 | [+0,0448; +0,0548] | < 0,0001 |
| ReW quantis − Ridge | +0,0328 | [+0,0277; +0,0379] | < 0,0001 |

## Leitura

1. **O que se confirma:** a ReW bate com folga a n-tuple Regression Network (MAE 25% menor) e fica bem
   atrás dos modelos de boosting, como no artigo.
2. **O que não se confirma: a ClusReW piora a ReW** (+0,006 de MAE, significativo). No House Prices,
   o artigo relata a ClusReW com MAE 30% menor que a ReW (0,194 contra 0,278). Aqui, no mesmo tipo de
   dado e com a grade do artigo, ela não ganhou em nenhuma das duas escolhas. Isso repete o que o
   experimento principal já tinha mostrado (+0,0014 de RMSE, não significativo).
3. **A grade do artigo corta a ReW.** A escolha honesta caiu sempre na borda: tupla 30 nas 10 rodadas e
   25 ou 30 bits por variável. No experimento principal, com até 512 bits e tupla até 64, a mesma ReW
   chega a RMSE 0,155 (aqui 0,167, com menos treino: 2/3 contra 4/5).
4. **O termômetro por quantis melhora 11% o MAE** em relação ao linear do artigo, na mesma grade.
5. **A mediana não é a melhor média.** O artigo relata a mediana como a melhor média da ReW no House
   Prices; com a mediana correta (a da wisardpkg tem erro de índice e devolve NaN quando falta voto),
   a exponencial foi escolhida em todas as rodadas e a mediana em nenhuma.
6. **Escolher no teste infla pouco, mas infla:** 0,001 de MAE na ReW (a melhor configuração é estável)
   e 0,007 na n-tuple. O desvio-padrão entre rodadas fica entre 0,002 e 0,006, nunca 0 como no artigo.

## Limitações

- O artigo usou o `train.csv` do Kaggle (1.460 casas); aqui é o Ames completo. Com o arquivo do Kaggle
  em `data/`, a mesma rodada sai com `--dados`.
- A escala do alvo no artigo não aparece no texto, então os MAE dele (0,194 a 0,302) não se comparam
  direto com os daqui.
- A grade da ClusReW é pequena (4 combinações) e herda a ReW escolhida pela validação.
