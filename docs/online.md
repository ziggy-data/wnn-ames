<!-- wnn-ames/docs/online.md -->
# Aprendizado online: avaliação prequencial em ordem de venda

Fase 4 do roteiro. "Online learning" está entre as palavras-chave do artigo da ReW, e o argumento a
favor das redes sem peso é que elas aprendem em uma passada e podem ser atualizadas sem retreinar.
Aqui isso é medido no Ames, na ordem em que as casas foram vendidas.

```powershell
python experimentos/online_prequencial.py --saida results/online
```

No PC (Windows, Python 3.14), levou 74 s.

## Como foi feito

- 2.925 casas ordenadas por mês de venda (janeiro de 2006 a julho de 2010, 55 meses). 2006 é o
  aquecimento (625 casas). De 2007 em diante, cada mês é previsto **antes** de entrar no treino, e só
  então os modelos são atualizados com ele: 43 meses, 2.300 previsões.
- **ReW online:** pré-processamento e termômetro por quantis fixados no aquecimento; a cada mês, um
  `partial_fit` com as casas do mês. Com esquecimento, os contadores e as somas são multiplicados por
  λ = 0,98 ou 0,95 antes de cada mês (as vendas antigas pesam menos).
- **ReW retreinada:** pré-processamento, termômetro e ReW refeitos todo mês com tudo o que já passou.
- **Ridge e XGBoost** retreinados todo mês; **versões estáticas** (só o aquecimento) de ReW, Ridge e
  XGBoost.
- ReW com a configuração do experimento principal: 512 bits por variável, tupla 40, média exponencial.
  XGBoost com profundidade 3, 1.500 árvores e taxa 0,03.

## Resultados (2007 a 2010)

| Modelo | RMSE | MAE (US$) | RMSE 2007 | 2008 | 2009 | 2010 | Custo das atualizações |
|---|---|---|---|---|---|---|---|
| XGBoost retreinado | **0,1191** | 13.100 | 0,1102 | 0,1195 | 0,1158 | 0,1405 | 35,5 s |
| Ridge retreinado | 0,1197 | 13.669 | 0,1103 | 0,1194 | 0,1151 | 0,1447 | 4,5 s |
| XGBoost estático | 0,1278 | 14.158 | 0,1080 | 0,1291 | 0,1270 | 0,1598 | — |
| Ridge estático | 0,1289 | 15.016 | 0,1144 | 0,1292 | 0,1285 | 0,1545 | — |
| ReW retreinada | 0,1593 | 18.277 | 0,1456 | 0,1590 | 0,1538 | 0,1932 | 17,5 s |
| ReW online | 0,1611 | 18.324 | 0,1490 | 0,1624 | 0,1551 | 0,1905 | 3,0 s |
| ReW online, λ = 0,98 | 0,1611 | 18.333 | 0,1490 | 0,1623 | 0,1551 | 0,1906 | 3,2 s |
| ReW online, λ = 0,95 | 0,1611 | 18.349 | 0,1490 | 0,1623 | 0,1552 | 0,1909 | 3,1 s |
| ReW estática | 0,1658 | 19.293 | 0,1492 | 0,1679 | 0,1614 | 0,1988 | — |

Custo = tempo somado de todos os treinos e atualizações (na ReW online, inclui o treino do
aquecimento). Os meses têm de 8 a 122 vendas, então o erro mensal oscila bastante; por isso a tabela
agrega por ano.

## Leitura

1. **A atualização incremental funciona:** a ReW online fica a 0,0018 da retreinada (erra menos em
   21 dos 43 meses) com um sexto do custo, e melhora a ReW estática em 33 dos 43 meses.
2. **O esquecimento não ajuda aqui**, porque os preços do Ames são estáveis no período (mediana entre
   155 e 165 mil dólares por ano). O mecanismo funciona (os testes conferem), mas sem mudança de regime
   não há o que esquecer.
3. **O custo menor não fecha a distância de erro:** até Ridge e XGBoost **estáticos**, treinados só
   com 2006, erram menos (0,128) que a ReW atualizada todo mês (0,161). Com 2.900 casas, retreinar o
   Ridge todo mês custa 4,5 s no total; a vantagem de custo da ReW só pesaria com fluxos muito maiores
   ou hardware restrito, o cenário que o artigo tem em mente (sensores).
4. A ReW online perde pouco por fixar o termômetro no aquecimento (0,1611 contra 0,1593 da retreinada,
   que refaz os limiares todo mês).

## Limitações

- Um único fluxo, sem mudança de preço relevante: o teste do esquecimento ficou sem objeto.
- O custo foi medido num PC de mesa; não diz nada sobre dispositivos pequenos.
