<!-- wnn-ames/data/LEIA-ME.md -->
# Dados

Baixe o dataset em <https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset>
e salve o CSV nesta pasta como `AmesHousing.csv` (ou aponte outro caminho com
`--dados caminho.csv`).

O carregador aceita os dois formatos que circulam com esse nome:

| arquivo | linhas | nomes de coluna |
|---|---|---|
| AmesHousing.csv do De Cock (2011) | 2930 | `Gr Liv Area`, `SalePrice`, ... |
| train.csv da competicao do Kaggle | 1460 | `GrLivArea`, `SalePrice`, ... |

Os nomes sao canonizados (minusculas, sem espacos e simbolos) antes de qualquer
uso, entao os dois funcionam sem ajuste. Coluna fora do esperado, valor ordinal
fora da escala ou alvo nao positivo interrompem a carga com a mensagem do problema.

O CSV nao vai para o git (`.gitignore`).
