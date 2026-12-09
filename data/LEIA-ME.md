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

## Parkinson's Telemonitoring (confirmação fora do Ames)

Usado por `configs/parkinsons.toml`. Baixe o zip oficial da UCI
(<https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring>) e extraia
`parkinsons_updrs.data` nesta pasta. O carregador confere o sha256 do arquivo
(`f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39`) e para se for outro.

Licença CC BY 4.0. Citação pedida pelos autores: A. Tsanas, M. A. Little, P. E. McSharry e
L. O. Ramig, "Accurate telemonitoring of Parkinson's disease progression by non-invasive speech
tests", *IEEE Transactions on Biomedical Engineering* 57(4), 2010.

O arquivo também não vai para o git (`.gitignore`).
