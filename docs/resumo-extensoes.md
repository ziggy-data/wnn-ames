<!-- wnn-ames/docs/resumo-extensoes.md -->
# Reprodução e extensão do artigo da ReW: resumo

Reinaldo A. Simoes · Redes Neurais Sem Peso · PESC/COPPE/UFRJ · branch `desenvolvimento`

Este resumo junta o trabalho feito depois da entrega (v0.2.0), seguindo `docs/roteiro.md`. Base:
Lusquino Filho et al., *Extending the weightless WiSARD classifier for regression*, Neurocomputing 416
(2020), a tese do primeiro autor (PESC, 2021) e o artigo do ESANN 2019. Cada seção aponta para o
documento com os detalhes; todos os números são do Ames (2.925 casas, alvo log(preço)).

## 1. O que foi construído

- **ReW em numpy** (`wnn_ames/rew.py`): mesmas predições da wisardpkg (simples e harmônica bit a bit;
  potência e exponencial até 1 ULP, em Linux e Windows), ~2× mais rápida, metade da memória. Abre o que
  a biblioteca fecha: votos por RAM, "sem voto" pela contagem (alvo com sinal), treino incremental,
  esquecimento, médias corretas (mediana, geométrica, exponencial sem o +1) e a **predição
  leave-one-out exata sem retreinar** (tira de cada RAM a contribuição do próprio exemplo).
- **Extensões** (`wnn_ames/extensoes.py`): calibração no leave-one-out, Ridge + ReW nos resíduos,
  boosting de ReWs e uma ClusReW própria; bits por importância no `Binarizer`.
- **Experimentos** (`experimentos/`): protocolo do artigo, triagens, online e comparação com a
  referência; todos com sementes, fail-fast e os mesmos folds do experimento principal.
- **Relatos para a wisardpkg** (`docs/relatos-wisardpkg.md`): 8 problemas com reprodução mínima e o
  trecho do fonte (Median, GeometricMean, ExponentialMean, tupla acima de 64, ignoreZero na regressão,
  vazamento da ClusReW, mapeamento por `time(NULL)`, `getVotes` não exposto). Não enviados.

## 2. O protocolo do artigo no Ames (`docs/protocolo-artigo.md`)

10 divisões 2/3–1/3, a grade do artigo (termômetro de 5 a 30 bits igual para todas as variáveis, tupla
de 5 a 30), escolha da configuração no teste (como o artigo parece ter feito) ou por validação interna.

- **Confirma:** a ReW bate a n-tuple Regression Network (MAE −25%) e fica bem atrás de GradientBoost e
  XGBoost.
- **Não confirma:** a ClusReW **piora** a ReW (+0,006 de MAE, significativo); o artigo relata −30% no
  House Prices.
- A grade do artigo corta a ReW (a escolha cai sempre na borda: tupla 30, 25–30 bits); o termômetro por
  quantis melhora 11% sobre o linear; a mediana correta nunca é a melhor média; escolher no teste infla
  pouco (0,001 de MAE na ReW); o desvio entre rodadas nunca é 0.

## 3. Trabalhos futuros do artigo (`docs/trabalhos-futuros.md`)

Triagem nos 50 folds do experimento principal, configuração fixa (RMSE; base ReW 0,1545; Ridge 0,1131;
XGBoost 0,1101):

| Trabalho futuro | Resultado | RMSE |
|---|---|---|
| Termômetro ajustado por variável (bits ∝ \|Spearman\|^2) | −0,0070, sem custo extra | 0,1475 |
| Nova política para o y parcial: calibração (isotônica, leave-one-out) | −0,0069; igual à de 5 folds com 1/3 do custo | 0,1476 |
| Os dois juntos | −0,0097 | 0,1448 |
| Ensemble: boosting de ReWs (10 estágios) | −0,0129; melhor variante só com redes sem peso | 0,1416 |
| Nova política para o y parcial: a RAM guarda o resíduo do Ridge | bate o Ridge (−0,0015, significativo) e empata com o XGBoost | **0,1116** |
| Outras médias (mediana, aparada, geométrica corretas) | nenhuma bate a exponencial | ≥ 0,1545 |
| ClusReW com tupla por discriminador e predição combinada | combinar é melhor que o vencedor único, mas nenhuma bate a ReW única | ≥ 0,1618 |

A leitura central: o erro da ReW neste problema é **viés de encolhimento** (as casas baratas saem caras
e as caras saem baratas), não variância. O que corrige o viés (calibração, boosting, resíduos de um
modelo global) funciona; o que só reduz variância (comitê de mapeamentos, agrupamento) não.

## 4. Aprendizado online (`docs/online.md`)

Previsão mês a mês em ordem de venda (2007–2010), antes de treinar com o mês:

- A ReW atualizada com `partial_fit` fica a 0,002 de RMSE da ReW retreinada todo mês, com um sexto do
  custo, e melhora a estática em 33 de 43 meses.
- O esquecimento não muda nada (preços estáveis no período).
- Ridge e XGBoost, mesmo estáticos, erram menos que a ReW atualizada: a vantagem de custo da ReW não
  compensa a distância de erro num problema deste tamanho.

## 5. Protocolo completo das extensões (`docs/trabalhos-futuros.md`, seção 3)

Mesmo protocolo do experimento principal (busca interna, 50 folds pareados), RMSE:

| Modelo | RMSE | vs Ridge | vs XGBoost |
|---|---|---|---|
| XGBoost (referência) | 0,1101 | | |
| **Ridge + ReW nos resíduos** | **0,1111** | −0,0019, melhor em 50/50 (p < 0,001) | +0,0011 (p = 0,51) |
| Ridge (referência) | 0,1131 | | |
| Boosting de ReWs | 0,1421 | | |
| ReW calibrada | 0,1443 | | |
| ReW com bits por importância | 0,1481 | | |
| ReW (referência) | 0,1547 | | |

As três extensões só com ReW melhoram a ReW de referência em 49 ou 50 dos 50 folds, mas continuam longe
dos baselines. A ReW como corretora dos resíduos do Ridge bate o Ridge em todos os folds e empata com o
XGBoost: a rede sem peso funciona como corretor local de um modelo global.

## 6. O que falta

- Outros datasets do artigo (House Prices do Kaggle, Parkinson's Telemonitoring): dependem do download.
- Confirmar com a professora a escala do alvo, a divisão e a versão da wisardpkg usadas no artigo.
- Repositório no GitHub (push, CI e pull request).
