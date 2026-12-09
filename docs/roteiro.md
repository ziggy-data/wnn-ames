<!-- wnn-ames/docs/roteiro.md -->
# Roteiro: reproduzir e estender o artigo da ReW

Plano de trabalho a partir de 29/11/2026. Cada etapa termina com testes, ruff, uma entrada no
CHANGELOG e um commit na branch `desenvolvimento`. O `main` continua sendo a versão entregue
(v0.2.0); o merge no `main` é decisão do Reinaldo, pelo pull request.

## Base

- **Artigo:** Lusquino Filho, L. A. D. et al. Extending the weightless WiSARD classifier for
  regression. *Neurocomputing* 416, 280–291, 2020. ReW e ClusReW na produção de óleo de palma
  (KDD18) e em três datasets clássicos de regressão.
- **Origem:** Lusquino Filho et al. Prediction of palm oil production with an enhanced n-tuple
  regression network. ESANN 2019.
- **Tese do primeiro autor** (PESC/COPPE/UFRJ, 2021), capítulo 5: o mesmo estudo ampliado, com
  House Prices (o `train.csv` do Kaggle, 1.460 casas do Ames), Parkinson's Telemonitoring e CalCOFI,
  e ensembles de ReW (ingênuo, bagging, boosting).

Protocolo do artigo, pelo que deu para ler: uma divisão treino/teste (973/480 no House Prices),
10 rodadas, só MAE, termômetro de 5 a 30 bits igual para todas as variáveis numéricas, one-hot nas
categóricas, baselines n-tuple Regression Network, GradientBoost e XGBoost. No House Prices:
ReW 0,278 ± 0 (mediana), ClusReW 0,194 ± 0, n-tuple 0,302 ± 0; a escala do alvo não aparece no
texto.

Trabalhos futuros listados no artigo do ESANN e na tese: outros datasets; novas políticas de
atualização do y parcial; tupla diferente (e suavização) por discriminador da ClusReW; políticas de
predição da ClusReW que combinem os discriminadores; outras médias e kernels; outras combinações de
pré-processamento (o termômetro não foi ajustado por variável "por falta de tempo"); ensembles com
bootstrap, poda e membros diversos (AdaBoost); mais métricas (erro médio, MSLE, desvio absoluto
mediano, R²); comparação com modelos profundos; aprendizado online (palavra-chave do artigo).

## Regras de trabalho

- **Hipótese e critério antes de rodar.** Cada experimento novo diz o que espera e o que conta como
  sucesso antes de ver o resultado. Triagem (configuração fixa, mesmos folds) separa o que vale a
  pena; só o que passa vai para o protocolo completo (10 × 5-fold, busca interna, t corrigido + Holm).
- **Critério de passagem da triagem:** Δ RMSE < 0 com IC 95% inteiro abaixo de zero e p de Holm < 0,05.
- **A referência não muda.** `results/experimento` continua reproduzível com a wisardpkg; experimentos
  novos gravam em pastas próprias.
- **Fail-fast, sementes e baseline** em tudo, como no resto do projeto.
- **Rodadas longas:** primeiro a configuração rápida; o experimento completo roda no PC (Ryzen 9,
  4+ processos) quando a ponte estiver disponível, senão no contêiner (2 processos).

## Fases

### Prioridade — Próximos passos aprovados (03/12/2026)
O plano aprovado pela professora são os cinco próximos passos do slide 11 dos resultados. Eles passam
na frente das outras fases (a 3b fica pausada).
- [x] P.1 Os passos 1 a 4 no protocolo completo (`configs/proximos_passos.toml`), com hipóteses e
      critério escritos antes de rodar (`docs/proximos-passos.md`).
- [x] P.2 Análise com as conferências que param (`experimentos/analise_proximos_passos.py`).
- [x] P.3 Slides novos com os resultados dos passos (`proximos_passos_resultados.pptx`, 12 slides, fora do
      repositório, como os slides de resultados).
- [ ] P.4 Passo 5: publicar os relatos da wisardpkg (prontos em `docs/issues-wisardpkg/`; depende da
      conta do Reinaldo no GitHub).
- [x] P.5 Confirmação dos passos 1 e 3 no Parkinson's (5.1) e a apresentação oficial de 10 minutos com os
      passos e a confirmação (`apresentacao_oficial_proximos_passos.pptx`, 13 slides, fora do repositório).

### Fase 0 — Versionamento
- [ ] Repositório privado no GitHub (o Reinaldo cria) e acesso para esta sessão.
- [ ] Push de `main`, das tags `v0.1.0` e `v0.2.0` e de `desenvolvimento`; CI verde.
- [ ] Pull request `desenvolvimento` → `main` em rascunho, para revisão.

### Fase 1 — ReW própria em numpy
Motivo: a wisardpkg não expõe os votos por RAM, tem bugs nas médias e vaza memória na ClusReW. Com
uma ReW própria e comprovadamente igual à da biblioteca, os trabalhos futuros (médias novas, ClusReW
com combinação, online, boosting) ficam possíveis e baratos.
- [x] 1.1 `wnn_ames/rew.py`: mesma semântica da wisardpkg (bit j da tupla vale 2^j no endereço,
      contadores e somas acumulados na ordem do treino, minZero/minOne, médias da biblioteca no modo
      compatível, inclusive a exponencial com o +1).
- [x] 1.2 Médias corrigidas e novas: exponencial sem o +1, mediana correta, geométrica por logaritmos,
      média aparada.
- [x] 1.3 Votos por RAM expostos; "sem voto" detectado pela contagem, não pelo 0,0.
- [x] 1.4 `partial_fit` incremental, com o mesmo resultado de treinar tudo de uma vez.
- [x] 1.5 Integração: `backend = "numpy"` na ReW das configurações (o padrão continua `wisardpkg`).
- **Critério:** predições iguais às da wisardpkg em dados sintéticos e no Ames, para várias tuplas,
  médias e minZero/minOne (simples e harmônica bit a bit; potência e exponencial até 1e-12 relativo);
  `partial_fit` em blocos igual ao `fit`; treino pelo menos tão rápido quanto o da biblioteca.

### Fase 2 — Alinhamento com o artigo
- [x] 2.1 Métricas pedidas na tese: erro médio (viés), mediana do erro absoluto, MSLE, além de RMSE,
      MAE e R² (em log e em US$).
- [x] 2.2 Baselines do artigo: n-tuple Regression Network (a ReW com média simples é o estimador de
      Kolcz e Allinson) e GradientBoosting do scikit-learn.
- [x] 2.3 Protocolo do artigo: divisão 2/3–1/3 em 10 rodadas (com sementes diferentes), MAE, termômetro
      de 5 a 30 bits igual para todas as variáveis, one-hot nas categóricas, busca de tupla. Rodar no
      Ames completo e, se houver o `train.csv` do Kaggle, no subconjunto que o artigo usou.
- **Critério:** tabela "protocolo do artigo × nosso protocolo" com os mesmos modelos e discussão das
  diferenças (variância zero entre rodadas, mediana, escala do alvo).

### Fase 3 — Trabalhos futuros do artigo
- [x] 3.1 Termômetro ajustado por variável: bits ∝ |Spearman|^γ, γ ∈ {0, 1, 2} na busca interna.
      H: menor RMSE sem custo extra (a triagem deu −0,007).
- [x] 3.2 Novas políticas para o y parcial: ReW sobre os resíduos de um Ridge; gradient boosting com
      ReW (M estágios, encolhimento η); calibração isotônica fora da amostra. H: reduzem o encolhimento
      e o viés nas pontas.
- [x] 3.3 Outras médias: mediana correta, média aparada, RAMs ponderadas pela contagem (kernel).
      H: médias robustas ou ponderadas reduzem o erro. **Resultado: não; nenhuma bate a exponencial.**
- [x] 3.4 ClusReW própria: mapeamento e tupla por discriminador, predição combinando os discriminadores
      (média ponderada pelos scores) contra o vencedor único. H: a combinação supera o vencedor único.
      **Resultado: supera o vencedor único, mas nenhuma variante agrupada bate a ReW única.**
- [x] 3.5 Ensembles como a tese pede (bootstrap, poda por OOB, membros diversos). H: pouco ganho,
      porque a variância do mapeamento não é a fonte principal de erro; só se 3.2 não resolver.
      **Resultado: o comitê de mapeamentos não ganhou (−0,0013, n.s.) e o boosting de 3.2 resolve o
      viés; bagging não foi adiante.**

### Fase 3b — Controles do resultado principal (03/12/2026; pausada)
O híbrido Ridge + ReW nos resíduos empatou com o XGBoost. Falta saber se o ganho é da ReW ou de
qualquer corretor local. Triagem nos mesmos 50 folds, com os resíduos fora da amostra do mesmo Ridge
para todos os corretores e o peso λ estimado fora da amostra (leave-one-out na ReW, OOB no Random
Forest, 5 folds nos demais).
- [ ] 3b.1 Corretores nos resíduos do Ridge: ReW (a configuração mais escolhida no protocolo completo),
      kNN (k = 5, 10, 20), Random Forest e XGBoost.
      H1: o kNN, também uma memória local, ganha parecido com a ReW (então o ganho não é específico da
      rede sem peso). H2: Random Forest e XGBoost ganham mais que a ReW.
- [ ] 3b.2 ReW nos resíduos do XGBoost. H3: não melhora o XGBoost (sobra pouco erro local).
- **Critério:** t corrigido com Holm, como antes; comparar cada corretor com Ridge + ReW e com o Ridge.

### Fase 4 — Aprendizado online
- [x] 4.1 Ordem temporal da venda (2006–2010, atravessa 2008) e avaliação prequencial: cada mês é
      previsto antes de entrar no treino.
- [x] 4.2 ReW atualizada casa a casa (`partial_fit`) contra Ridge e XGBoost retreinados todo mês e
      contra modelos treinados só no início; erro por período e custo acumulado de atualização.
- H: a ReW se atualiza com custo muito menor e acompanha a mudança de preço; o XGBoost retreinado
  continua mais preciso.

### Fase 5 — Generalização
- [x] 5.1 Parkinson's Telemonitoring (UCI): confirmação dos passos 1 e 3 (`docs/confirmacao-parkinsons.md`).
      O passo 3 se confirma (melhor em 50 de 50 folds); o passo 1 não (as variáveis têm importância
      parecida). O House Prices do Kaggle não confirma nada: são as mesmas casas do Ames.
- [x] 5.1b Parkinson's com grade maior para a ReW (até 1.024 bits e tupla 56): o passo 3 segue melhor
      em 50 de 50 folds (Δ −0,18); a referência ainda escolhe o canto novo em 44 de 50 (limitação).
- [ ] 5.1c Parkinson's com folds por paciente (erro para pacientes novos).
- [ ] 5.2 Mesmo protocolo e Friedman + Nemenyi entre datasets (Demšar, 2006).

### Fase 6 — Relatório
- [ ] 6.1 Notebook: reprodução do artigo, extensões, online, limitações; slides.
      (Feito o resumo em `docs/resumo-extensoes.md`; o notebook e os slides ficam para depois.)
- [x] 6.2 Relatos da wisardpkg revisados com a saída do build do Windows.
- [ ] 6.3 Mensagem para a professora: escala do alvo, divisão e versão da wisardpkg usadas no artigo.

## O que depende do Reinaldo
- Criar o repositório no GitHub e dar acesso a esta sessão.
- Baixar o `train.csv` do Kaggle House Prices (o Parkinson's já está no PC, conferido pelo sha256).
- Conversar com a professora sobre os detalhes do artigo.
- Decidir os merges no `main`.

## Andamento
| Data | Etapa | Resultado |
|---|---|---|
| 29/11/2026 | Triagem dos próximos passos | `docs/proximos-passos.md` |
| 29/11/2026 | Relatos da wisardpkg | `docs/relatos-wisardpkg.md` |
| 30/11/2026 | Fase 1: ReW em numpy | igual à biblioteca no Ames (simples e harmônica bit a bit; potência e exponencial até 1 ULP), ~2× mais rápida, metade da memória |
| 30/11/2026 | Fase 2: métricas, GradientBoosting, protocolo do artigo | `docs/protocolo-artigo.md`: ReW bate a n-tuple; ClusReW piora a ReW (contra o artigo); grade do artigo corta a ReW na borda |
| 30/11/2026 | Relatos conferidos no Windows | mesma saída; vazamento da ClusReW maior (+110 MB) |
| 30/11/2026 | Fase 4: online prequencial | `docs/online.md`: ReW online a 0,002 da retreinada com 1/6 do custo; esquecimento sem efeito (preços estáveis); Ridge/XGBoost estáticos ainda erram menos |
| 30/11/2026 | Fase 3: triagem dos trabalhos futuros | `docs/trabalhos-futuros.md`: Ridge + ReW nos resíduos 0,1116 (bate o Ridge, empata com o XGBoost); boosting de ReWs 0,1416; calibração LOO = 5 folds com 1/3 do custo |
| 30/11/2026 | Fase 3: ClusReW própria | combinação > vencedor único; nenhuma variante agrupada bate a ReW única |
| 30/11/2026 | Fase 3: protocolo completo | Ridge + ReW nos resíduos 0,1111: bate o Ridge em 50/50 folds e empata com o XGBoost (0,1101, p = 0,51); boosting 0,1421, calibrada 0,1443, importância 0,1481 |
| 03/12/2026 | Próximos passos aprovados no protocolo completo | `docs/proximos-passos.md`: passos 1 e 3 melhoram (1 + 3: 0,1440 contra 0,1547, viés nas pontas pela metade); comitê e minOne não; ReW em numpy = wisardpkg nos 50 folds |
| 03/12/2026 | Passo 5: issues da wisardpkg | `docs/issues-wisardpkg/`: 8 issues com reprodução independente, prontas para publicar |
