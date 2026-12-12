<!-- wnn-ames/CHANGELOG.md -->
# Histórico de mudanças

## Não lançado

- Triagem exploratória dos próximos passos da ReW (`experimentos/proximos_passos.py`,
  resultados em `docs/proximos-passos.md`); nada entra no pacote nem no relatório.
- Rascunhos de issues para a wisardpkg com reproduções mínimas (`docs/relatos-wisardpkg.md`,
  `experimentos/reproducoes_wisardpkg.py`).
- Roteiro para reproduzir e estender o artigo da ReW (`docs/roteiro.md`).
- ReW em numpy (`wnn_ames/rew.py`, `backend = "numpy"` nas configurações): mesmas predições da
  wisardpkg (testes de igualdade e `experimentos/conferir_rew_numpy.py`), votos por RAM, "sem voto"
  pela contagem, `partial_fit` e médias novas ou corrigidas. As funções de mapeamento e validação
  passaram de `wnn.py` para `rew.py` (`wnn.py` continua exportando os mesmos nomes).
- Métricas novas no protocolo: viés, mediana do erro absoluto, MSLE e MAPE; baseline
  `gradient_boosting` (o GradientBoost do artigo).
- Protocolo do artigo (`experimentos/protocolo_artigo.py`, resultados em `docs/protocolo-artigo.md`):
  10 divisões 2/3–1/3 com a grade do artigo, escolha no teste contra escolha honesta.
- Bits por importância no `Binarizer` (`importancia` na grade da ReW) e, na ReW em numpy,
  predição leave-one-out exata, esquecimento (`decay`) e média aritmética.
- Extensões da ReW (`wnn_ames/extensoes.py`): calibração no leave-one-out, ReW nos resíduos de um
  Ridge e boosting de ReWs.
- Avaliação online prequencial (`experimentos/online_prequencial.py`, resultados em `docs/online.md`).
- Próximos passos aprovados (slide 11) no protocolo completo: chave `min_one` na ReW (backend numpy),
  tipo `rew_comite` (média de ReWs com mapeamentos diferentes), `configs/proximos_passos.toml` e
  `experimentos/analise_proximos_passos.py` (confere a ReW em numpy contra a wisardpkg fold a fold e
  para se não bater). Hipóteses e critério em `docs/proximos-passos.md`. Resultado: passos 1 e 3
  melhoram a ReW (juntos, RMSE 0,1440 contra 0,1547); comitê e `minOne = 1` não.
- Outro conjunto: `[dados] conjunto = "parkinsons"` (Parkinson's Telemonitoring da UCI, conferido por
  sha256), métricas em escala original só com alvo em log, `configs/parkinsons.toml` e
  `experimentos/analise_conjunto.py`. Hipóteses e resultados em `docs/confirmacao-parkinsons.md`: o passo 3
  se confirma (melhor em 50 de 50 folds, Δ −0,22 ponto de UPDRS); o passo 1 não (Δ −0,03, Holm p = 0,28).
- `summary_table(df, alvo_log=False)`: com o alvo fora do log (Parkinson's), o `resumo.csv` sai com `rmse`,
  `rmse_dp` e `mae` em vez de `rmse_log`, `rmse_log_dp` e `mae_log` (mesmos números; o Ames não muda).
- Sensibilidade à grade no Parkinson's: `configs/parkinsons_grade_maior.toml` (ReW até 1.024 bits e tupla
  56, só a referência e o passo 3); hipótese S3 em `docs/confirmacao-parkinsons.md`. Resultado: o passo 3 segue
  melhor que a referência (Δ −0,18 ponto, melhor em 50 de 50 folds, p = 7·10⁻⁴).
- As 8 issues da wisardpkg prontas para publicar (`docs/issues-wisardpkg/`), com reproduções que
  rodam sem o código deste projeto.
- Tipos de modelo `rew_calibrada`, `rew_residuo` e `rew_boost`; ClusReW própria (`ClusReWNumpy`);
  `configs/trabalhos_futuros.toml` e `experimentos/comparar_com_referencia.py`. Resultados em
  `docs/trabalhos-futuros.md` e resumo geral em `docs/resumo-extensoes.md`.
- Retorno da professora sobre a apresentação de 10 minutos (`docs/apresentacao.md`). Triagem dos especialistas
  nas pontas (`experimentos/triagem_especialistas.py`): nenhum supera a calibração (os de 20% pioram,
  Δ +0,0052, Holm p = 0,017; os de 40% empatam); o gargalo é o acionamento, e o protocolo completo não foi
  rodado. Estatísticas da apresentação (`experimentos/estatisticas_apresentacao.py`): estatísticas dos 50
  folds, desvios padrão (do RMSE, dos tempos, do viés por faixa e das diferenças fold a fold), Ames ×
  Parkinson's e a calibração num fold, conferidos contra as análises de cada experimento.
- Versionadas também as execuções que a apresentação usa: `results/proximos_passos_protocolo`,
  `results/parkinsons`, `results/parkinsons_grade_maior`, `results/triagem_trabalhos_futuros`,
  `results/triagem_especialistas` e `results/estatisticas_apresentacao` (`.gitignore`).

## 0.2.0 — 29/11/2026

- Execução paralela sem o `max_tasks_per_child` do `ProcessPoolExecutor`, que trava no Python 3.14:
  cada lote de tarefas roda num executor próprio, e um vigia aborta se houver tarefa pendente sem
  processo vivo (`wnn_ames/pool.py`). Testes do pool e um teste ponta a ponta (paralelo = serial).
- Execução de referência versionada (`results/experimento`) e `.gitattributes` com LF.
- Versões fixadas em `requirements-lock.txt` (instalação com `-c`).
- Pacote instalável (`pyproject.toml`, `pip install -e .`), ruff (E, F, W, B) e `zip(strict=True)`.
- `resultados.csv` igual numa execução nova e numa retomada (parâmetros em tupla, como as camadas
  do MLP, saíam `(128,)` numa e `[128]` na outra).
- CI no GitHub Actions: Windows com Python 3.14 e Linux com Python 3.13.
- Instalação no Windows com Python 3.14, `.venv` e Build Tools 2026 (README).
- Experimento completo reproduzido no Windows: 8 de 9 modelos iguais à referência; o XGBoost muda
  pouco por causa do sorteio de `subsample`/`colsample_bytree` (README).

## 0.1.0 — 24/11/2026

- Entrega do trabalho individual: código, configurações, testes, execução de referência
  (10 × 5-fold), notebook do relatório e README.
