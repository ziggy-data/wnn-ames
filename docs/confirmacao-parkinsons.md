<!-- wnn-ames/docs/confirmacao-parkinsons.md -->
# Confirmação dos passos 1 e 3 fora do Ames: Parkinson's Telemonitoring

Os passos 1 (bits por importância) e 3 (calibração isotônica) melhoraram a ReW no Ames
(`docs/proximos-passos.md`), mas foram propostos olhando o próprio Ames. Esta rodada repete o mesmo
protocolo num conjunto independente, um dos três da tese do primeiro autor do artigo da ReW.

## Dados

Parkinson's Telemonitoring (UCI, id 189; Tsanas, Little, McSharry e Ramig, *IEEE Transactions on
Biomedical Engineering* 57(4), 2010): 5.875 gravações de voz de 42 pacientes com Parkinson inicial,
de 101 a 168 gravações por paciente (mediana 141), sem faltantes. Arquivo oficial conferido por sha256
(`wnn_ames.data.PARKINSONS_SHA256`; como obter em `data/LEIA-ME.md`).

- **Alvo:** `total_UPDRS`, em pontos da escala (média 29,0; desvio-padrão 10,7; de 7 a 55), sem log.
- **Preditores:** as 16 medidas de voz, que é o objetivo declarado do conjunto. Paciente, idade, sexo,
  tempo no estudo e o `motor_UPDRS` ficam de fora.

## Desenho

`configs/parkinsons.toml`: o protocolo dos slides (10 × 5-fold sorteado, semente 2026, busca interna
3-fold) e as mesmas grades: os cinco baselines (média, Ridge, Random Forest, XGBoost, MLP) e a ReW
termômetro por quantis (bits 64/128/256/512, tupla 24/32/40/48, as 4 médias da biblioteca), em numpy.

| Modelo | O que muda em relação à referência |
|---|---|
| `rew_quantis_numpy` | nada (referência) |
| `rew_p1_importancia` | bits ∝ \|Spearman\|^γ, γ ∈ {0, 1, 2} na busca |
| `rew_p3_calibrada` | calibração isotônica nas predições leave-one-out do treino |
| `rew_p1_p3` | os dois |

Comitê e `minOne` ficam de fora: não ajudaram no Ames.

**Limitação conhecida antes de rodar:** com folds sorteados, o mesmo paciente cai no treino e no teste,
e o UPDRS foi interpolado linearmente entre as consultas. Isso infla o resultado de todos os modelos.
A comparação entre as variantes da ReW continua justa (mesmos folds para todas), mas o erro absoluto não
vale para pacientes novos; para isso seriam precisos folds por paciente.

## Hipóteses (escritas antes de rodar)

- **H1 (passo 1):** melhora a ReW de referência.
- **H3 (passo 3):** melhora a ReW e reduz o viés nos quintis extremos do UPDRS (superestima menos os
  menores e subestima menos os maiores).
- **H5 (1 + 3):** o menor erro entre as ReWs.
- Sem hipótese formal sobre os baselines; com folds sorteados, espera-se Random Forest e XGBoost na frente.

## Critério

- **Primário:** cada passo contra `rew_quantis_numpy`, t corrigido (Nadeau-Bengio), Holm sobre as 3
  comparações. "Melhora" = IC 95% de Δ inteiro abaixo de zero e p de Holm < 0,05; "piora" = IC inteiro
  acima de zero e p de Holm < 0,05; o resto é "sem diferença". É o critério do Ames.
- **Secundário:** todos os pares entre os 9 modelos (Holm), ranking médio de Friedman/Nemenyi, erro e
  viés por quintil do UPDRS (viés = média de previsto / real − 1), escolhas da busca, custo e bits por
  variável no passo 1.

## Como rodar

```powershell
python -m wnn_ames.run --config configs/parkinsons.toml
python experimentos/analise_conjunto.py results/parkinsons --config configs/parkinsons.toml
```

## Resultados

(a preencher depois da rodada)
