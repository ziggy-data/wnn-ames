<!-- wnn-ames/docs/apresentacao.md -->
# Apresentação de 10 minutos e o retorno da professora

A apresentação para a turma conta a história do trabalho em 22 slides (mais 4 extras para as perguntas):
as três perguntas da proposta, o viés da ReW, as quatro propostas combinadas, a prova no Parkinson's e o
placar. O retorno sobre ela trouxe seis pontos; este documento registra o que foi feito em cada um e de onde
vêm os números novos.

## O que foi pedido e o que mudou

1. **Explicar melhor as calibrações.** Um slide novo mostra a calibração num fold real (execução 1, fold 1):
   a previsão leave-one-out da ReW contra o preço real de cada casa do treino e a escada da isotônica. Um
   extra compara as calibrações testadas, todas com a mesma ReW e os mesmos folds.
2. **"Posição da memória" no lugar de "endereço".** Trocado em todo o deck e no roteiro.
3. **Testar especialistas nas pontas**, já que o comitê de 5 ReWs (proposta 2) não ajudou. Triagem abaixo.
4. **Falar "5 folds com 10 execuções" e mostrar as estatísticas dos folds.** Todo resultado vem com o desvio
   padrão entre os 50 folds, e um extra traz média, desvio, menor e maior fold e o desvio entre execuções.
5. **O Parkinson's é diferente**, e por isso a proposta 1 não se repetiu. Um slide mostra o porquê (abaixo).
6. **Deixar claro o objetivo no Parkinson's**: estimar a gravidade dos sintomas (UPDRS)
   pela voz, como no Ames se estima o preço, com o que se esperava escrito antes de rodar.

## Convenção do ±

Todo "±" é o desvio padrão amostral (n − 1) entre os 50 folds (10 execuções de 5-fold, semente 2026). Numa
diferença (Δ), é o desvio das diferenças fold a fold, a mesma variação que o t corrigido usa. O desvio entre
folds é grande porque cada fold tem casas mais fáceis ou mais difíceis, para todos os modelos: a ReW vai de
0,126 a 0,209 de RMSE, mas a média de cada execução quase não muda (± 0,0008). Por isso duas barras com
"0,144 ± 0,015" e "0,155 ± 0,017" se cruzam e, mesmo assim, a 1 + 3 vence a ReW original em 49 dos 50
folds (Δ −0,0107 ± 0,0050).

## Especialistas nas pontas

**Ideia (da professora):** em vez de cinco ReWs iguais, uma ReW treinada só nas casas mais baratas e outra só
nas mais caras. A ReW geral, já calibrada, prevê; se a previsão cai nos 20% mais baratos (ou mais caros) do
treino, responde o especialista daquela ponta; no meio, fica a calibrada.

**Desenho** (`experimentos/triagem_especialistas.py`): Ames, os mesmos 50 folds, a ReW fixa das triagens
(termômetro por quantis, 512 bits, tupla 40, média exponencial). Cada especialista tem binarizador próprio
(limiares nas casas dele) e tupla escolhida por leave-one-out no próprio treino (entre 16, 24, 32 e 40).
Variantes: especialistas treinados nos 20% ou nos 40% de cada ponta (troca rígida; os de 40% também com troca
gradual) e oráculos, que acionam pelo preço real do teste (só diagnóstico, não são modelos). O critério,
fixado antes: um especialista só vale um protocolo completo se superar a **calibração**, não só a base
(t corrigido com Holm, p < 0,05).

| Variante | RMSE | Δ contra a calibração | IC 95% do Δ | Melhor em | Holm p |
| --- | --- | --- | --- | --- | --- |
| ReW sem nada (base) | 0,1545 ± 0,0164 | +0,0069 ± 0,0043 | — | — | — |
| Comitê de 5 | 0,1531 ± 0,0164 | +0,0055 ± 0,0045 | — | — | — |
| Calibração isotônica | 0,1476 ± 0,0143 | — | — | — | — |
| Especialistas 20% | 0,1528 ± 0,0153 | +0,0052 ± 0,0035 | 0,0016 a 0,0088 | 2 de 50 | 0,017 |
| Especialistas 40% | 0,1500 ± 0,0158 | +0,0024 ± 0,0036 | −0,0013 a 0,0061 | 14 de 50 | 0,39 |
| Especialistas 40%, suave | 0,1502 ± 0,0156 | +0,0026 ± 0,0038 | −0,0014 a 0,0065 | 14 de 50 | 0,39 |
| Oráculo 20% (diagnóstico) | 0,1321 ± 0,0155 | −0,0155 ± 0,0053 | −0,0210 a −0,0100 | 50 de 50 | — |
| Oráculo 40% (diagnóstico) | 0,1405 ± 0,0158 | −0,0071 ± 0,0050 | −0,0123 a −0,0019 | 46 de 50 | — |

**Resultado:** nenhum especialista supera a calibração; os de 20% pioram, os de 40% empatam. O gargalo é
escolher o especialista: pela previsão calibrada, vão ao das baratas 116 casas por fold e ao das caras 110
(as reais são 118 e 118), com acerto de 80% ± 5% e 87% ± 3%; pela previsão crua, quase igual (81% e 90%).
Quem recebe uma casa que não é da sua ponta erra feio nela. Com o preço real escolhendo (oráculo), o
especialista de 20% ganharia em todos os 50 folds: a ideia tem espaço, falta acionar bem. O comitê, de novo,
empatou com a ReW (Δ −0,0014 ± 0,0012 contra a base, Holm p = 0,068). **Decisão:** sem ganho sobre a
calibração, o protocolo completo não foi rodado. Um próximo passo natural seria acionar melhor, por exemplo
com uma WiSARD classificadora (barata, média ou cara) ou especialistas com mais sobreposição.

## As calibrações, com a mesma ReW e os mesmos folds

Da triagem dos trabalhos futuros (`results/triagem_trabalhos_futuros/`): sem calibrar, 0,1545 ± 0,0164;
reta (linear) no leave-one-out, 0,1505 ± 0,0155 (Δ −0,0041 ± 0,0021); escada (isotônica) no leave-one-out,
0,1476 ± 0,0143 (Δ −0,0069 ± 0,0043); isotônica com 5 folds internos, 0,1478 ± 0,0142 (Δ −0,0068 ± 0,0044),
com mais de 3 vezes o tempo. A inclinação da reta é 1,11: a ReW comprime as previsões cerca de 11% para o
centro. No fold do slide (2.340 casas de treino), nas 10% previsões mais baixas a ReW dizia US$ 99 mil e as
casas valiam 92; nas mais altas, dizia 324 e valiam 347.

## Por que a proposta 1 não se repetiu no Parkinson's

| | Ames | Parkinson's |
| --- | --- | --- |
| \|Spearman\| de cada variável com o alvo | 0,02 a 0,81 | 0,10 a 0,16 |
| Bits por variável com γ = 2 (512 na divisão igual) | 17 a 1.780 | 315 a 742 |
| \|Spearman\| mediano entre as variáveis | 0,10 | 0,66 |
| Dimensão efetiva (participation ratio) | 14,3 | 1,9 |

No Parkinson's, as 16 medidas da voz importam quase igual e dizem quase o mesmo, e 93% da variação do UPDRS
é de um paciente para outro (η² da ANOVA por paciente); dentro do paciente, o \|Spearman\| mediano de
cada medida com o UPDRS é 0,01. A gravação mais parecida (1-vizinho na voz) é do mesmo paciente em 46% das vezes,
com erro de 3,45 pontos contra 14,72 quando é de outro. A proposta 1 não tem o que redistribuir.

## De onde vêm os números

| O quê | Script | Resultados |
| --- | --- | --- |
| Triagem dos especialistas | `experimentos/triagem_especialistas.py` | `results/triagem_especialistas/` |
| Estatísticas dos folds, desvios, Ames × Parkinson's, a calibração num fold | `experimentos/estatisticas_apresentacao.py` | `results/estatisticas_apresentacao/` |
| Propostas no Ames | `wnn_ames.run` + `experimentos/analise_proximos_passos.py` | `results/proximos_passos_protocolo/` |
| Parkinson's | `wnn_ames.run` + `experimentos/analise_conjunto.py` | `results/parkinsons/`, `results/parkinsons_grade_maior/` |
| Calibrações | `experimentos/triagem_trabalhos_futuros.py` | `results/triagem_trabalhos_futuros/` |

`estatisticas_apresentacao.py` recalcula tudo a partir desses resultados e confere: as propostas batem com
`analise/testes_primarios.csv` de cada experimento, o viés por faixa com `analise/quintis.csv`, os folds do
Parkinson's com os índices gravados nas predições e a calibração do fold com a inclinação da triagem. Com
`--conferir <pasta>`, compara cada tabela com outra cópia (tolerância 1e-6: com outra versão do pandas, a
correlação dentro do paciente muda na 7ª casa).
