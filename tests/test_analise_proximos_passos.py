# wnn-ames/tests/test_analise_proximos_passos.py
"""Analise da rodada dos proximos passos (experimentos/analise_proximos_passos.py): uma execucao pequena
de ponta a ponta (referencia com os 9 modelos dos slides + execucao nova com os 5 passos) e as
conferencias que interrompem a analise."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from test_execucao import CONFIG, _rodar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimentos"))
import analise_proximos_passos as ap  # noqa: E402

CABECALHO = CONFIG.split("[modelos.media]")[0]
REW = 'codificacao = "termometro_quantis"\nbits = [8]\ntupla = [4, 8]\nmedia = ["simples", "exponencial"]\n'

REFERENCIA = CABECALHO + """[modelos.media]
tipo = "media"

[modelos.ridge]
tipo = "ridge"
alphas = [1.0, 10.0]

[modelos.random_forest]
tipo = "random_forest"
n_estimators = 10
max_features = [0.5]
min_samples_leaf = [1]

[modelos.xgboost]
tipo = "xgboost"
max_depth = [2]
n_estimators = [20]
learning_rate = 0.1
subsample = 0.8
colsample_bytree = 0.5

[modelos.mlp]
tipo = "mlp"
camadas = [[8]]
alpha = [1.0]
max_iter = 300

[modelos.rew_termo_linear]
tipo = "rew"
codificacao = "termometro_linear"
bits = [8]
tupla = [8]
media = ["simples"]

[modelos.rew_termo_quantis]
tipo = "rew"
""" + REW + """
[modelos.rew_onehot_quantis]
tipo = "rew"
codificacao = "onehot_quantis"
bits = [2]
tupla = [4]
media = ["simples"]

[modelos.crew_termo_quantis]
tipo = "crew"
herda_de = "rew_termo_quantis"
limite = [2]
min_score = [0.0]
threshold = [100]
"""

NOVA = CABECALHO + (
    '[modelos.rew_quantis_numpy]\ntipo = "rew"\nbackend = "numpy"\n' + REW
    + '\n[modelos.rew_p1_importancia]\ntipo = "rew"\nbackend = "numpy"\nimportancia = [0.0, 2.0]\n' + REW
    + '\n[modelos.rew_p2_comite]\ntipo = "rew_comite"\nmembros = 2\n' + REW
    + '\n[modelos.rew_p3_calibrada]\ntipo = "rew_calibrada"\ncalibracao = "isotonica"\n' + REW
    + '\n[modelos.rew_p4_minone]\ntipo = "rew"\nbackend = "numpy"\nmin_one = [1]\n' + REW
    + '\n[modelos.rew_p1_p3]\ntipo = "rew_calibrada"\ncalibracao = "isotonica"\nimportancia = [0.0, 2.0]\n' + REW)


def test_veredito_exige_ic_de_um_lado_e_holm():
    assert ap.veredito(-0.01, (-0.02, -0.001), 0.01) == "melhora"
    assert ap.veredito(0.01, (0.001, 0.02), 0.01) == "piora"
    assert ap.veredito(-0.01, (-0.02, 0.001), 0.01) == "sem diferenca"
    assert ap.veredito(-0.01, (-0.02, -0.001), 0.2) == "sem diferenca"


def test_analise_ponta_a_ponta_e_conferencia_da_referencia(tmp_path, ames_like_csv):
    csv, _ = ames_like_csv
    _rodar(tmp_path, csv, "referencia", "--serial", texto=REFERENCIA)
    _rodar(tmp_path, csv, "nova", "--serial", texto=NOVA)
    args = [str(tmp_path / "nova"), "--referencia", str(tmp_path / "referencia"),
            "--config", str(tmp_path / "nova.toml"), "--dados", str(csv)]
    assert ap.main(args) == 0
    saida = tmp_path / "nova" / "analise"

    prim = pd.read_csv(saida / "testes_primarios.csv")
    assert list(prim.modelo) == list(ap.PASSOS)
    assert prim["p_holm"].ge(prim["p"]).all()
    sec = pd.read_csv(saida / "testes_secundarios.csv")
    assert sec.A.isin(ap.PASSOS).all()                       # cada linha orientada como (passo - outro)
    assert len(sec) == 5 * 9 + 10                             # contra os 9 dos slides e entre os 5 passos
    eq = pd.read_csv(saida / "conferencia_referencia.csv", index_col=0)["valor"]
    assert eq["escolhas_iguais"] == eq["folds"] == 2 and eq["dif_max_pred"] <= ap.TOL_PRED
    q = pd.read_csv(saida / "quintis.csv")
    assert set(q.quintil) == set(ap.QUINTIS) and q.groupby("modelo").casas.sum().nunique() == 1
    bits = pd.read_csv(saida / "bits_passo1.csv")
    total = bits.groupby(["rep", "fold"]).agg(soma=("bits", "sum"), base=("bits_base", "first"),
                                              n=("variavel", "size"))
    assert (total.soma == total.base * total.n).all()        # a importancia so redistribui os bits

    # a ReW em numpy deixa de repetir a biblioteca: a analise para
    arquivo = tmp_path / "nova" / "predicoes" / "rew_quantis_numpy.jsonl"
    linhas = arquivo.read_text(encoding="utf-8").splitlines()
    registro = json.loads(linhas[0])
    registro["pred"][0] += 1e-6
    linhas[0] = json.dumps(registro)
    arquivo.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    with pytest.raises(ap.AnaliseInterrompida, match="diferem da wisardpkg"):
        ap.main(args)
