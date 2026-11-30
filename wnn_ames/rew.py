# wnn-ames/wnn_ames/rew.py
"""Regression WiSARD (ReW) em numpy, com a semantica da wisardpkg (develop, c51b395).

A wisardpkg nao expoe os votos por RAM (getVotes nao tem binding em Python), tem erros na
Median(), na GeometricMean() e na ExponentialMean(), e so detecta "sem voto" pelo 0.0, o que
obriga o alvo a ser positivo. Esta implementacao reproduz a ReW da biblioteca (conferido em
tests/test_rew.py e em experimentos/conferir_rew_numpy.py) e abre o que a biblioteca fecha:

- votos por RAM: contador e soma dos y de cada RAM, para cada amostra;
- "sem voto" pela contagem de RAMs que conhecem o endereco, para qualquer alvo (inclusive
  residuos negativos);
- medias novas e corrigidas, calculadas sobre os mesmos votos, sem retreinar;
- treino incremental (partial_fit) com as mesmas somas, na mesma ordem, do treino de uma vez.

Semantica copiada do C++ (regressionwisard.cc, regressionram.cc, meanfunctions.cc):
- o mapeamento plano e dividido em RAMs de `address_size` posicoes, na ordem;
- endereco da RAM: soma de bit_j * 2**j, j = posicao na tupla (o primeiro bit e o menos
  significativo);
- treino: em cada RAM, contador += 1 e soma += y no endereco, na ordem das amostras;
- minZero/minOne: endereco com menos zeros que minZero ou menos uns que minOne nao vota;
- 'simples', 'potencia2', 'harmonica' e 'exponencial' iguais as medias da biblioteca, inclusive a
  exponencial comecando a soma em 1. A versao sem o +1 e 'exponencial_correta'.
"""
from __future__ import annotations

import re

import numpy as np

MAX_ADDRESS_BITS = 64
NO_VOTE_POLICIES = ("media_treino", "erro")

# medias iguais as da wisardpkg (mesmas operacoes, na mesma ordem)
COMPAT_MEANS = ("simples", "potencia2", "harmonica", "exponencial")
# medias novas ou corrigidas; 'aparadaP' = media aparada, P% de cada lado (0 < P < 50)
NEW_MEANS = ("aritmetica", "exponencial_correta", "mediana", "geometrica", "aparada10", "aparada25")
NUMPY_MEANS = COMPAT_MEANS + NEW_MEANS

_ELEMENTOS_POR_BLOCO = 1 << 26   # limite de bits reunidos de uma vez (~64 MB em int8)


class NoVoteError(RuntimeError):
    """Amostra sem voto de nenhuma RAM com a politica sem_voto = 'erro'."""


def make_mapping(n_bits: int, address_size: int, rng: np.random.Generator) -> list[int]:
    """Mesmo esquema da biblioteca (completeAddressing): todos os bits uma vez,
    mais posicoes aleatorias para completar a ultima RAM, tudo embaralhado."""
    falta = (-n_bits) % address_size
    extra = rng.integers(0, n_bits, size=falta)
    return rng.permutation(np.concatenate([np.arange(n_bits), extra])).astype(int).tolist()


def check_binary(B) -> np.ndarray:
    B = np.asarray(B)
    if B.ndim != 2 or B.shape[0] == 0:
        raise ValueError(f"entrada binaria precisa ser matriz 2D nao vazia, veio forma {B.shape}")
    if B.dtype.kind not in "biu":
        raise ValueError(f"entrada binaria precisa ser inteira/bool, veio {B.dtype}")
    if B.size and (B.min() < 0 or B.max() > 1):
        # BinInput guarda bits: valor 2 viraria 0 e 3 ligaria o bit vizinho, sem erro
        raise ValueError("entrada binaria contem valores diferentes de 0/1")
    return B.astype(np.int8, copy=False)


def check_address_size(address_size: int, n_bits: int) -> None:
    if not (2 <= address_size <= MAX_ADDRESS_BITS):
        raise ValueError(f"tupla precisa estar entre 2 e {MAX_ADDRESS_BITS} (enderecos de 64 bits); "
                         f"veio {address_size}")
    if address_size > n_bits:
        raise ValueError(f"tupla ({address_size}) maior que o numero de bits da entrada ({n_bits})")


def check_mean(name: str) -> str:
    if name not in NUMPY_MEANS:
        raise ValueError(f"media desconhecida '{name}'; use uma de {list(NUMPY_MEANS)}")
    return name


# --------------------------------------------------------------------------- #
# Medias. C e S tem forma (RAMs, amostras): contador e soma dos y de cada RAM.
# --------------------------------------------------------------------------- #
def _simples(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    # SimpleMean: soma dos y / soma dos contadores, acumulando RAM a RAM como no C++
    soma_c, soma_y = np.zeros(C.shape[1]), np.zeros(C.shape[1])
    for c, s in zip(C, S, strict=True):
        soma_c += c
        soma_y += s
    p = np.zeros(C.shape[1])
    ok = soma_c > 0
    p[ok] = soma_y[ok] / soma_c[ok]
    return p


def _potencia(C: np.ndarray, S: np.ndarray, n: int) -> np.ndarray:
    # PowerMean(n): (media das medias por RAM elevadas a n) ** (1/n); np.power chama a pow da libm
    soma, cont = np.zeros(C.shape[1]), np.zeros(C.shape[1], dtype=np.int64)
    for c, s in zip(C, S, strict=True):
        ok = c != 0
        soma[ok] += np.power(s[ok] / c[ok], float(n))
        cont[ok] += 1
    p = np.zeros(C.shape[1])
    v = cont > 0
    p[v] = np.power(soma[v] / cont[v], 1.0 / n)
    return p


def _harmonica(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    # HarmonicMean: contador / soma de 1/media por RAM, pulando medias iguais a 0 (como no C++)
    soma, cont = np.zeros(C.shape[1]), np.zeros(C.shape[1], dtype=np.int64)
    for c, s in zip(C, S, strict=True):
        idx = np.flatnonzero(c != 0)
        m = s[idx] / c[idx]
        nz = m != 0
        soma[idx[nz]] += 1.0 / m[nz]
        cont[idx[nz]] += 1
    p = np.zeros(C.shape[1])
    v = cont > 0
    p[v] = cont[v] / soma[v]
    return p


def _exponencial_compat(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    # ExponentialMean da biblioteca: log((1 + soma de exp(media por RAM)) / contador)
    soma, cont = np.ones(C.shape[1]), np.zeros(C.shape[1], dtype=np.int64)
    for c, s in zip(C, S, strict=True):
        ok = c != 0
        soma[ok] += np.exp(s[ok] / c[ok])
        cont[ok] += 1
    p = np.zeros(C.shape[1])
    v = cont > 0
    p[v] = np.log(soma[v] / cont[v])
    return p


def _medias_por_ram(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    M = np.full(C.shape, np.nan)
    ok = C != 0
    M[ok] = S[ok] / C[ok]
    return M


def _aritmetica(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    # media das medias por RAM, cada RAM com o mesmo peso (PowerMean(1) da biblioteca); aceita alvo com sinal
    M = _medias_por_ram(C, S)
    p = np.zeros(C.shape[1])
    v = np.any(~np.isnan(M), axis=0)
    if v.any():
        p[v] = np.nanmean(M[:, v], axis=0)
    return p


def _exponencial_correta(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    # log(media de exp(m)) pelo truque do maximo (nao estoura com alvos grandes)
    M = _medias_por_ram(C, S)
    n = np.sum(~np.isnan(M), axis=0)
    p = np.zeros(C.shape[1])
    v = n > 0
    if v.any():
        Mv = M[:, v]
        topo = np.nanmax(Mv, axis=0)
        p[v] = topo + np.log(np.nansum(np.exp(Mv - topo), axis=0) / n[v])
    return p


def _mediana(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    M = _medias_por_ram(C, S)
    p = np.zeros(C.shape[1])
    v = np.any(~np.isnan(M), axis=0)
    if v.any():
        p[v] = np.nanmedian(M[:, v], axis=0)
    return p


def _geometrica(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    M = _medias_por_ram(C, S)
    if np.any(M[~np.isnan(M)] <= 0):
        raise ValueError("media geometrica exige medias por RAM positivas")
    p = np.zeros(C.shape[1])
    v = np.any(~np.isnan(M), axis=0)
    if v.any():
        p[v] = np.exp(np.nanmean(np.log(M[:, v]), axis=0))
    return p


def _aparada(C: np.ndarray, S: np.ndarray, pct: int) -> np.ndarray:
    # media aparada: descarta floor(pct% dos votos) de cada lado, por amostra
    M = np.sort(_medias_por_ram(C, S), axis=0)          # NaN (sem voto) vai para o fim
    n = np.sum(~np.isnan(M), axis=0)
    k = (n * pct) // 100
    acum = np.vstack([np.zeros((1, M.shape[1])), np.cumsum(np.nan_to_num(M, nan=0.0), axis=0)])
    col = np.arange(M.shape[1])
    usados = n - 2 * k
    p = np.zeros(C.shape[1])
    v = usados > 0
    p[v] = (acum[(n - k)[v], col[v]] - acum[k[v], col[v]]) / usados[v]
    return p


_MEDIAS = {
    "simples": _simples,
    "potencia2": lambda C, S: _potencia(C, S, 2),
    "harmonica": _harmonica,
    "exponencial": _exponencial_compat,
    "aritmetica": _aritmetica,
    "exponencial_correta": _exponencial_correta,
    "mediana": _mediana,
    "geometrica": _geometrica,
}


def calc_mean(name: str, C: np.ndarray, S: np.ndarray) -> np.ndarray:
    check_mean(name)
    if name in _MEDIAS:
        return _MEDIAS[name](C, S)
    pct = int(re.fullmatch(r"aparada(\d+)", name).group(1))
    return _aparada(C, S, pct)


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
class ReWNumpy:
    """Regression WiSARD com mapeamento reprodutivel, votos expostos e treino incremental.

    Mesma interface do ReWRegressor (wnn.py): fit(B, y), predict(B, mean=...), last_no_vote_,
    last_n_, size_bytes(), memory_bytes(), describe().
    """

    def __init__(self, address_size: int, mean: str = "simples", seed: int = 0,
                 no_vote: str = "media_treino", min_zero: int = 0, min_one: int = 0,
                 mapping: list[int] | None = None):
        self.address_size = int(address_size)
        self.mean = check_mean(mean)
        self.seed = int(seed)
        self.no_vote = no_vote
        self.min_zero = int(min_zero)
        self.min_one = int(min_one)
        self.mapping = None if mapping is None else [int(i) for i in mapping]   # None: sorteado pela semente
        self.tables_: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None

    # ---- validacao ----
    def _check_y(self, y, n: int) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != n:
            raise ValueError("y precisa ser 1D com o mesmo numero de linhas de B")
        if not np.all(np.isfinite(y)):
            raise ValueError("alvo precisa ser finito")
        return y

    def _check_params(self, n_bits: int) -> None:
        check_address_size(self.address_size, n_bits)
        if self.no_vote not in NO_VOTE_POLICIES:
            raise ValueError(f"politica sem_voto desconhecida '{self.no_vote}'")
        if not (0 <= self.min_zero <= self.address_size and 0 <= self.min_one <= self.address_size):
            raise ValueError("min_zero e min_one precisam estar entre 0 e a tupla")

    def _check_fitted(self, B) -> np.ndarray:
        if self.tables_ is None:
            raise RuntimeError("modelo usado antes do fit()")
        B = check_binary(B)
        if B.shape[1] != self.n_bits_:
            raise ValueError(f"entrada com {B.shape[1]} bits; o modelo foi treinado com {self.n_bits_}")
        return B

    # ---- enderecos ----
    def _addresses(self, B: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Enderecos (RAMs, amostras) em uint64 e, se houver minZero/minOne, quantos uns cada um tem."""
        k, R = self.address_size, self.n_rams_
        n_bytes = (k + 7) // 8
        A = np.empty((R, B.shape[0]), dtype=np.uint64)
        uns = np.empty((R, B.shape[0]), dtype=np.int16) if (self.min_zero or self.min_one) else None
        bloco = max(1, _ELEMENTOS_POR_BLOCO // (R * k))
        for i in range(0, B.shape[0], bloco):
            G = B[i:i + bloco][:, self.mapping_].reshape(-1, R, k)
            P = np.zeros((G.shape[0], R, 8), dtype=np.uint8)
            P[:, :, :n_bytes] = np.packbits(G, axis=2, bitorder="little")
            A[:, i:i + bloco] = P.view("<u8")[:, :, 0].T
            if uns is not None:
                uns[:, i:i + bloco] = G.sum(axis=2, dtype=np.int16).T
        return A, uns

    # ---- treino ----
    def fit(self, B, y) -> "ReWNumpy":
        B = check_binary(B)
        y = self._check_y(y, B.shape[0])
        self._check_params(B.shape[1])
        self.n_bits_ = int(B.shape[1])
        if self.mapping is None:
            mapa = make_mapping(self.n_bits_, self.address_size, np.random.default_rng(self.seed))
        else:
            mapa = self.mapping
            if len(mapa) == 0 or len(mapa) % self.address_size or min(mapa) < 0 or max(mapa) >= self.n_bits_:
                raise ValueError(f"mapeamento invalido: {len(mapa)} posicoes (precisa ser multiplo da tupla "
                                 f"{self.address_size}) com indices entre 0 e {self.n_bits_ - 1}")
        self.mapping_ = np.asarray(mapa, dtype=np.intp)
        self.n_rams_ = len(self.mapping_) // self.address_size
        A, _ = self._addresses(B)
        tabelas = []
        for a in A:
            u, inv = np.unique(a, return_inverse=True)
            # bincount acumula na ordem das amostras, como o += do C++
            tabelas.append((u, np.bincount(inv, minlength=len(u)).astype(np.float64),
                            np.bincount(inv, weights=y, minlength=len(u))))
        self.tables_ = tabelas
        self._soma_y, self._n_y = float(np.sum(y)), int(len(y))
        self.y_mean_ = self._soma_y / self._n_y
        self.decaido_ = False
        self.mean_ = self.mean
        self.last_no_vote_ = 0
        self.last_n_ = 0
        return self

    def partial_fit(self, B, y) -> "ReWNumpy":
        """Acrescenta exemplos sem refazer o treino; mesmo resultado de fit() com tudo junto."""
        if self.tables_ is None:
            return self.fit(B, y)
        B = self._check_fitted(B)
        y = self._check_y(y, B.shape[0])
        A, _ = self._addresses(B)
        for r, a in enumerate(A):
            u, c, s = self.tables_[r]
            novo = np.union1d(u, a)
            if len(novo) != len(u):
                pos = np.searchsorted(novo, u)
                c2, s2 = np.zeros(len(novo)), np.zeros(len(novo))
                c2[pos], s2[pos] = c, s
            else:
                c2, s2 = c.copy(), s.copy()
            idx = np.searchsorted(novo, a)
            np.add.at(c2, idx, 1.0)       # acumula em ordem, como no treino de uma vez
            np.add.at(s2, idx, y)
            self.tables_[r] = (novo, c2, s2)
        self._soma_y += float(np.sum(y))
        self._n_y += int(len(y))
        self.y_mean_ = self._soma_y / self._n_y
        return self

    # ---- predicao ----
    def _raw_votes(self, B) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Contador e soma guardados no endereco de cada RAM, sem aplicar minZero/minOne, e a
        mascara dos enderecos que minZero/minOne mandam ignorar (None se nao houver)."""
        B = self._check_fitted(B)
        A, uns = self._addresses(B)
        C, S = np.zeros(A.shape), np.zeros(A.shape)
        for r, (u, c, s) in enumerate(self.tables_):
            i = np.minimum(np.searchsorted(u, A[r]), len(u) - 1)
            achou = np.flatnonzero(u[i] == A[r])
            C[r, achou] = c[i[achou]]
            S[r, achou] = s[i[achou]]
        ignora = None
        if uns is not None:
            ignora = (uns < self.min_one) | ((self.address_size - uns) < self.min_zero)
        return C, S, ignora

    def votes(self, B) -> tuple[np.ndarray, np.ndarray]:
        """Contador e soma dos y de cada RAM para cada amostra, forma (RAMs, amostras).
        Enderecos ignorados por minZero/minOne contam como sem voto."""
        C, S, ignora = self._raw_votes(B)
        if ignora is not None:
            C[ignora] = 0.0
            S[ignora] = 0.0
        return C, S

    def votes_loo(self, B, y) -> tuple[np.ndarray, np.ndarray]:
        """Votos leave-one-out dos exemplos de TREINO: tira de cada RAM a contribuicao do proprio
        exemplo (contador - 1, soma - y). Equivale a predizer cada exemplo com um modelo treinado
        sem ele, sem retreinar. Falha se alguma linha nao estiver no treino."""
        if self.decaido_:
            raise RuntimeError("votes_loo exige contadores inteiros: o modelo passou por decay()")
        y = self._check_y(y, np.asarray(B).shape[0])
        C, S, ignora = self._raw_votes(B)
        if np.any(C < 1):
            raise ValueError("votes_loo recebeu exemplo que nao esta no treino (endereco nunca visto)")
        C -= 1.0
        S -= y[None, :]
        vazio = C == 0
        S[vazio] = 0.0                      # sem o proprio exemplo, a RAM nao viu o endereco
        if ignora is not None:
            C[ignora] = 0.0
            S[ignora] = 0.0
        return C, S

    def predict_loo(self, B, y, mean: str | None = None) -> np.ndarray:
        """Predicao leave-one-out exata dos exemplos de treino (ver votes_loo)."""
        return self.predict_from_votes(*self.votes_loo(B, y), mean=mean, contar=False)

    def predict_from_votes(self, C: np.ndarray, S: np.ndarray, mean: str | None = None,
                           contar: bool = True) -> np.ndarray:
        """Media escolhida sobre votos ja calculados (votes ou votes_loo), com a politica de sem voto.
        `contar` atualiza last_no_vote_/last_n_ (predicao no teste); o leave-one-out nao conta."""
        nome = check_mean(mean or self.mean)
        p = calc_mean(nome, C, S)
        sem_voto = ~np.any(C != 0, axis=0)
        n_sem = int(sem_voto.sum())
        if contar:
            self.mean_ = nome
            self.last_no_vote_ = n_sem
            self.last_n_ = len(p)
        if n_sem:
            if self.no_vote == "erro":
                raise NoVoteError(f"{n_sem} de {len(p)} amostras sem voto de nenhuma RAM")
            p[sem_voto] = self.y_mean_
        if not np.all(np.isfinite(p)):
            raise FloatingPointError(
                f"predicao nao finita ({int((~np.isfinite(p)).sum())} de {len(p)}) com media '{nome}'")
        return p

    def decay(self, fator: float) -> "ReWNumpy":
        """Esquecimento: multiplica contadores e somas guardados por `fator` (0 < fator <= 1). Exemplos
        antigos passam a pesar menos que os novos nas medias (aprendizado online com mudanca de regime)."""
        if self.tables_ is None:
            raise RuntimeError("modelo usado antes do fit()")
        if not (0.0 < fator <= 1.0):
            raise ValueError(f"fator de esquecimento precisa estar em (0, 1], veio {fator}")
        self.tables_ = [(u, c * fator, s * fator) for u, c, s in self.tables_]
        self.decaido_ = self.decaido_ or fator < 1.0
        return self

    def predict(self, B, mean: str | None = None) -> np.ndarray:
        check_mean(mean or self.mean)
        return self.predict_from_votes(*self.votes(B), mean=mean)

    # ---- tamanho ----
    def size_bytes(self) -> int:
        """Bytes das tabelas (endereco, contador e soma por endereco guardado) e do mapeamento."""
        if self.tables_ is None:
            raise RuntimeError("modelo usado antes do fit()")
        return int(sum(u.nbytes + c.nbytes + s.nbytes for u, c, s in self.tables_) + self.mapping_.nbytes)

    def memory_bytes(self) -> int:
        return self.size_bytes()

    def describe(self) -> dict:
        return {"n_bits": self.n_bits_, "n_rams": self.n_rams_,
                "enderecos": int(sum(len(u) for u, _, _ in self.tables_))}
