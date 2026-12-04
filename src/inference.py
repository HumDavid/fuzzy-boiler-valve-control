"""Motor de inferência fuzzy modular e vetorizado (NumPy + skfuzzy).
 
Pipeline (singleton fuzzification → conectivo E → implicação → agregação → defuzzificação):
 
    w_i(T, P) = T-norma( µ_T,i(T), µ_P,i(P) )                  # grau de ativação
    µ_i(v)    = IMPL(w_i, µ_V,i(v))                            # Mamdani: min | Larsen: produto
    µ_agg(v)  = max_i µ_i(v)                                   # agregação por máximo
    v*        = skfuzzy.defuzz(v, µ_agg, método)               # centroid, bisector, mom, som, lom
 
O ``skfuzzy.control`` não é usado porque não suporta implicação de Larsen nem a troca
dinâmica de T-normas/defuzzificadores exigida nos experimentos.
"""
from __future__ import annotations
 
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Tuple
 
import numpy as np
import skfuzzy as fuzz
 
from src import config as cfg
from src.membership import fuzzify, output_sets
 
TNORMS: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "min": np.minimum,
    "prod": np.multiply,
}
IMPLICATIONS: Tuple[str, ...] = ("mamdani", "larsen")
DEFUZZ_METHODS: Tuple[str, ...] = ("centroid", "bisector", "mom", "som", "lom")
 
 
@dataclass(frozen=True)
class FuzzyEngine:
    """Sistema de inferência fuzzy (2 entradas → 1 saída) configurável.
 
    Attributes:
        name: rótulo do sistema.
        implication: ``"mamdani"`` (mínimo) ou ``"larsen"`` (produto escalar).
        tnorm: T-norma do conectivo "E" dos antecedentes (``"min"`` ou ``"prod"``).
        defuzz: método de defuzzificação aceito por ``skfuzzy.defuzz``.
        chunk: nº de entradas processadas por lote (controle de memória).
    """
 
    name: str
    implication: str = "mamdani"
    tnorm: str = "min"
    defuzz: str = "centroid"
    chunk: int = 250
    v_axis: np.ndarray = field(
        default_factory=lambda: np.linspace(*cfg.V_UNIVERSE, cfg.V_POINTS), repr=False
    )
 
    def __post_init__(self) -> None:
        if self.implication not in IMPLICATIONS:
            raise ValueError(f"Implicação inválida: {self.implication}")
        if self.tnorm not in TNORMS:
            raise ValueError(f"T-norma inválida: {self.tnorm}")
        if self.defuzz not in DEFUZZ_METHODS:
            raise ValueError(f"Defuzzificação inválida: {self.defuzz}")
 
    # ------------------------------------------------------------ utilidades
    def with_options(self, **kwargs) -> "FuzzyEngine":
        """Retorna uma cópia do motor com opções alteradas (ex.: ``tnorm='prod'``)."""
        return replace(self, **kwargs)
 
    @staticmethod
    def clip_inputs(T: np.ndarray, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Satura (clipping) as entradas aos universos de discurso."""
        return (np.clip(T, *cfg.T_UNIVERSE), np.clip(P, *cfg.P_UNIVERSE))
 
    # ------------------------------------------------------------ etapas
    def activations(self, T: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Graus de ativação ``w`` das 9 regras; formato ``(N, 9)``."""
        muT = fuzzify(cfg.MF_TEMPERATURA, T)
        muP = fuzzify(cfg.MF_PRESSAO, P)
        tn = TNORMS[self.tnorm]
        return np.column_stack([tn(muT[t], muP[p]) for t, p, _ in cfg.RULES])
 
    def aggregate(self, w: np.ndarray) -> np.ndarray:
        """Implicação + agregação por máximo; retorna ``(N, len(v_axis))``."""
        mu_out = output_sets(cfg.MF_VAZAO, self.v_axis)
        agg = np.zeros((w.shape[0], self.v_axis.size))
        for k, (_, _, v_term) in enumerate(cfg.RULES):
            wk = w[:, k:k + 1]
            if self.implication == "mamdani":
                cut = np.minimum(wk, mu_out[v_term][None, :])      # implicação: mínimo
            else:
                cut = wk * mu_out[v_term][None, :]                  # implicação: produto (Larsen)
            agg = np.maximum(agg, cut)                              # agregação: máximo
        return agg
 
    def defuzzify(self, agg: np.ndarray) -> np.ndarray:
        """Defuzzifica cada linha; devolve NaN quando nenhuma regra dispara."""
        out = np.full(agg.shape[0], np.nan)
        for i, row in enumerate(agg):
            if row.max() > 0.0:
                out[i] = fuzz.defuzz(self.v_axis, row, self.defuzz)
        return out
 
    # ------------------------------------------------------------ API pública
    def infer(self, T, P, clip: bool = False) -> np.ndarray:
        """Infere a vazão para vetores de entradas.
 
        Args:
            T: temperaturas (°C), escalar ou array.
            P: pressões (atm), escalar ou array (broadcast com ``T``).
            clip: se ``True``, satura as entradas aos universos antes da inferência.
 
        Returns:
            Array 1-D de vazões (m³/s); NaN se nenhuma regra for ativada.
        """
        T, P = np.broadcast_arrays(np.atleast_1d(np.asarray(T, float)),
                                   np.atleast_1d(np.asarray(P, float)))
        T, P = T.ravel(), P.ravel()
        if clip:
            T, P = self.clip_inputs(T, P)
        res = []
        for s in range(0, T.size, self.chunk):
            w = self.activations(T[s:s + self.chunk], P[s:s + self.chunk])
            res.append(self.defuzzify(self.aggregate(w)))
        return np.concatenate(res)
 
    def infer_one(self, T: float, P: float, clip: bool = False) -> float:
        """Atalho para um único par (T, P)."""
        return float(self.infer(T, P, clip=clip)[0])
 
    def rule_strength(self, T: float, P: float) -> float:
        """Soma das ativações das regras (0 ⇒ nenhuma regra dispara)."""
        return float(self.activations(np.array([T], float), np.array([P], float)).sum())