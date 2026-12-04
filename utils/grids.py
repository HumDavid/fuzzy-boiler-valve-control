"""Geração de grades (T, P) e avaliação de superfícies de controle."""
from __future__ import annotations
 
from typing import Tuple
 
import numpy as np
 
from src import config as cfg
from src.inference import FuzzyEngine
 
 
def axes(n_t: int, n_p: int) -> Tuple[np.ndarray, np.ndarray]:
    """Eixos igualmente espaçados de T (800–1200 °C) e P (4–12 atm)."""
    return np.linspace(*cfg.T_UNIVERSE, n_t), np.linspace(*cfg.P_UNIVERSE, n_p)
 
 
def surface(engine: FuzzyEngine, n_t: int, n_p: int, clip: bool = False) -> np.ndarray:
    """Avalia o sistema em uma grade; retorna matriz ``Z[i, j]`` = V(T_i, P_j)."""
    Tv, Pv = axes(n_t, n_p)
    TT, PP = np.meshgrid(Tv, Pv, indexing="ij")
    return engine.infer(TT.ravel(), PP.ravel(), clip=clip).reshape(n_t, n_p)