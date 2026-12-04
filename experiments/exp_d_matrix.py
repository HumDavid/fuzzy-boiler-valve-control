"""Item (d): matriz 10×10 da superfície fuzzy (T e P em 10 pontos igualmente espaçados)."""
from __future__ import annotations
 
from typing import Dict
 
import numpy as np
import pandas as pd
 
from src.inference import FuzzyEngine
from utils import grids
from utils.io_utils import get_logger, save_table
from utils.plotting import plot_heatmap
 
N = 10
 
 
def run(systems: Dict[str, FuzzyEngine]) -> Dict[str, np.ndarray]:
    """Gera, salva (CSV + heatmap) e retorna as matrizes 10×10 (linhas = T, colunas = P)."""
    log = get_logger()
    Tv, Pv = grids.axes(N, N)
    mats = {}
    for name, eng in systems.items():
        Z = grids.surface(eng, N, N)
        mats[name] = Z
        df = pd.DataFrame(Z, index=[f"T={t:.1f}" for t in Tv], columns=[f"P={p:.2f}" for p in Pv])
        save_table(df, f"d_matriz10x10_{name.lower()}", index=True)
        plot_heatmap(Z, Tv, Pv, f"Matriz 10×10 – {name} (m³/s)", f"d_matriz10x10_{name.lower()}")
        log.info("(d) Matriz 10x10 %s salva.", name)
    return mats