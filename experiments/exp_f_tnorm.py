"""Item (f): sensibilidade ao operador 'E' (T-norma): mínimo × produto algébrico."""
from __future__ import annotations
 
from typing import Dict
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from src import config as cfg
from src.inference import FuzzyEngine
from utils import grids
from utils.io_utils import get_logger, save_fig, save_table
from utils.metrics import mean_relative_error_pct
from utils.plotting import plot_contour
 
N = 31
 
 
def run(systems: Dict[str, FuzzyEngine]) -> pd.DataFrame:
    """Compara T-normas ``min`` e ``prod`` na Tabela 1 e na superfície, para cada sistema."""
    log = get_logger()
    v_exp = np.array([r[3] for r in cfg.TABELA_1])
    Ts = np.array([r[1] for r in cfg.TABELA_1], float)
    Ps = np.array([r[2] for r in cfg.TABELA_1], float)
    rows, tab = [], {"Teste": [r[0] for r in cfg.TABELA_1], "Vazão_Desejada": v_exp}
    Tv, Pv = grids.axes(N, N)
    for name, eng in systems.items():
        base_pred = base_surf = None
        for tn in ("min", "prod"):
            e = eng.with_options(tnorm=tn)
            pred = e.infer(Ts, Ps)
            surf = grids.surface(e, N, N)
            tab[f"{name}_{tn}"] = pred
            if tn == "min":
                base_pred, base_surf = pred, surf
            rows.append({
                "Sistema": name, "T-norma": tn,
                "MRE_%": mean_relative_error_pct(pred, v_exp),
                "Δ_médio_vs_min_Tab1": float(np.mean(np.abs(pred - base_pred))),
                "Δ_máx_vs_min_Tab1": float(np.max(np.abs(pred - base_pred))),
                "Δ_médio_vs_min_superfície": float(np.mean(np.abs(surf - base_surf))),
                "Δ_máx_vs_min_superfície": float(np.max(np.abs(surf - base_surf))),
            })
            if tn == "prod":
                plot_contour(surf - base_surf, Tv, Pv, f"{name}: produto − mínimo (m³/s)",
                             f"f_diferenca_tnorma_{name.lower()}")
    save_table(pd.DataFrame(tab), "f_tabela1_tnormas")
    df = pd.DataFrame(rows)
    save_table(df, "f_sensibilidade_tnorma")
    log.info("(f)\n%s", df.to_string(index=False))
    return df