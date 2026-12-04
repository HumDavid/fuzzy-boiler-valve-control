"""Item (g): sensibilidade ao método de defuzzificação."""
from __future__ import annotations
 
from typing import Dict
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from src import config as cfg
from src.inference import DEFUZZ_METHODS, FuzzyEngine
from utils import grids
from utils.io_utils import get_logger, save_fig, save_table
from utils.metrics import mean_relative_error_pct
 
N = 21
 
 
def run(systems: Dict[str, FuzzyEngine]) -> pd.DataFrame:
    """Compara centroid, bisector, mom, som e lom na Tabela 1 e na superfície."""
    log = get_logger()
    v_exp = np.array([r[3] for r in cfg.TABELA_1])
    Ts = np.array([r[1] for r in cfg.TABELA_1], float)
    Ps = np.array([r[2] for r in cfg.TABELA_1], float)
    tab = {"Teste": [r[0] for r in cfg.TABELA_1], "Vazão_Desejada": v_exp}
    rows = []
    fig, axs = plt.subplots(1, len(systems), figsize=(6.5 * len(systems), 4.5), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (name, eng) in zip(axs, systems.items()):
        ref_pred = ref_surf = None
        for m in DEFUZZ_METHODS:
            e = eng.with_options(defuzz=m)
            pred = e.infer(Ts, Ps)
            surf = grids.surface(e, N, N)
            tab[f"{name}_{m}"] = pred
            if m == "centroid":
                ref_pred, ref_surf = pred, surf
            rows.append({
                "Sistema": name, "Defuzzificação": m,
                "MRE_%": mean_relative_error_pct(pred, v_exp),
                "Δ_médio_vs_centroid_Tab1": float(np.mean(np.abs(pred - ref_pred))),
                "Δ_máx_vs_centroid_Tab1": float(np.max(np.abs(pred - ref_pred))),
                "Δ_médio_vs_centroid_superfície": float(np.mean(np.abs(surf - ref_surf))),
                "Vazão_mín_superfície": float(surf.min()),
                "Vazão_máx_superfície": float(surf.max()),
            })
            ax.plot(range(1, 11), pred, marker="o", label=m)
        ax.plot(range(1, 11), v_exp, "k--", label="desejada")
        ax.set(title=name, xlabel="Teste")
        ax.grid(alpha=.3)
    axs[0].set_ylabel("Vazão (m³/s)")
    axs[-1].legend()
    save_fig(fig, "g_defuzzificacao_tabela1")
    save_table(pd.DataFrame(tab), "g_tabela1_defuzzificacao")
    df = pd.DataFrame(rows)
    save_table(df, "g_sensibilidade_defuzzificacao")
    log.info("(g)\n%s", df.to_string(index=False))
    return df