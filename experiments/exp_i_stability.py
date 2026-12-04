"""Item (i): estabilidade local – perturbações de ±1 % em T e P."""
from __future__ import annotations
 
from typing import Dict
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from src import config as cfg
from src.inference import FuzzyEngine
from utils import grids
from utils.io_utils import get_logger, save_fig, save_table
from utils.plotting import plot_heatmap
 
PCT = 0.01             # ±1 %
JUMP = 0.15            # salto considerado abrupto: 5 % da faixa de saída (3 m³/s)
N = 10
 
 
def _perturb(eng: FuzzyEngine, T: np.ndarray, P: np.ndarray) -> Dict[str, np.ndarray]:
    """Avalia a saída para as perturbações (entradas saturadas aos universos)."""
    out = {}
    for tag, (fT, fP) in {"T+": (1 + PCT, 1), "T-": (1 - PCT, 1),
                          "P+": (1, 1 + PCT), "P-": (1, 1 - PCT),
                          "TP+": (1 + PCT, 1 + PCT), "TP-": (1 - PCT, 1 - PCT)}.items():
        out[tag] = eng.infer(T * fT, P * fP, clip=True)
    return out
 
 
def _analyze(eng: FuzzyEngine, T: np.ndarray, P: np.ndarray) -> pd.DataFrame:
    """Tabela de variações absolutas, relativas e ganho de sensibilidade por ponto."""
    y0 = eng.infer(T, P)
    pert = _perturb(eng, T, P)
    df = pd.DataFrame({"Temperatura": T, "Pressão": P, "V0": y0})
    for tag, y in pert.items():
        df[f"ΔV_{tag}"] = y - y0
    dv = np.column_stack([np.abs(pert[k] - y0) for k in pert])
    df["ΔV_máx_abs"] = dv.max(axis=1)
    df["ΔV_máx_rel_%"] = df["ΔV_máx_abs"] / np.abs(y0) * 100
    df["Ganho_(%saída/%entrada)"] = df["ΔV_máx_rel_%"] / (PCT * 100)
    df["Salto_abrupto"] = df["ΔV_máx_abs"] > JUMP
    return df
 
 
def run(systems: Dict[str, FuzzyEngine]) -> pd.DataFrame:
    """Analisa a Tabela 1 e a grade 10×10 sob perturbações de ±1 %."""
    log = get_logger()
    Ts = np.array([r[1] for r in cfg.TABELA_1], float)
    Ps = np.array([r[2] for r in cfg.TABELA_1], float)
    Tv, Pv = grids.axes(N, N)
    TT, PP = np.meshgrid(Tv, Pv, indexing="ij")
    summary = []
    for name, eng in systems.items():
        d1 = _analyze(eng, Ts, Ps)
        d1.insert(0, "Teste", [r[0] for r in cfg.TABELA_1])
        save_table(d1, f"i_estabilidade_tabela1_{name.lower()}")
        d2 = _analyze(eng, TT.ravel(), PP.ravel())
        save_table(d2, f"i_estabilidade_grade10x10_{name.lower()}")
        plot_heatmap(d2["ΔV_máx_abs"].to_numpy().reshape(N, N), Tv, Pv,
                     f"{name}: |ΔV| máx. sob ±1 % (m³/s)", f"i_sensibilidade_{name.lower()}",
                     cmap="magma", fmt="{:.3f}")
        summary.append({
            "Sistema": name,
            "ΔV_máx_Tab1": d1["ΔV_máx_abs"].max(), "ΔV_médio_Tab1": d1["ΔV_máx_abs"].mean(),
            "ΔV_máx_grade": d2["ΔV_máx_abs"].max(), "ΔV_médio_grade": d2["ΔV_máx_abs"].mean(),
            "Ganho_máx_grade": d2["Ganho_(%saída/%entrada)"].max(),
            "Saltos_abruptos_grade": int(d2["Salto_abrupto"].sum()),
            "Limiar_salto": JUMP,
        })
        log.info("(i) %s: ΔV máx grade=%.4f | ganho máx=%.2f | saltos abruptos=%d",
                 name, summary[-1]["ΔV_máx_grade"], summary[-1]["Ganho_máx_grade"],
                 summary[-1]["Saltos_abruptos_grade"])
    df = pd.DataFrame(summary)
    save_table(df, "i_resumo_estabilidade")
    return df