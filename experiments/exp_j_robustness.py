"""Item (j): robustez com entradas fora do universo de discurso (saturação e clipping)."""
from __future__ import annotations
 
from typing import Dict
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from src import config as cfg
from src.inference import FuzzyEngine
from utils.io_utils import get_logger, save_fig, save_table
 
 
def run(systems: Dict[str, FuzzyEngine]) -> pd.DataFrame:
    """Testa entradas extrapoladas com e sem clipping e varre T e P além dos limites.
 
    Sem clipping, as funções de T (trapezoidais/triangulares) valem 0 fora de [800, 1200]:
    nenhuma regra dispara e a saída fica indefinida (NaN). As gaussianas de P nunca são
    exatamente nulas, logo a saída continua definida (extrapolação implícita).
    """
    log = get_logger()
    rows = []
    for name, eng in systems.items():
        for T, P in cfg.ENTRADAS_FORA:
            Tc, Pc = eng.clip_inputs(np.array([T]), np.array([P]))
            raw = eng.infer_one(T, P, clip=False)
            clp = eng.infer_one(T, P, clip=True)
            rows.append({
                "Sistema": name, "T": T, "P": P,
                "Fora_do_universo": not (cfg.T_UNIVERSE[0] <= T <= cfg.T_UNIVERSE[1]
                                         and cfg.P_UNIVERSE[0] <= P <= cfg.P_UNIVERSE[1]),
                "Ativação_total_sem_clip": eng.rule_strength(T, P),
                "Vazão_sem_clip": raw, "T_clip": float(Tc[0]), "P_clip": float(Pc[0]),
                "Vazão_com_clip": clp,
                "Saída_indefinida_sem_clip": bool(np.isnan(raw)),
            })
            if np.isnan(raw):
                log.warning("(j) %s (T=%g, P=%g): nenhuma regra ativa → saída indefinida sem clipping "
                            "(com clipping: %.3f m³/s)", name, T, P, clp)
    df = pd.DataFrame(rows)
    save_table(df, "j_robustez_fora_universo")
 
    # Varreduras além dos limites
    Tsw = np.linspace(760, 1240, 241)
    Psw = np.linspace(2, 14, 241)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, eng in systems.items():
        axs[0].plot(Tsw, eng.infer(Tsw, 8.0), label=f"{name} (sem clip)")
        axs[0].plot(Tsw, eng.infer(Tsw, 8.0, clip=True), "--", label=f"{name} (clip)")
        axs[1].plot(Psw, eng.infer(1000.0, Psw), label=f"{name} (sem clip)")
        axs[1].plot(Psw, eng.infer(1000.0, Psw, clip=True), "--", label=f"{name} (clip)")
    for ax, uni in zip(axs, (cfg.T_UNIVERSE, cfg.P_UNIVERSE)):
        ax.axvspan(*uni, color="green", alpha=.07, label="universo de discurso")
        ax.grid(alpha=.3)
    axs[0].set(title="Varredura de T (P = 8 atm)", xlabel="Temperatura (°C)", ylabel="Vazão (m³/s)")
    axs[1].set(title="Varredura de P (T = 1000 °C)", xlabel="Pressão (atm)")
    axs[0].legend(fontsize=7)
    save_fig(fig, "j_robustez_varredura")
    n_nan = int(df["Saída_indefinida_sem_clip"].sum())
    log.info("(j) %d/%d casos com saída indefinida sem clipping.", n_nan, len(df))
    return df