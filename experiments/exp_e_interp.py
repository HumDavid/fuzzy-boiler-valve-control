"""Item (e): estimativa por interpolação bilinear na matriz 10×10 vs inferência exata."""
from __future__ import annotations
 
from typing import Dict
 
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
 
from src import config as cfg
from src.inference import FuzzyEngine
from utils import grids
from utils.io_utils import get_logger, save_table
 
N = 10
 
 
def _closest_table1(T: float, P: float):
    """Teste da Tabela 1 mais próximo (distância euclidiana em coordenadas normalizadas)."""
    dT = cfg.T_UNIVERSE[1] - cfg.T_UNIVERSE[0]
    dP = cfg.P_UNIVERSE[1] - cfg.P_UNIVERSE[0]
    d = [np.hypot((T - t) / dT, (P - p) / dP) for _, t, p, _ in cfg.TABELA_1]
    return cfg.TABELA_1[int(np.argmin(d))]
 
 
def run(systems: Dict[str, FuzzyEngine]) -> pd.DataFrame:
    """Compara interpolação bilinear × inferência exata para as 5 novas entradas."""
    log = get_logger()
    Tv, Pv = grids.axes(N, N)
    rows = []
    for name, eng in systems.items():
        interp = RegularGridInterpolator((Tv, Pv), grids.surface(eng, N, N), method="linear")
        for k, (T, P) in enumerate(cfg.NOVAS_ENTRADAS, start=1):
            exato = eng.infer_one(T, P)
            est = float(interp([[T, P]])[0])
            tid, t0, p0, _ = _closest_table1(T, P)
            ref_a = eng.infer_one(t0, p0)
            rows.append({
                "Sistema": name, "Novo_teste": k, "Temperatura": T, "Pressão": P,
                "Vazão_interp_bilinear": est, "Vazão_inferência_exata": exato,
                "Erro_abs": abs(est - exato),
                "Erro_rel_%": abs(est - exato) / abs(exato) * 100 if exato else np.nan,
                "Teste_Tab1_próximo": tid, "T_ref": t0, "P_ref": p0, "Vazão_item_a_ref": ref_a,
            })
    df = pd.DataFrame(rows)
    save_table(df, "e_interpolacao_vs_exato")
    for name in systems:
        sub = df[df["Sistema"] == name]
        log.info("(e) %s: erro abs médio=%.4f | máx=%.4f m³/s | erro rel. médio=%.2f %%",
                 name, sub["Erro_abs"].mean(), sub["Erro_abs"].max(), sub["Erro_rel_%"].mean())
    return df