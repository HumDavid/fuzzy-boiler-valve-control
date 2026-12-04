"""Item (c): superfícies 3D e mapas de curvas de nível (Mamdani e Larsen)."""
from __future__ import annotations
 
from typing import Dict
 
import numpy as np
 
from src import config as cfg
from src.inference import FuzzyEngine
from utils import grids
from utils.io_utils import get_logger
from utils.plotting import plot_contour, plot_surface_3d
 
N = 41  # resolução da grade (41 × 41)
 
 
def run(systems: Dict[str, FuzzyEngine]) -> Dict[str, np.ndarray]:
    """Gera e salva superfícies 3D, contornos e o mapa de diferença Larsen − Mamdani."""
    log = get_logger()
    Tv, Pv = grids.axes(N, N)
    pts = np.array([[T, P] for _, T, P, _ in cfg.TABELA_1])
    surfaces = {}
    for name, eng in systems.items():
        Z = grids.surface(eng, N, N)
        surfaces[name] = Z
        tag = name.lower()
        plot_surface_3d(Z, Tv, Pv, f"Superfície de controle – {name}", f"c_superficie3d_{tag}")
        plot_contour(Z, Tv, Pv, f"Curvas de nível – {name}", f"c_contorno_{tag}", pts)
        log.info("(c) %s: V ∈ [%.3f, %.3f] m³/s", name, Z.min(), Z.max())
    if {"Mamdani", "Larsen"} <= set(surfaces):
        D = surfaces["Larsen"] - surfaces["Mamdani"]
        log.info("(c) |Larsen − Mamdani|: média=%.4f, máx=%.4f", np.abs(D).mean(), np.abs(D).max())
        plot_contour(D, Tv, Pv, "Diferença Larsen − Mamdani (m³/s)", "c_diferenca_larsen_mamdani")
    return surfaces