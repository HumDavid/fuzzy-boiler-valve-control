"""Funções de plotagem reutilizáveis."""
from __future__ import annotations
 
from typing import Dict
 
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registra projeção 3d)
 
from src import config as cfg
from src.membership import eval_mf
from utils.io_utils import save_fig
 
 
def plot_membership_functions() -> None:
    """Gera as figuras das funções de pertinência de T, P e V."""
    specs = [
        ("Temperatura (°C)", cfg.MF_TEMPERATURA, cfg.T_UNIVERSE, "mf_temperatura"),
        ("Pressão (atm)", cfg.MF_PRESSAO, cfg.P_UNIVERSE, "mf_pressao"),
        ("Vazão (m³/s)", cfg.MF_VAZAO, cfg.V_UNIVERSE, "mf_vazao"),
    ]
    for label, mfs, uni, fname in specs:
        x = np.linspace(*uni, 1001)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for term, spec in mfs.items():
            ax.plot(x, eval_mf(spec, x), label=term, lw=2)
        ax.set(xlabel=label, ylabel="Grau de pertinência", title=f"Funções de pertinência – {label}")
        ax.grid(alpha=.3)
        ax.legend()
        save_fig(fig, fname)
 
 
def plot_surface_3d(Z: np.ndarray, Tv: np.ndarray, Pv: np.ndarray, title: str, fname: str) -> None:
    """Superfície 3D de controle (eixos: Pressão × Temperatura × Vazão)."""
    PP, TT = np.meshgrid(Pv, Tv)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(PP, TT, Z, cmap="viridis", edgecolor="k", linewidth=.1, antialiased=True)
    ax.set(xlabel="Pressão (atm)", ylabel="Temperatura (°C)", zlabel="Vazão (m³/s)", title=title)
    ax.view_init(elev=28, azim=-125)
    fig.colorbar(surf, shrink=.6, pad=.1, label="Vazão (m³/s)")
    save_fig(fig, fname)
 
 
def plot_contour(Z: np.ndarray, Tv: np.ndarray, Pv: np.ndarray, title: str, fname: str,
                 pts: np.ndarray | None = None) -> None:
    """Mapa de curvas de nível (opcionalmente com pontos de teste sobrepostos)."""
    PP, TT = np.meshgrid(Pv, Tv)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cf = ax.contourf(PP, TT, Z, levels=20, cmap="viridis")
    cs = ax.contour(PP, TT, Z, levels=10, colors="k", linewidths=.5)
    ax.clabel(cs, fmt="%.2f", fontsize=7)
    if pts is not None:
        ax.scatter(pts[:, 1], pts[:, 0], c="red", marker="x", label="Tabela 1")
        ax.legend()
    ax.set(xlabel="Pressão (atm)", ylabel="Temperatura (°C)", title=title)
    fig.colorbar(cf, label="Vazão (m³/s)")
    save_fig(fig, fname)
 
 
def plot_heatmap(Z: np.ndarray, Tv: np.ndarray, Pv: np.ndarray, title: str, fname: str,
                 cmap: str = "viridis", fmt: str = "{:.2f}") -> None:
    """Mapa de calor anotado de uma matriz (linhas = T, colunas = P)."""
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(Z, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(Pv)), [f"{p:.2f}" for p in Pv])
    ax.set_yticks(range(len(Tv)), [f"{t:.0f}" for t in Tv])
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=7, color="w")
    ax.set(xlabel="Pressão (atm)", ylabel="Temperatura (°C)", title=title)
    fig.colorbar(im)
    save_fig(fig, fname)