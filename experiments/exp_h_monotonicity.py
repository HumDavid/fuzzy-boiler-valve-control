"""Item (h): verificação de monotonicidade ao longo dos eixos T e P (e conjuntamente)."""
from __future__ import annotations
 
from typing import Dict, List
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from src.inference import FuzzyEngine
from utils import grids
from utils.io_utils import get_logger, save_fig, save_table
 
N = 41
TOL = 1e-4  # queda máxima tolerada (m³/s), absorve ruído numérico da discretização
 
 
def run(systems: Dict[str, FuzzyEngine]) -> pd.DataFrame:
    """Detecta e registra regiões não-monotônicas (V não deve diminuir com T↑ ou P↑).
 
    Verificações: (1) T↑ com P fixa; (2) P↑ com T fixa; (3) T↑ e P↑ simultâneos
    (passo diagonal); (4) trajetória diagonal completa.
    """
    log = get_logger()
    Tv, Pv = grids.axes(N, N)
    viol: List[dict] = []
    summary: List[dict] = []
    fig, axs = plt.subplots(len(systems), 2, figsize=(12, 4.2 * len(systems)), squeeze=False)
    for r, (name, eng) in enumerate(systems.items()):
        Z = grids.surface(eng, N, N)
        dT = np.diff(Z, axis=0)          # T crescente, P fixa
        dP = np.diff(Z, axis=1)          # P crescente, T fixa
        dD = Z[1:, 1:] - Z[:-1, :-1]     # T e P crescentes juntos
        diag = np.array([eng.infer_one(t, p) for t, p in zip(Tv, Pv)])
        dDiag = np.diff(diag)
 
        for i, j in zip(*np.nonzero(dT < -TOL)):
            viol.append({"Sistema": name, "Tipo": "T↑ (P fixa)", "T_ini": Tv[i], "T_fim": Tv[i + 1],
                         "P_ini": Pv[j], "P_fim": Pv[j], "ΔV": dT[i, j]})
        for i, j in zip(*np.nonzero(dP < -TOL)):
            viol.append({"Sistema": name, "Tipo": "P↑ (T fixa)", "T_ini": Tv[i], "T_fim": Tv[i],
                         "P_ini": Pv[j], "P_fim": Pv[j + 1], "ΔV": dP[i, j]})
        for i, j in zip(*np.nonzero(dD < -TOL)):
            viol.append({"Sistema": name, "Tipo": "T↑ e P↑", "T_ini": Tv[i], "T_fim": Tv[i + 1],
                         "P_ini": Pv[j], "P_fim": Pv[j + 1], "ΔV": dD[i, j]})
        for i in np.nonzero(dDiag < -TOL)[0]:
            viol.append({"Sistema": name, "Tipo": "trajetória diagonal", "T_ini": Tv[i], "T_fim": Tv[i + 1],
                         "P_ini": Pv[i], "P_fim": Pv[i + 1], "ΔV": dDiag[i]})
 
        summary.append({
            "Sistema": name, "Tolerância": TOL,
            "Violações_T↑": int((dT < -TOL).sum()), "Violações_P↑": int((dP < -TOL).sum()),
            "Violações_T↑P↑": int((dD < -TOL).sum()), "Violações_diagonal": int((dDiag < -TOL).sum()),
            "Pior_queda_T": float(min(dT.min(), 0)), "Pior_queda_P": float(min(dP.min(), 0)),
            "Monotônico": bool((dT >= -TOL).all() and (dP >= -TOL).all() and (dD >= -TOL).all()),
        })
        s = summary[-1]
        log.info("(h) %s: monotônico=%s | viol T=%d, P=%d, TP=%d, diag=%d | pior queda T=%.5f P=%.5f",
                 name, s["Monotônico"], s["Violações_T↑"], s["Violações_P↑"], s["Violações_T↑P↑"],
                 s["Violações_diagonal"], s["Pior_queda_T"], s["Pior_queda_P"])
 
        for p_idx in np.linspace(0, N - 1, 5, dtype=int):
            axs[r, 0].plot(Tv, Z[:, p_idx], label=f"P={Pv[p_idx]:.1f} atm")
        for t_idx in np.linspace(0, N - 1, 5, dtype=int):
            axs[r, 1].plot(Pv, Z[t_idx, :], label=f"T={Tv[t_idx]:.0f} °C")
        axs[r, 0].set(title=f"{name}: V × T (P fixa)", xlabel="Temperatura (°C)", ylabel="Vazão (m³/s)")
        axs[r, 1].set(title=f"{name}: V × P (T fixa)", xlabel="Pressão (atm)")
        for a in axs[r]:
            a.grid(alpha=.3)
            a.legend(fontsize=7)
    save_fig(fig, "h_monotonicidade")
 
    df_v = pd.DataFrame(viol, columns=["Sistema", "Tipo", "T_ini", "T_fim", "P_ini", "P_fim", "ΔV"])
    save_table(df_v, "h_regioes_nao_monotonicas")
    df_s = pd.DataFrame(summary)
    save_table(df_s, "h_resumo_monotonicidade")
    if df_v.empty:
        log.info("(h) Nenhuma região não-monotônica acima da tolerância.")
    else:
        log.warning("(h) %d trechos não-monotônicos registrados em h_regioes_nao_monotonicas.csv", len(df_v))
    return df_s