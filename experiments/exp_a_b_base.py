"""Itens (a) e (b): teste base (Tabela 1), erro relativo individual e MRE."""
from __future__ import annotations
 
from typing import Dict
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from src import config as cfg
from src.inference import FuzzyEngine
from utils.io_utils import get_logger, save_fig, save_table
from utils.metrics import mean_relative_error_pct, relative_error_pct
 
 
def run(systems: Dict[str, FuzzyEngine]) -> Dict[str, float]:
    """Executa os 10 testes nos dois sistemas e salva tabela comparativa + MRE.
 
    Returns:
        Dicionário ``{sistema: MRE %}``.
    """
    log = get_logger()
    rows = []
    for tid, T, P, v_exp in cfg.TABELA_1:
        row = {"Teste": tid, "Temperatura": T, "Pressão": P, "Vazão_Desejada": v_exp}
        for name, eng in systems.items():
            y = eng.infer_one(T, P)
            row[f"Vazão_{name}"] = y
            row[f"ErroRel_{name}_%"] = float(relative_error_pct(y, v_exp))
        rows.append(row)
    df = pd.DataFrame(rows)
    save_table(df, "a_b_tabela1_comparativa")
 
    mre = {n: mean_relative_error_pct(df[f"Vazão_{n}"], df["Vazão_Desejada"]) for n in systems}
    mre_df = pd.DataFrame({"Sistema": list(mre), "MRE_%": list(mre.values()),
                           "Erro_máx_%": [df[f"ErroRel_{n}_%"].max() for n in systems],
                           "Erro_mín_%": [df[f"ErroRel_{n}_%"].min() for n in systems]})
    save_table(mre_df, "b_mre_resumo")
    for n, v in mre.items():
        log.info("(b) MRE %-8s = %.3f %%", n, v)
    melhor = min(mre, key=mre.get)
    log.info("(b) Melhor desempenho (menor MRE): %s", melhor)
 
    # Figura: vazão desejada × prevista
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    w = .27
    ax.bar(x - w, df["Vazão_Desejada"], w, label="Desejada", color="gray")
    for k, n in enumerate(systems):
        ax.bar(x + k * w, df[f"Vazão_{n}"], w, label=n)
    ax.set_xticks(x, df["Teste"])
    ax.set(xlabel="Teste", ylabel="Vazão (m³/s)", title="Tabela 1: desejada × prevista")
    ax.legend()
    ax.grid(alpha=.3, axis="y")
    save_fig(fig, "a_b_desejada_vs_prevista")
    return mre