"""Entrada/saída: diretórios de saída, salvamento de tabelas, figuras e logs."""
from __future__ import annotations
 
import logging
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")  # backend sem janela (reprodutível em servidores/Colab)
import matplotlib.pyplot as plt
import pandas as pd
 
ROOT: Path = Path(__file__).resolve().parent.parent
OUT: Path = ROOT / "outputs"
FIG_DIR: Path = OUT / "figures"
TAB_DIR: Path = OUT / "tables"
LOG_DIR: Path = OUT / "logs"
 
 
def ensure_dirs() -> None:
    """Cria a árvore ``outputs/`` caso não exista."""
    for d in (FIG_DIR, TAB_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
 
 
def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    """Salva ``df`` em ``outputs/tables/<name>.csv`` (UTF-8, vírgula)."""
    ensure_dirs()
    path = TAB_DIR / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8-sig", float_format="%.6f")
    return path
 
 
def save_fig(fig: plt.Figure, name: str, dpi: int = 150) -> Path:
    """Salva a figura em ``outputs/figures/<name>.png`` e a fecha."""
    ensure_dirs()
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
 
 
def get_logger(name: str = "fuzzy") -> logging.Logger:
    """Logger que escreve no console e em ``outputs/logs/execucao.log``."""
    ensure_dirs()
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
        for h in (logging.StreamHandler(),
                  logging.FileHandler(LOG_DIR / "execucao.log", mode="w", encoding="utf-8")):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return logger