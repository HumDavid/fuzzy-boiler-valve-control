"""Métricas de erro."""
from __future__ import annotations
 
import numpy as np
 
 
def relative_error_pct(pred, expected) -> np.ndarray:
    """Erro relativo percentual: ``|pred − esperado| / |esperado| · 100``."""
    pred, expected = np.asarray(pred, float), np.asarray(expected, float)
    return np.abs(pred - expected) / np.abs(expected) * 100.0
 
 
def mean_relative_error_pct(pred, expected) -> float:
    """Erro Relativo Médio (MRE) em %."""
    return float(np.nanmean(relative_error_pct(pred, expected)))