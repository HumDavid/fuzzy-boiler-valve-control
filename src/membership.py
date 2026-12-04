"""Funções de pertinência baseadas em ``skfuzzy`` (trapmf, trimf, gaussmf)."""
from __future__ import annotations
 
from typing import Dict, List
 
import numpy as np
import skfuzzy as fuzz
 
from src.config import MFSpec
 
 
def eval_mf(spec: MFSpec, x: np.ndarray) -> np.ndarray:
    """Avalia uma função de pertinência em um vetor 1-D de pontos.
 
    Args:
        spec: tupla ``(tipo, parâmetros)`` onde tipo ∈ {trapmf, trimf, gaussmf}.
        x: vetor 1-D de pontos do universo.
 
    Returns:
        Vetor 1-D de graus de pertinência em [0, 1].
    """
    kind, p = spec
    x = np.asarray(x, dtype=float).ravel()
    if kind == "trapmf":
        return fuzz.trapmf(x, p)
    if kind == "trimf":
        return fuzz.trimf(x, p)
    if kind == "gaussmf":
        return fuzz.gaussmf(x, p[0], p[1])
    raise ValueError(f"Tipo de função de pertinência desconhecido: {kind}")
 
 
def fuzzify(mfs: Dict[str, MFSpec], x: np.ndarray) -> Dict[str, np.ndarray]:
    """Fuzzifica (singleton) um vetor de entradas crisp para todos os termos."""
    return {term: eval_mf(spec, x) for term, spec in mfs.items()}
 
 
def output_sets(mfs: Dict[str, MFSpec], y: np.ndarray) -> Dict[str, np.ndarray]:
    """Discretiza os conjuntos fuzzy de saída sobre o universo ``y``."""
    return {term: eval_mf(spec, y) for term, spec in mfs.items()}
 
 
def terms(mfs: Dict[str, MFSpec]) -> List[str]:
    """Retorna a lista ordenada de termos linguísticos."""
    return list(mfs.keys())