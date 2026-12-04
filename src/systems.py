"""Fábrica dos dois sistemas comparados: Mamdani e Larsen."""
from __future__ import annotations
 
from typing import Dict
 
from src.inference import FuzzyEngine
 
 
def build_mamdani() -> FuzzyEngine:
    """Sistema 1 – Mamdani: E=mínimo, implicação=mínimo, agregação=máximo, centroide."""
    return FuzzyEngine(name="Mamdani", implication="mamdani", tnorm="min", defuzz="centroid")
 
 
def build_larsen() -> FuzzyEngine:
    """Sistema 2 – Larsen: E=mínimo, implicação=produto, agregação=máximo, centroide."""
    return FuzzyEngine(name="Larsen", implication="larsen", tnorm="min", defuzz="centroid")
 
 
def build_systems() -> Dict[str, FuzzyEngine]:
    """Retorna ``{"Mamdani": ..., "Larsen": ...}``."""
    return {"Mamdani": build_mamdani(), "Larsen": build_larsen()}