"""Configuração da planta: universos, funções de pertinência, regras e dados de teste.
 
Todos os valores seguem o enunciado "Avaliação Sistemas Fuzzy".
"""
from __future__ import annotations
 
from typing import Dict, List, Tuple
 
# ---------------------------------------------------------------- Universos
T_UNIVERSE: Tuple[float, float] = (800.0, 1200.0)   # °C
P_UNIVERSE: Tuple[float, float] = (4.0, 12.0)       # atm
V_UNIVERSE: Tuple[float, float] = (0.0, 3.0)        # m³/s
V_POINTS: int = 1501                                # discretização da saída (passo 0,002)
 
# ------------------------------------------- Funções de pertinência (tipo, params)
MFSpec = Tuple[str, List[float]]
 
MF_TEMPERATURA: Dict[str, MFSpec] = {
    "Baixa": ("trapmf", [800, 800, 850, 900]),
    "Média": ("trimf", [850, 950, 1050]),
    "Alta": ("trapmf", [1000, 1050, 1200, 1200]),
}
MF_PRESSAO: Dict[str, MFSpec] = {
    "Baixa": ("gaussmf", [4.0, 1.0]),    # [centro c, sigma]
    "Média": ("gaussmf", [8.0, 1.5]),
    "Alta": ("gaussmf", [12.0, 1.0]),
}
MF_VAZAO: Dict[str, MFSpec] = {
    "Baixa": ("trapmf", [0.0, 0.0, 0.5, 0.8]),
    "Média Baixa": ("trimf", [0.5, 0.9, 1.3]),
    "Média": ("trimf", [1.0, 1.5, 2.0]),
    "Média Alta": ("trimf", [1.7, 2.2, 2.6]),
    "Alta": ("trapmf", [2.3, 2.6, 3.0, 3.0]),
}
 
# ------------------------------------------------------ Base de regras R1..R9
# (termo de T, termo de P, termo de V)
RULES: List[Tuple[str, str, str]] = [
    ("Baixa", "Baixa", "Baixa"),              # R1
    ("Baixa", "Média", "Média Baixa"),        # R2
    ("Baixa", "Alta", "Média"),               # R3
    ("Média", "Baixa", "Média Baixa"),        # R4
    ("Média", "Média", "Média"),              # R5
    ("Média", "Alta", "Média Alta"),          # R6
    ("Alta", "Baixa", "Média"),               # R7
    ("Alta", "Média", "Média Alta"),          # R8
    ("Alta", "Alta", "Alta"),                 # R9
]
 
# ------------------------------------------------ Tabela 1: (teste, T, P, V_desejada)
TABELA_1: List[Tuple[int, float, float, float]] = [
    (1, 850, 8, 1.01),
    (2, 900, 4.5, 0.42),
    (3, 1000, 9, 1.63),
    (4, 1100, 6, 1.70),
    (5, 1150, 10, 2.43),
    (6, 880, 11, 1.47),
    (7, 950, 7, 1.01),
    (8, 1049, 5, 1.26),
    (9, 1089, 7, 1.74),
    (10, 1170, 9, 2.15),
]
 
# ------------------------------------------- Item (e): cinco novas entradas (T, P)
NOVAS_ENTRADAS: List[Tuple[float, float]] = [
    (815, 4.3), (875, 5.2), (960, 7.8), (1040, 9.6), (1180, 11.7),
]
 
# ------------------------------------------- Item (j): entradas fora do universo
ENTRADAS_FORA: List[Tuple[float, float]] = [
    (780, 8.0), (1220, 8.0), (1000, 3.0), (1000, 13.0),
    (780, 3.0), (1220, 13.0),
    (800, 8.0), (1200, 8.0), (1000, 4.0), (1000, 12.0),   # bordas (referência)
]