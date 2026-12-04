"""Ponto de entrada: executa todos os experimentos (itens a–j) e salva em ``outputs/``.
 
Uso:
    python main.py                 # tudo
    python main.py --only a_b c    # apenas alguns experimentos
"""
from __future__ import annotations
 
import argparse
import time
from typing import Callable, Dict, List
 
from experiments import (exp_a_b_base, exp_c_surface, exp_d_matrix, exp_e_interp, exp_f_tnorm,
                         exp_g_defuzz, exp_h_monotonicity, exp_i_stability, exp_j_robustness)
from src.systems import build_systems
from utils.io_utils import ensure_dirs, get_logger
from utils.plotting import plot_membership_functions
 
EXPERIMENTS: Dict[str, Callable] = {
    "a_b": exp_a_b_base.run,
    "c": exp_c_surface.run,
    "d": exp_d_matrix.run,
    "e": exp_e_interp.run,
    "f": exp_f_tnorm.run,
    "g": exp_g_defuzz.run,
    "h": exp_h_monotonicity.run,
    "i": exp_i_stability.run,
    "j": exp_j_robustness.run,
}
 
 
def main(only: List[str] | None = None) -> None:
    """Executa os experimentos selecionados (ou todos)."""
    ensure_dirs()
    log = get_logger()
    systems = build_systems()
    plot_membership_functions()
    for key, fn in EXPERIMENTS.items():
        if only and key not in only:
            continue
        t0 = time.time()
        log.info("=== Experimento (%s) ===", key)
        fn(systems)
        log.info("(%s) concluído em %.1f s", key, time.time() - t0)
    log.info("Resultados em: outputs/figures, outputs/tables, outputs/logs")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Avaliação de Sistemas Fuzzy – caldeira")
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), help="experimentos a executar")
    main(ap.parse_args().only)