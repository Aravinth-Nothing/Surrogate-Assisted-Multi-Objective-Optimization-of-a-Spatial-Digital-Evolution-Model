import numpy as np
import json
import os
from typing import Tuple

from .utils import nll_gaussian


def calibrate_alpha(y_val: np.ndarray, mu_val: np.ndarray, sigma2_val: np.ndarray,
                    alphas: np.ndarray = None) -> Tuple[float, dict]:
    if alphas is None:
        alphas = np.logspace(-3, 3, 50)
    best_alpha = None
    best_nll = float('inf')
    results = {}
    for a in alphas:
        nll = nll_gaussian(y_val, mu_val, sigma2_val * a)
        results[float(a)] = float(nll)
        if nll < best_nll:
            best_nll = nll
            best_alpha = float(a)
    return best_alpha, {'best_nll': float(best_nll), 'results': results}


def save_calibrator(alpha: float, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump({'alpha': float(alpha)}, f, indent=2)
