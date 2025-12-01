import numpy as np
from typing import Tuple


def ucb(mu: np.ndarray, var: np.ndarray, kappa: float = 2.0) -> np.ndarray:
    """Upper confidence bound: mu + kappa * sqrt(var)"""
    mu = np.asarray(mu)
    var = np.asarray(var)
    std = np.sqrt(np.maximum(var, 0.0))
    return mu + kappa * std


def expected_improvement(mu: np.ndarray, var: np.ndarray, f_best: float) -> np.ndarray:
    """Vectorized EI for Gaussian predictive distribution."""
    from scipy.stats import norm
    mu = np.asarray(mu)
    var = np.asarray(var)
    std = np.sqrt(np.maximum(var, 1e-12))
    z = (mu - f_best) / std
    Phi = norm.cdf(z)
    phi = norm.pdf(z)
    ei = (mu - f_best) * Phi + std * phi
    ei = np.maximum(ei, 0.0)
    return ei


def parego_scalarize(mu_vecs: np.ndarray, var_vecs: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parego scalarization: for multiple objectives, combine mu_vecs (n_objs x n_samples)
    into scalar mu_s and approximate variance var_s as weighted sum of variances.
    weights shape: (n_objs,) or (n_samples, n_objs)
    """
    mu_vecs = np.asarray(mu_vecs)
    var_vecs = np.asarray(var_vecs)
    # ensure shapes: (n_objs, n_samples)
    if mu_vecs.ndim == 2 and mu_vecs.shape[0] > mu_vecs.shape[1]:
        # assume shape is (n_objs, n_samples)
        pass
    elif mu_vecs.ndim == 2 and mu_vecs.shape[0] <= mu_vecs.shape[1]:
        # okay
        pass

    # weights
    w = np.asarray(weights)
    if w.ndim == 1:
        w = w.reshape(-1, 1)
    # mu_s = max over objectives of (w_i * mu_i) per ParEGO using Tchebycheff? Simpler: weighted sum
    mu_s = np.sum(w * mu_vecs, axis=0)
    var_s = np.sum((w ** 2) * var_vecs, axis=0)
    return mu_s, var_s
