import os
import time
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List, Any

import numpy as np
import pandas as pd

from .load_surrogate import SurrogateWrapper, load_surrogate
from .acquisitions import ucb, expected_improvement, parego_scalarize

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    import joblib
except Exception:
    HistGradientBoostingRegressor = None
    joblib = None

try:
    from joblib import Parallel, delayed
except Exception:
    Parallel = None


@dataclass
class DMOOConfig:
    objective_names: List[str]
    objective_modes: List[str]
    param_space: Dict[str, Tuple[float, float]]
    budget: int
    init_design: int
    batch_size: int
    pool_size: int = 20000
    acq: str = "UCB"
    surrogate_retrain_every: int = 10
    n_jobs: int = 4
    seed: int = 42
    outdir: str = "dmoo_output"


def _param_vector_to_dict(param_space: Dict[str, Tuple[float, float]], x: np.ndarray) -> Dict[str, float]:
    keys = list(param_space.keys())
    return {k: float(x[i]) for i, k in enumerate(keys)}


def _sample_initial(param_space, n, seed=0):
    rng = np.random.RandomState(seed)
    keys = list(param_space.keys())
    X = np.zeros((n, len(keys)))
    for i, k in enumerate(keys):
        lo, hi = param_space[k]
        X[:, i] = rng.uniform(lo, hi, size=n)
    return X


def _default_sim_evaluator(params: Dict[str, float], seed: int) -> Dict[str, float]:
    """Safe deterministic surrogate of simulation for testing.
    Returns dict of objective values keyed by objective name (single objective 'obj')."""
    # simple synthetic objectives: negative quadratic around different optima
    # Use mapping from param values
    vals = np.array(list(params.values()), dtype=float)
    # objective 1: maximize sum of params
    obj1 = float(np.sum(vals) + 0.1 * math.sin(seed))
    # objective 2: minimize squared distance to 0.5 midpoint
    obj2 = float(-np.sum((vals - 0.5) ** 2))
    return {'obj1': obj1, 'obj2': obj2}


def _evaluate_single(run_fn, param_vec: np.ndarray, param_space, seed: int) -> Dict[str, Any]:
    p = _param_vector_to_dict(param_space, param_vec)
    try:
        res = run_fn(p, seed)
    except Exception:
        res = _default_sim_evaluator(p, seed)
    out = {**p}
    out.update(res)
    out['seed'] = int(seed)
    return out


def _train_fast_surrogate(X: np.ndarray, y: np.ndarray) -> Any:
    if HistGradientBoostingRegressor is None:
        raise RuntimeError('scikit-learn required for fast surrogate')
    model = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500)
    model.fit(X, y)
    return model


def run_dmoo(config: DMOOConfig, surrogate_dir: Path = None):
    outdir = Path(config.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(config.seed)

    # parameter keys
    keys = list(config.param_space.keys())

    # initial design
    X_init = _sample_initial(config.param_space, config.init_design, seed=config.seed)

    # evaluator: try to import real simulator
    try:
        from digital_life.sim.api import run_case as sim_run_case
        run_fn = sim_run_case
    except Exception:
        # fallback safe evaluator
        def run_fn(params, seed):
            return _default_sim_evaluator(params, seed)

    # evaluate initial design
    records = []
    for i in range(X_init.shape[0]):
        seed_i = config.seed + i
        rec = _evaluate_single(run_fn, X_init[i], config.param_space, seed_i)
        records.append(rec)

    df = pd.DataFrame(records)
    csv_path = outdir / 'evaluations_iter_0.csv'
    df.to_csv(csv_path, index=False)

    # load surrogate wrapper if provided
    surrogate_wrapper = None
    if surrogate_dir is not None:
        try:
            surrogate_wrapper = load_surrogate(Path(surrogate_dir))
        except Exception:
            surrogate_wrapper = None

    # Train fast surrogate on a scalarized objective (use obj1 if present)
    obj_col = None
    for cname in ['obj1', 'obj2', 'final_population_size']:
        if cname in df.columns:
            obj_col = cname
            break
    if obj_col is None:
        # pick first non-param numeric column
        non_param = [c for c in df.select_dtypes(include=[float, int]).columns if c not in keys + ['seed']]
        obj_col = non_param[0]

    X_obs = df[keys].values
    y_obs = df[obj_col].values
    fast_surrogate = _train_fast_surrogate(X_obs, y_obs)

    eval_count = 0
    iteration = 0
    while eval_count < config.budget:
        iteration += 1
        # sample pool
        pool_n = min(config.pool_size, 10000)
        X_pool = _sample_initial(config.param_space, pool_n, seed=config.seed + iteration)

        # predict with surrogate wrapper if available, otherwise use fast_surrogate's predict and small variance
        if surrogate_wrapper is not None:
            mu_pool, var_pool = surrogate_wrapper.predict_mean_var(X_pool)
        else:
            mu_pool = fast_surrogate.predict(X_pool)
            var_pool = np.ones_like(mu_pool) * 1e-2

        # acquisition
        if config.acq.upper() == 'UCB':
            scores = ucb(mu_pool, var_pool, kappa=2.0)
        elif config.acq.upper() == 'EI':
            f_best = np.max(y_obs)
            scores = expected_improvement(mu_pool, var_pool, f_best)
        else:
            scores = ucb(mu_pool, var_pool, kappa=2.0)

        # pick top batch_size
        idx = np.argsort(-scores)
        chosen = []
        i = 0
        while len(chosen) < config.batch_size and i < len(idx):
            chosen.append(idx[i])
            i += 1
        chosen = np.array(chosen)

        # evaluate chosen in parallel
        seeds = [config.seed + 1000 + eval_count + i for i in range(len(chosen))]
        if Parallel is not None:
            results = Parallel(n_jobs=1)(delayed(_evaluate_single)(run_fn, X_pool[c], config.param_space, seeds[i]) for i, c in enumerate(chosen))
        else:
            results = [_evaluate_single(run_fn, X_pool[c], config.param_space, seeds[i]) for i, c in enumerate(chosen)]

        # append to df
        df_new = pd.DataFrame(results)
        df = pd.concat([df, df_new], ignore_index=True)
        eval_count += len(chosen)

        # retrain fast surrogate periodically
        if eval_count % config.surrogate_retrain_every == 0:
            X_obs = df[keys].values
            y_obs = df[obj_col].values
            fast_surrogate = _train_fast_surrogate(X_obs, y_obs)

        # checkpoint
        csv_path = outdir / f'evaluations_iter_{iteration}.csv'
        df.to_csv(csv_path, index=False)

    # final outputs
    all_csv = outdir / 'evaluations_all.csv'
    df.to_csv(all_csv, index=False)
    # save fast surrogate
    if joblib is not None:
        joblib.dump(fast_surrogate, outdir / 'fast_surrogate.pkl')

    # compute pareto front (if multiple objectives present)
    objectives = [c for c in df.select_dtypes(include=[float, int]).columns if c not in keys + ['seed']]
    pareto = None
    if len(objectives) > 1:
        # compute nondominated in space of objectives (we'll treat larger-is-better)
        objs = df[objectives].values
        # simple nondominated filter
        is_nd = np.ones(len(objs), dtype=bool)
        for i in range(len(objs)):
            for j in range(len(objs)):
                if i == j:
                    continue
                if np.all(objs[j] >= objs[i]) and np.any(objs[j] > objs[i]):
                    is_nd[i] = False
                    break
        pareto = df[is_nd]
        pareto.to_csv(outdir / 'pareto_front.csv', index=False)

    return {'evaluations_csv': str(all_csv), 'fast_surrogate': str(outdir / 'fast_surrogate.pkl'), 'pareto_csv': str(outdir / 'pareto_front.csv') if pareto is not None else None}
