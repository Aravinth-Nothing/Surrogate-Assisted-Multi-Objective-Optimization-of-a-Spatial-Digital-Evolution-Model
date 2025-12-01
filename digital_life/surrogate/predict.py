"""Fast surrogate prediction API.

Provides `surrogate_predict(params_dict)` which loads the scaler and best models
from `digital_life/surrogate/models/` and returns predictions.
"""
import os
import json
import numpy as np
try:
    import joblib as _joblib
    _HAVE_JOBLIB = True
except Exception:
    _joblib = None
    _HAVE_JOBLIB = False

from .surrogate_utils import load_scaler

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')


def _load_payload(path: str):
    if _HAVE_JOBLIB:
        return _joblib.load(path)
    else:
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)


def _select_best_models():
    # prefer results.json then training_summary.json
    results_path = os.path.join(MODEL_DIR, 'results.json')
    if not os.path.exists(results_path):
        results_path = os.path.join(MODEL_DIR, 'training_summary.json')
    if not os.path.exists(results_path):
        raise FileNotFoundError('No training summary found in models directory')
    res = json.load(open(results_path))

    # best regression by RMSE (lower better)
    best_reg = None
    best_rmse = float('inf')
    for k, v in res.get('regression', {}).items():
        rmse = v.get('RMSE') or v.get('RMSE', float('inf'))
        if rmse is None:
            continue
        if rmse < best_rmse:
            best_rmse = rmse
            best_reg = k
    if best_reg is None:
        # try alternate key path
        for k, v in res.get('reg', {}).items():
            if v.get('RMSE', float('inf')) < best_rmse:
                best_rmse = v['RMSE']
                best_reg = k

    # best classifier by roc_auc
    best_cls = None
    best_auc = -1.0
    for k, v in res.get('classification', {}).items():
        auc = v.get('roc_auc', 0.0)
        if auc > best_auc:
            best_auc = auc
            best_cls = k
    if best_cls is None:
        for k, v in res.get('cls', {}).items():
            if v.get('roc_auc', 0.0) > best_auc:
                best_auc = v['roc_auc']
                best_cls = k

    return best_reg, best_cls


def surrogate_predict(params_dict: dict):
    """Return dict with final_population_size (float), extinction_prob (float), extinct_flag (int)."""
    feature_cols = ['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init']

    scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
    if not os.path.exists(scaler_path):
        raise FileNotFoundError('Scaler not found; run training first')
    scaler = load_scaler(scaler_path)

    best_reg, best_cls = _select_best_models()
    if best_reg is None or best_cls is None:
        raise RuntimeError('Could not determine best models')

    reg_payload = _load_payload(os.path.join(MODEL_DIR, f'{best_reg}.pkl'))
    cls_payload = _load_payload(os.path.join(MODEL_DIR, f'{best_cls}.pkl'))

    reg_model = reg_payload['model']
    cls_model = cls_payload['model']

    x = np.array([params_dict[c] for c in feature_cols], dtype=float).reshape(1, -1)
    xs = scaler.transform(x)

    pop_pred = float(reg_model.predict(xs)[0])
    if hasattr(cls_model, 'predict_proba'):
        extinct_prob = float(cls_model.predict_proba(xs)[0, 1])
    else:
        extinct_prob = float(cls_model.predict(xs)[0])
    extinct_flag = int(extinct_prob > 0.5)

    return {'final_population_size': pop_pred, 'extinction_prob': extinct_prob, 'extinct_flag': extinct_flag}
