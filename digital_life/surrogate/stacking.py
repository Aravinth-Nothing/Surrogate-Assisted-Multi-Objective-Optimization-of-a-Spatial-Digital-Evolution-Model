import os
import json
from typing import Tuple, Any
import numpy as np

try:
    import lightgbm as lgb
except Exception:
    lgb = None


def train_lightgbm(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                   out_path: str = None, seed: int = 42) -> dict:
    if lgb is None:
        raise ImportError('lightgbm is required for stacking. Install it or modify stacking.py')

    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'verbosity': -1,
        'seed': int(seed),
    }
    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)
    bst = lgb.train(params, lgb_train, num_boost_round=1000, valid_sets=[lgb_val], early_stopping_rounds=50)
    best_iter = bst.best_iteration
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        bst.save_model(out_path)
    return {'model': bst, 'best_iteration': best_iter}
