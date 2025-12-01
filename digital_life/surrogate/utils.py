import os
import json
import time
import pickle
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Data file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Minimal engineered features; log presence of early snapshots
    if 'pop_t5' in df.columns and 'pop_t10' in df.columns:
        df['pop_growth_5_10'] = (df['pop_t10'] - df['pop_t5']) / 5.0
    if 'R_init' in df.columns and 'E_init' in df.columns:
        df['R_times_E'] = df['R_init'] * df['E_init']
        df['R_div_Dp1'] = df['R_init'] / (df.get('D_init', 0) + 1e-6)
    if 'init_pop' in df.columns:
        df['log_init_pop'] = np.log1p(df['init_pop'])
    # mean_R_t5 / mean_R_t10 if present
    if 'mean_R_t5' in df.columns and 'mean_R_t10' in df.columns:
        df['mean_R_change'] = df['mean_R_t10'] - df['mean_R_t5']
    return df


def train_val_test_split(df: pd.DataFrame, target_col: str = 'final_population_size', seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Create a simple bucket for stratification if init_pop exists
    strat_col = None
    if 'init_pop' in df.columns:
        try:
            df['_init_pop_bucket'] = pd.qcut(df['init_pop'], q=10, duplicates='drop')
            strat_col = df['_init_pop_bucket']
        except Exception:
            strat_col = None

    if strat_col is not None:
        train, temp = train_test_split(df, test_size=0.3, random_state=seed, stratify=strat_col)
        val, test = train_test_split(temp, test_size=0.5, random_state=seed, stratify=temp['_init_pop_bucket'])
    else:
        train, temp = train_test_split(df, test_size=0.3, random_state=seed)
        val, test = train_test_split(temp, test_size=0.5, random_state=seed)

    for d in (train, val, test):
        if '_init_pop_bucket' in d.columns:
            d.drop(columns=['_init_pop_bucket'], inplace=True, errors='ignore')
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train.values)
    return scaler


def save_scaler(scaler: StandardScaler, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: str) -> StandardScaler:
    return joblib.load(path)


def nll_gaussian(y: np.ndarray, mu: np.ndarray, sigma2: np.ndarray) -> float:
    eps = 1e-12
    sigma2 = np.maximum(sigma2, eps)
    nll = 0.5 * (np.log(2 * np.pi * sigma2) + ((y - mu) ** 2) / sigma2)
    return float(np.mean(nll))


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    # Approximate closed form for normal distribution
    # CRPS = sigma * (z*(2Phi(z)-1) + 2phi(z) - 1/sqrt(pi))
    from scipy.stats import norm
    z = (y - mu) / sigma
    phi = norm.pdf(z)
    Phi = norm.cdf(z)
    crps = sigma * (z * (2 * Phi - 1) + 2 * phi - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def save_json(obj: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def save_pickle(obj: Any, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def load_pickle(path: str) -> Any:
    with open(path, 'rb') as f:
        return pickle.load(f)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, sigma2: np.ndarray = None) -> Dict[str, float]:
    res = {}
    res['r2'] = float(r2_score(y_true, y_pred))
    res['mae'] = float(mean_absolute_error(y_true, y_pred))
    res['rmse'] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if sigma2 is not None:
        res['nll'] = nll_gaussian(y_true, y_pred, sigma2)
    return res
