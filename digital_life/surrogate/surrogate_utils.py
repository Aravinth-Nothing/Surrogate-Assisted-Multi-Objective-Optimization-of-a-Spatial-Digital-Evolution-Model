"""Utilities for surrogate training: data loading, preprocessing, persistence.

Functions:
- load_dataset(csv_path)
- split_and_scale(X, y_cls, test_size, val_size, scaler_path)
- save_scaler(scaler, path)
- load_scaler(path)
"""
from typing import Tuple, Dict
import os
import pickle
import pandas as pd

# Prefer joblib for model/scaler persistence if available, otherwise fallback to pickle
try:
    import joblib as _joblib
    _HAVE_JOBLIB = True
except Exception:
    _joblib = None
    _HAVE_JOBLIB = False
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def save_scaler(scaler: StandardScaler, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if _HAVE_JOBLIB:
        _joblib.dump(scaler, path)
    else:
        with open(path, 'wb') as f:
            pickle.dump(scaler, f)


def load_scaler(path: str) -> StandardScaler:
    if _HAVE_JOBLIB:
        return _joblib.load(path)
    else:
        with open(path, 'rb') as f:
            return pickle.load(f)


def split_and_scale(df, feature_cols, target_reg, target_cls, test_size=0.15, val_size=0.15, random_state=42, scaler_path=None):
    """Split df into train/val/test with stratify on target_cls and apply StandardScaler.

    Returns: dict with X_train, X_val, X_test, y_reg_train, ... and scaler
    """
    X = df[feature_cols].astype(float)
    y_reg = df[target_reg].astype(float)
    y_cls = (df[target_cls]).astype(int)

    # First split off test
    X_tmp, X_test, y_reg_tmp, y_reg_test, y_cls_tmp, y_cls_test = train_test_split(
        X, y_reg, y_cls, test_size=test_size, stratify=y_cls, random_state=random_state
    )

    # then split train/val from X_tmp by proportion val_size/(1-test_size)
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_reg_train, y_reg_val, y_cls_train, y_cls_val = train_test_split(
        X_tmp, y_reg_tmp, y_cls_tmp, test_size=val_frac, stratify=y_cls_tmp, random_state=random_state
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    if scaler_path:
        save_scaler(scaler, scaler_path)

    return {
        "X_train": X_train_s,
        "X_val": X_val_s,
        "X_test": X_test_s,
        "y_reg_train": y_reg_train.values,
        "y_reg_val": y_reg_val.values,
        "y_reg_test": y_reg_test.values,
        "y_cls_train": y_cls_train.values,
        "y_cls_val": y_cls_val.values,
        "y_cls_test": y_cls_test.values,
        "scaler": scaler,
    }
