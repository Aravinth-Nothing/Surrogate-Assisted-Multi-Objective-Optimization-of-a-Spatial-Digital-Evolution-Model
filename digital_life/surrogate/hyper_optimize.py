"""Hyperparameter tuning for surrogate regression.

Creates polynomial interaction features from initial-only inputs,
applies a log1p transform to the target, and runs a randomized search
over `HistGradientBoostingRegressor` hyperparameters to maximize R2
on a validation set. The best model is retrained on train+val and
evaluated on the held-out test set. Results and model are saved.
"""
import os
import json
import argparse
from pprint import pprint

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = ['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init']


def split_data(df, test_size=0.15, val_size=0.15, random_state=42):
    df = df.copy()
    df['extinct_flag'] = (df['final_population_size'] == 0).astype(int)
    X = df[FEATURE_COLS].astype(float)
    y = df['final_population_size'].astype(float)
    # first split test
    X_tmp, X_test, y_tmp, y_test, cls_tmp, cls_test = train_test_split(
        X, y, df['extinct_flag'], test_size=test_size, stratify=df['extinct_flag'], random_state=random_state
    )
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val, cls_train, cls_val = train_test_split(
        X_tmp, y_tmp, cls_tmp, test_size=val_frac, stratify=cls_tmp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_features(X_train, X_val, X_test):
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    poly.fit(X_train)
    X_train_p = poly.transform(X_train)
    X_val_p = poly.transform(X_val)
    X_test_p = poly.transform(X_test)

    scaler = StandardScaler()
    scaler.fit(X_train_p)
    X_train_s = scaler.transform(X_train_p)
    X_val_s = scaler.transform(X_val_p)
    X_test_s = scaler.transform(X_test_p)
    return X_train_s, X_val_s, X_test_s, scaler, poly


def train_and_tune(csv_path: str, trials: int = 30, random_state: int = 42):
    df = pd.read_csv(csv_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, random_state=random_state)

    # Create polynomial interaction features and scale
    X_train_s, X_val_s, X_test_s, scaler, poly = make_features(X_train, X_val, X_test)

    # Log-transform target
    y_train_log = np.log1p(y_train.values)
    y_val_log = np.log1p(y_val.values)

    # Randomized search over HistGradientBoostingRegressor (fast, handles numeric data well)
    param_dist = {
        'max_iter': [100, 200, 300, 400],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'max_depth': [None, 3, 5, 8],
        'min_samples_leaf': [20, 50, 100],
        'l2_regularization': [0.0, 0.1, 0.5, 1.0],
    }

    base = HistGradientBoostingRegressor(random_state=random_state)
    search = RandomizedSearchCV(
        base,
        param_distributions=param_dist,
        n_iter=trials,
        scoring='r2',
        cv=3,
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    # Fit on train (using log-transformed target)
    search.fit(X_train_s, y_train_log)

    print("Best params:")
    pprint(search.best_params_)

    # Evaluate on validation using original-target R2 (inverse transform predictions)
    best = search.best_estimator_
    y_val_pred_log = best.predict(X_val_s)
    y_val_pred = np.expm1(y_val_pred_log)
    val_r2 = r2_score(y_val.values, y_val_pred)
    print(f"Validation R2 (original scale): {val_r2:.4f}")

    # Retrain on train+val
    X_combined = np.vstack([X_train_s, X_val_s])
    y_combined_log = np.concatenate([y_train_log, y_val_log])
    best.fit(X_combined, y_combined_log)

    # Evaluate on test
    y_test_pred_log = best.predict(X_test_s)
    y_test_pred = np.expm1(y_test_pred_log)
    mae = mean_absolute_error(y_test.values, y_test_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test.values, y_test_pred)))
    r2 = r2_score(y_test.values, y_test_pred)

    metrics = {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'R2': float(r2),
    }

    # Save model + artifacts
    model_path = os.path.join(MODEL_DIR, 'hgb_tuned.pkl')
    joblib.dump({'model': best, 'scaler': scaler, 'poly': poly, 'metrics': metrics}, model_path)

    # Save summary
    summary = {'reg': {'hgb_tuned': metrics}, 'search_params': search.best_params_}
    with open(os.path.join(MODEL_DIR, 'training_summary_hgb_tuned.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print('Tuning complete. Test metrics:')
    pprint(metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'data', 'final_50k', 'dataset_final_50000.csv'))
    parser.add_argument('--trials', type=int, default=30)
    args = parser.parse_args()
    train_and_tune(args.csv, trials=args.trials)
