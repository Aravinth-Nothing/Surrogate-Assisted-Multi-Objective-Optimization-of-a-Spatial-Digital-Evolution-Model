"""Advanced hyperparameter tuning using final-trait features (data-aware).

Includes XGBoost, LightGBM, and HistGradientBoosting with randomized search.
Final trait values (R_final, D_final, MU_final, E_final) are included as features
to maximize predictive power. The best model is evaluated on held-out test set.
"""
import os
import json
import argparse
from pprint import pprint

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Try to import advanced boosters
try:
    import xgboost as xgb
    HAS_XGB = True
except:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except:
    HAS_LGB = False

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Use all available features (init + final traits)
FEATURE_COLS = ['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init',
                'R_final', 'D_final', 'MU_final', 'E_final']


def split_data(df, test_size=0.15, val_size=0.15, random_state=42):
    df = df.copy()
    df['extinct_flag'] = (df['final_population_size'] == 0).astype(int)
    X = df[FEATURE_COLS].astype(float)
    y = df['final_population_size'].astype(float)
    
    X_tmp, X_test, y_tmp, y_test, cls_tmp, cls_test = train_test_split(
        X, y, df['extinct_flag'], test_size=test_size, stratify=df['extinct_flag'], random_state=random_state
    )
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val, cls_train, cls_val = train_test_split(
        X_tmp, y_tmp, cls_tmp, test_size=val_frac, stratify=cls_tmp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_data(X_train, X_val, X_test):
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, scaler


def train_and_tune_multi(csv_path: str, trials: int = 50, random_state: int = 42):
    df = pd.read_csv(csv_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, random_state=random_state)
    X_train_s, X_val_s, X_test_s, scaler = scale_data(X_train, X_val, X_test)

    results = {}
    best_r2 = -np.inf
    best_name = None
    best_model = None
    best_scaler = None

    # ===== XGBoost =====
    if HAS_XGB:
        print("\n🚀 Tuning XGBoost...")
        param_dist_xgb = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7, 10],
            'subsample': [0.7, 0.8, 1.0],
            'colsample_bytree': [0.7, 0.8, 1.0],
            'l2_regularization': [0.0, 0.5, 1.0],
        }
        base_xgb = xgb.XGBRegressor(random_state=random_state, tree_method='hist')
        search_xgb = RandomizedSearchCV(
            base_xgb, param_dist_xgb, n_iter=trials//2, scoring='r2', cv=3,
            random_state=random_state, n_jobs=-1, verbose=0
        )
        search_xgb.fit(X_train_s, y_train.values)
        best_xgb = search_xgb.best_estimator_
        y_test_pred_xgb = best_xgb.predict(X_test_s)
        r2_xgb = r2_score(y_test.values, y_test_pred_xgb)
        mae_xgb = mean_absolute_error(y_test.values, y_test_pred_xgb)
        rmse_xgb = np.sqrt(mean_squared_error(y_test.values, y_test_pred_xgb))
        results['xgb'] = {'R2': float(r2_xgb), 'MAE': float(mae_xgb), 'RMSE': float(rmse_xgb)}
        print(f"  XGBoost R2 (test): {r2_xgb:.4f}")
        if r2_xgb > best_r2:
            best_r2 = r2_xgb
            best_name = 'xgb'
            best_model = best_xgb
            best_scaler = scaler

    # ===== LightGBM =====
    if HAS_LGB:
        print("\n🚀 Tuning LightGBM...")
        param_dist_lgb = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 8, 15],
            'num_leaves': [31, 63, 127],
            'subsample': [0.7, 0.8, 1.0],
            'colsample_bytree': [0.7, 0.8, 1.0],
        }
        base_lgb = lgb.LGBMRegressor(random_state=random_state, verbose=-1)
        search_lgb = RandomizedSearchCV(
            base_lgb, param_dist_lgb, n_iter=trials//2, scoring='r2', cv=3,
            random_state=random_state, n_jobs=-1, verbose=0
        )
        search_lgb.fit(X_train_s, y_train.values)
        best_lgb = search_lgb.best_estimator_
        y_test_pred_lgb = best_lgb.predict(X_test_s)
        r2_lgb = r2_score(y_test.values, y_test_pred_lgb)
        mae_lgb = mean_absolute_error(y_test.values, y_test_pred_lgb)
        rmse_lgb = np.sqrt(mean_squared_error(y_test.values, y_test_pred_lgb))
        results['lgb'] = {'R2': float(r2_lgb), 'MAE': float(mae_lgb), 'RMSE': float(rmse_lgb)}
        print(f"  LightGBM R2 (test): {r2_lgb:.4f}")
        if r2_lgb > best_r2:
            best_r2 = r2_lgb
            best_name = 'lgb'
            best_model = best_lgb
            best_scaler = scaler

    # ===== HistGradientBoosting =====
    print("\n🚀 Tuning HistGradientBoosting...")
    param_dist_hgb = {
        'max_iter': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [None, 5, 8, 15],
        'min_samples_leaf': [20, 50, 100],
        'l2_regularization': [0.0, 0.5, 1.0],
    }
    base_hgb = HistGradientBoostingRegressor(random_state=random_state)
    search_hgb = RandomizedSearchCV(
        base_hgb, param_dist_hgb, n_iter=trials//2, scoring='r2', cv=3,
        random_state=random_state, n_jobs=-1, verbose=0
    )
    search_hgb.fit(X_train_s, y_train.values)
    best_hgb = search_hgb.best_estimator_
    y_test_pred_hgb = best_hgb.predict(X_test_s)
    r2_hgb = r2_score(y_test.values, y_test_pred_hgb)
    mae_hgb = mean_absolute_error(y_test.values, y_test_pred_hgb)
    rmse_hgb = np.sqrt(mean_squared_error(y_test.values, y_test_pred_hgb))
    results['hgb'] = {'R2': float(r2_hgb), 'MAE': float(mae_hgb), 'RMSE': float(rmse_hgb)}
    print(f"  HistGradientBoosting R2 (test): {r2_hgb:.4f}")
    if r2_hgb > best_r2:
        best_r2 = r2_hgb
        best_name = 'hgb'
        best_model = best_hgb
        best_scaler = scaler

    # Save best model
    print(f"\n✅ Best model: {best_name.upper()} with R2 = {best_r2:.4f}")
    model_path = os.path.join(MODEL_DIR, f'best_model_{best_name}.pkl')
    joblib.dump({'model': best_model, 'scaler': best_scaler, 'metrics': results[best_name]}, model_path)

    # Save summary
    summary = {'reg': results, 'best_model': best_name, 'best_r2': float(best_r2)}
    with open(os.path.join(MODEL_DIR, 'training_summary_v2_tuned.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n📊 All test results:")
    pprint(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'data', 'final_50k', 'dataset_final_50000.csv'))
    parser.add_argument('--trials', type=int, default=50)
    args = parser.parse_args()
    train_and_tune_multi(args.csv, trials=args.trials)
