"""Aggressive hyperparameter tuning on HistGradientBoosting with final-trait features.

Runs 100+ trials with expanded parameter grid to maximize R².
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

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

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


def aggressive_tune(csv_path: str, trials: int = 100, random_state: int = 42):
    df = pd.read_csv(csv_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, random_state=random_state)
    X_train_s, X_val_s, X_test_s, scaler = scale_data(X_train, X_val, X_test)

    print(f"🔍 Aggressive tuning: {trials} trials on HistGradientBoosting...")
    print(f"   Training set: {X_train_s.shape[0]} samples, {X_train_s.shape[1]} features")
    print(f"   Validation set: {X_val_s.shape[0]} samples")
    print(f"   Test set: {X_test_s.shape[0]} samples\n")

    # Aggressive parameter grid for HGB
    param_dist = {
        'max_iter': [50, 100, 150, 200, 250, 300, 400, 500],
        'learning_rate': [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
        'max_depth': [None, 3, 5, 7, 10, 15, 20],
        'min_samples_leaf': [5, 10, 20, 50, 100, 200],
        'l2_regularization': [0.0, 0.1, 0.3, 0.5, 1.0, 2.0],
    }

    base = HistGradientBoostingRegressor(random_state=random_state)
    search = RandomizedSearchCV(
        base, param_dist, n_iter=trials, scoring='r2', cv=5,
        random_state=random_state, n_jobs=-1, verbose=1
    )

    print("Starting RandomizedSearchCV...")
    search.fit(X_train_s, y_train.values)

    print("\n✅ Best hyperparameters:")
    pprint(search.best_params_)
    print(f"   CV R2 score: {search.best_score_:.4f}")

    # Evaluate on test
    best = search.best_estimator_
    y_test_pred = best.predict(X_test_s)
    r2 = r2_score(y_test.values, y_test_pred)
    mae = mean_absolute_error(y_test.values, y_test_pred)
    rmse = np.sqrt(mean_squared_error(y_test.values, y_test_pred))

    metrics = {
        'R2': float(r2),
        'MAE': float(mae),
        'RMSE': float(rmse),
        'CV_R2': float(search.best_score_),
    }

    print(f"\n📊 Test Set Results:")
    print(f"   R2: {r2:.4f}")
    print(f"   MAE: {mae:.2f}")
    print(f"   RMSE: {rmse:.2f}")

    # Save model and results
    model_path = os.path.join(MODEL_DIR, 'hgb_aggressive.pkl')
    joblib.dump({'model': best, 'scaler': scaler, 'metrics': metrics, 'best_params': search.best_params_}, model_path)
    print(f"\n💾 Model saved to: {model_path}")

    summary = {'hgb_aggressive': metrics, 'best_params': search.best_params_}
    with open(os.path.join(MODEL_DIR, 'training_summary_hgb_aggressive.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"💾 Summary saved to: training_summary_hgb_aggressive.json")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'data', 'final_50k', 'dataset_final_50000.csv'))
    parser.add_argument('--trials', type=int, default=100)
    args = parser.parse_args()
    aggressive_tune(args.csv, trials=args.trials)
