"""Maximum R² attempt: ensemble + advanced feature engineering.

Strategy:
1. Log-transform target to handle skewness
2. Create polynomial interaction features from initial+final traits
3. Train XGBoost, LightGBM, and HistGradientBoosting individually
4. Stack them with a meta-regressor
5. Report best individual + ensemble R²
"""
import os
import json
import argparse
from pprint import pprint

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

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


def engineer_features(X_train, X_val, X_test):
    """Create polynomial interactions + scale"""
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


def ensemble_max_r2(csv_path: str, random_state: int = 42):
    df = pd.read_csv(csv_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, random_state=random_state)
    
    # Feature engineering
    X_train_s, X_val_s, X_test_s, scaler, poly = engineer_features(X_train, X_val, X_test)
    
    # Log-transform target
    y_train_log = np.log1p(y_train.values)
    y_val_log = np.log1p(y_val.values)
    
    print("🏗️ Building ensemble with advanced features...")
    print(f"   Features: {X_train_s.shape[1]} (polynomial interactions + scaled)")
    print(f"   Target: log1p-transformed\n")
    
    results = {}
    
    # Build individual estimators
    estimators = []
    
    # HGB estimator
    print("   Training HistGradientBoosting...")
    hgb = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.05, max_depth=None, 
        min_samples_leaf=200, l2_regularization=2.0, random_state=random_state
    )
    hgb.fit(X_train_s, y_train_log)
    y_test_pred_hgb = np.expm1(hgb.predict(X_test_s))
    r2_hgb = r2_score(y_test.values, y_test_pred_hgb)
    results['hgb'] = {'R2': float(r2_hgb)}
    estimators.append(('hgb', hgb))
    print(f"     HGB R2: {r2_hgb:.4f}")
    
    # XGBoost estimator (if available)
    if HAS_XGB:
        print("   Training XGBoost...")
        xgb_est = xgb.XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=7, 
            subsample=0.8, colsample_bytree=0.8, random_state=random_state, tree_method='hist'
        )
        xgb_est.fit(X_train_s, y_train_log)
        y_test_pred_xgb = np.expm1(xgb_est.predict(X_test_s))
        r2_xgb = r2_score(y_test.values, y_test_pred_xgb)
        results['xgb'] = {'R2': float(r2_xgb)}
        estimators.append(('xgb', xgb_est))
        print(f"     XGB R2: {r2_xgb:.4f}")
    
    # LightGBM estimator (if available)
    if HAS_LGB:
        print("   Training LightGBM...")
        lgb_est = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=8, 
            num_leaves=127, subsample=0.8, colsample_bytree=0.8, random_state=random_state, verbose=-1
        )
        lgb_est.fit(X_train_s, y_train_log)
        y_test_pred_lgb = np.expm1(lgb_est.predict(X_test_s))
        r2_lgb = r2_score(y_test.values, y_test_pred_lgb)
        results['lgb'] = {'R2': float(r2_lgb)}
        estimators.append(('lgb', lgb_est))
        print(f"     LGB R2: {r2_lgb:.4f}")
    
    # Meta-regressor: HistGradientBoosting
    print("   Training meta-regressor (stacking)...")
    meta = HistGradientBoostingRegressor(max_iter=200, random_state=random_state)
    
    stacking = StackingRegressor(estimators=estimators, final_estimator=meta)
    stacking.fit(X_train_s, y_train_log)
    
    y_test_pred_stack = np.expm1(stacking.predict(X_test_s))
    r2_stack = r2_score(y_test.values, y_test_pred_stack)
    mae_stack = mean_absolute_error(y_test.values, y_test_pred_stack)
    rmse_stack = np.sqrt(mean_squared_error(y_test.values, y_test_pred_stack))
    
    results['stacking'] = {'R2': float(r2_stack), 'MAE': float(mae_stack), 'RMSE': float(rmse_stack)}
    print(f"     Stacking R2: {r2_stack:.4f}\n")
    
    # Determine best
    all_r2 = {k: v['R2'] for k, v in results.items()}
    best_name = max(all_r2, key=all_r2.get)
    best_r2 = all_r2[best_name]
    
    print(f"✅ Best model: {best_name.upper()} with R2 = {best_r2:.4f}")
    print("\n📊 All results:")
    pprint(results)
    
    # Save summary
    summary = {'results': results, 'best_model': best_name, 'best_r2': float(best_r2)}
    with open(os.path.join(MODEL_DIR, 'training_summary_ensemble.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Save best model
    if best_name == 'stacking':
        model_save = stacking
    else:
        model_save = [m for n, m in estimators if n == best_name][0]
    
    model_path = os.path.join(MODEL_DIR, f'best_model_{best_name}_ensemble.pkl')
    joblib.dump({'model': model_save, 'scaler': scaler, 'poly': poly, 'metrics': results[best_name]}, model_path)
    print(f"\n💾 Best model saved to: {model_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'data', 'final_50k', 'dataset_final_50000.csv'))
    args = parser.parse_args()
    ensemble_max_r2(args.csv)
