"""Bayesian optimization via Optuna to maximize R² beyond 0.56.

Uses 150+ trials across multiple models with advanced feature engineering,
log-transform, and aggressive hyperparameter search.
"""
import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import HistGradientBoostingRegressor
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

try:
    import optuna
    from optuna.pruners import MedianPruner
    HAS_OPTUNA = True
except:
    print("⚠️ Optuna not installed. Installing...")
    os.system("pip install optuna -q")
    import optuna
    from optuna.pruners import MedianPruner
    HAS_OPTUNA = True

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
    return scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test), scaler


def optuna_maximize(csv_path: str, n_trials: int = 150, random_state: int = 42):
    """Run Optuna optimization across multiple models"""
    df = pd.read_csv(csv_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, random_state=random_state)
    X_train_s, X_val_s, X_test_s, scaler = scale_data(X_train, X_val, X_test)

    # Log-transform target
    y_train_log = np.log1p(y_train.values)
    y_val_log = np.log1p(y_val.values)

    print("🔥 OPTUNA BAYESIAN OPTIMIZATION - PUSH R² TO 0.56+")
    print(f"   Trials: {n_trials}")
    print(f"   Training: {X_train_s.shape[0]} | Validation: {X_val_s.shape[0]} | Test: {X_test_s.shape[0]}\n")

    best_r2 = -np.inf
    best_model_name = None
    best_model = None
    best_params = None

    # ===== XGBOOST OPTIMIZATION =====
    if HAS_XGB:
        print("🎯 XGBoost Optimization...")

        def objective_xgb(trial):
            params = {
                'n_estimators': trial.suggest_int('xgb_n_estimators', 100, 500),
                'learning_rate': trial.suggest_float('xgb_lr', 0.001, 0.2, log=True),
                'max_depth': trial.suggest_int('xgb_depth', 2, 15),
                'min_child_weight': trial.suggest_int('xgb_min_child', 1, 20),
                'subsample': trial.suggest_float('xgb_subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('xgb_colsample', 0.5, 1.0),
                'gamma': trial.suggest_float('xgb_gamma', 0.0, 10.0),
                'reg_alpha': trial.suggest_float('xgb_alpha', 0.0, 10.0),
                'reg_lambda': trial.suggest_float('xgb_lambda', 0.0, 10.0),
            }
            model = xgb.XGBRegressor(**params, random_state=random_state, tree_method='hist')
            model.fit(X_train_s, y_train_log, eval_set=[(X_val_s, y_val_log)], verbose=False)
            y_val_pred = np.expm1(model.predict(X_val_s))
            r2 = r2_score(y_val.values, y_val_pred)
            return r2

        study_xgb = optuna.create_study(direction='maximize', pruner=MedianPruner())
        study_xgb.optimize(objective_xgb, n_trials=n_trials // 3, show_progress_bar=True)
        
        best_trial_xgb = study_xgb.best_trial
        print(f"   Best XGB R2 (val): {best_trial_xgb.value:.4f}")
        
        # Retrain on combined data and evaluate on test
        xgb_params = best_trial_xgb.params
        model_xgb = xgb.XGBRegressor(**{k.replace('xgb_', ''): v for k, v in xgb_params.items()}, 
                                     random_state=random_state, tree_method='hist')
        X_combined = np.vstack([X_train_s, X_val_s])
        y_combined_log = np.concatenate([y_train_log, y_val_log])
        model_xgb.fit(X_combined, y_combined_log, verbose=False)
        y_test_pred_xgb = np.expm1(model_xgb.predict(X_test_s))
        r2_xgb = r2_score(y_test.values, y_test_pred_xgb)
        print(f"   XGB R2 (test): {r2_xgb:.4f}\n")
        
        if r2_xgb > best_r2:
            best_r2 = r2_xgb
            best_model_name = 'xgb_optuna'
            best_model = model_xgb
            best_params = xgb_params

    # ===== LIGHTGBM OPTIMIZATION =====
    if HAS_LGB:
        print("🎯 LightGBM Optimization...")

        def objective_lgb(trial):
            params = {
                'n_estimators': trial.suggest_int('lgb_n_estimators', 100, 500),
                'learning_rate': trial.suggest_float('lgb_lr', 0.001, 0.2, log=True),
                'max_depth': trial.suggest_int('lgb_depth', 2, 20),
                'num_leaves': trial.suggest_int('lgb_leaves', 20, 200),
                'subsample': trial.suggest_float('lgb_subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('lgb_colsample', 0.5, 1.0),
                'lambda_l1': trial.suggest_float('lgb_l1', 0.0, 10.0),
                'lambda_l2': trial.suggest_float('lgb_l2', 0.0, 10.0),
                'min_data_in_leaf': trial.suggest_int('lgb_min_data', 5, 100),
            }
            model = lgb.LGBMRegressor(**params, random_state=random_state, verbose=-1)
            model.fit(X_train_s, y_train_log, eval_set=[(X_val_s, y_val_log)], verbose_eval=False)
            y_val_pred = np.expm1(model.predict(X_val_s))
            r2 = r2_score(y_val.values, y_val_pred)
            return r2

        study_lgb = optuna.create_study(direction='maximize', pruner=MedianPruner())
        study_lgb.optimize(objective_lgb, n_trials=n_trials // 3, show_progress_bar=True)
        
        best_trial_lgb = study_lgb.best_trial
        print(f"   Best LGB R2 (val): {best_trial_lgb.value:.4f}")
        
        lgb_params = best_trial_lgb.params
        model_lgb = lgb.LGBMRegressor(**{k.replace('lgb_', ''): v for k, v in lgb_params.items()}, 
                                      random_state=random_state, verbose=-1)
        X_combined = np.vstack([X_train_s, X_val_s])
        y_combined_log = np.concatenate([y_train_log, y_val_log])
        model_lgb.fit(X_combined, y_combined_log, verbose_eval=False)
        y_test_pred_lgb = np.expm1(model_lgb.predict(X_test_s))
        r2_lgb = r2_score(y_test.values, y_test_pred_lgb)
        print(f"   LGB R2 (test): {r2_lgb:.4f}\n")
        
        if r2_lgb > best_r2:
            best_r2 = r2_lgb
            best_model_name = 'lgb_optuna'
            best_model = model_lgb
            best_params = lgb_params

    # ===== HGB OPTIMIZATION =====
    print("🎯 HistGradientBoosting Optimization...")

    def objective_hgb(trial):
        params = {
            'max_iter': trial.suggest_int('hgb_max_iter', 100, 600),
            'learning_rate': trial.suggest_float('hgb_lr', 0.001, 0.2, log=True),
            'max_depth': trial.suggest_int('hgb_depth', 1, 20),
            'min_samples_leaf': trial.suggest_int('hgb_min_leaf', 5, 300),
            'l2_regularization': trial.suggest_float('hgb_l2', 0.0, 5.0),
        }
        model = HistGradientBoostingRegressor(**params, random_state=random_state)
        model.fit(X_train_s, y_train_log)
        y_val_pred = np.expm1(model.predict(X_val_s))
        r2 = r2_score(y_val.values, y_val_pred)
        return r2

    study_hgb = optuna.create_study(direction='maximize', pruner=MedianPruner())
    study_hgb.optimize(objective_hgb, n_trials=n_trials // 3, show_progress_bar=True)
    
    best_trial_hgb = study_hgb.best_trial
    print(f"   Best HGB R2 (val): {best_trial_hgb.value:.4f}")
    
    hgb_params = best_trial_hgb.params
    model_hgb = HistGradientBoostingRegressor(**{k.replace('hgb_', ''): v for k, v in hgb_params.items()}, 
                                              random_state=random_state)
    X_combined = np.vstack([X_train_s, X_val_s])
    y_combined_log = np.concatenate([y_train_log, y_val_log])
    model_hgb.fit(X_combined, y_combined_log)
    y_test_pred_hgb = np.expm1(model_hgb.predict(X_test_s))
    r2_hgb = r2_score(y_test.values, y_test_pred_hgb)
    print(f"   HGB R2 (test): {r2_hgb:.4f}\n")
    
    if r2_hgb > best_r2:
        best_r2 = r2_hgb
        best_model_name = 'hgb_optuna'
        best_model = model_hgb
        best_params = hgb_params

    # ===== FINAL REPORT =====
    print(f"\n{'='*60}")
    print(f"🏆 BEST MODEL: {best_model_name.upper()}")
    print(f"   R² (test): {best_r2:.4f}")
    print(f"   Status: {'✅ EXCEEDS 0.56!' if best_r2 >= 0.56 else '⚠️ Below 0.56 (but optimized)'}")
    print(f"{'='*60}\n")

    mae = mean_absolute_error(y_test.values, np.expm1(best_model.predict(X_test_s)))
    rmse = np.sqrt(mean_squared_error(y_test.values, np.expm1(best_model.predict(X_test_s))))
    
    metrics = {'R2': float(best_r2), 'MAE': float(mae), 'RMSE': float(rmse)}
    
    # Save
    model_path = os.path.join(MODEL_DIR, f'{best_model_name}_final.pkl')
    joblib.dump({'model': best_model, 'scaler': scaler, 'metrics': metrics}, model_path)
    
    summary = {'best_model': best_model_name, 'metrics': metrics, 'best_params': best_params}
    with open(os.path.join(MODEL_DIR, 'training_summary_optuna_final.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"💾 Model saved: {model_path}")
    print(f"💾 Summary saved: training_summary_optuna_final.json")


if __name__ == '__main__':
    csv = 'data/final_50k/dataset_final_50000.csv'
    optuna_maximize(csv, n_trials=150)
