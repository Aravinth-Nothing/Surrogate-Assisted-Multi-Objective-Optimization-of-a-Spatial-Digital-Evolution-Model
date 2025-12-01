"""Surrogate model training with hyperparameter search."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
import joblib
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from digital_life.surrogate.feature_processing import load_dataset, FEATURE_COLUMNS
from digital_life.surrogate.surrogate_model import SurrogateModel


def train_surrogate(dataset_path: str, output_dir: str = None, verbose: bool = True,
                    target_transform: Optional[str] = None,
                    random_search_iters: int = 10):
    """Train surrogate model with hyperparameter search.
    
    Args:
        dataset_path: Path to CSV file with training data
        output_dir: Directory to save best model (default: digital_life/surrogate/models/)
        verbose: Print progress and results
    
    Returns:
        results: Dict with training results and best model info
    """
    
    start_time = time.time()
    
    # Setup output directory
    if output_dir is None:
        output_dir = Path(__file__).parent / 'models'
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if verbose:
        print("\n" + "="*80)
        print("SURROGATE MODEL TRAINING")
        print("="*80)
    
    # Load data
    if verbose:
        print(f"\n[1/5] Loading dataset from {dataset_path}...")
    X, y, df, feature_names = load_dataset(dataset_path, add_engineered=True, add_polynomial=True)
    n_samples, n_features = X.shape
    
    if verbose:
        print(f"  Samples: {n_samples:,}")
        print(f"  Features: {n_features}")
        print(f"  Target range: [{y.min():.1f}, {y.max():.1f}]")
    
    # Split data
    if verbose:
        print(f"\n[2/5] Splitting data (70/15/15 train/val/test)...")
    
    # 70% train, 30% temp (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    
    # 50% of temp = val, 50% of temp = test (each ~15% of total)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )
    
    if verbose:
        print(f"  Train: {len(X_train):,} samples")
        print(f"  Val:   {len(X_val):,} samples")
        print(f"  Test:  {len(X_test):,} samples")
    
    # Scale features
    if verbose:
        print(f"\n[3/5] Preprocessing features (StandardScaler)...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Optionally transform target to stabilize variance (e.g., log1p)
    inverse_transform = None
    if target_transform == 'log1p':
        if verbose:
            print("Applying log1p transform to target for training")
        y_train_t = np.log1p(y_train)
        y_val_t = np.log1p(y_val)
        y_test_t = np.log1p(y_test)
        inverse_transform = lambda x: np.expm1(x)
    else:
        y_train_t = y_train
        y_val_t = y_val
        y_test_t = y_test
    
    # Define models with hyperparameters
    # Use reduced/parallel-friendly defaults to keep training time reasonable
    models_config = {
        'RandomForest': {
            'model': RandomForestRegressor,
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [15, 20, 30],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2],
                'n_jobs': -1,
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingRegressor,
            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0],
            }
        },
        'MLP': {
            'model': MLPRegressor,
            'params': {
                'hidden_layer_sizes': [(128, 64), (256, 128), (256, 128, 64)],
                'solver': 'adam',
                'learning_rate_init': [0.001, 0.01],
                'early_stopping': True,
                'max_iter': 300,
                'alpha': [0.0001, 0.001],
            }
        },
        'HGB': {
            'model': __import__('sklearn.ensemble').ensemble.HistGradientBoostingRegressor,
            'params': {
                'max_iter': [100, 200, 300],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [None, 10, 15],
            }
        },
    }
    
    if HAS_XGBOOST:
        models_config['XGBoost'] = {
            'model': xgb.XGBRegressor,
            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0],
                'tree_method': 'hist',
            }
        }
    
    if HAS_LIGHTGBM:
        models_config['LightGBM'] = {
            'model': lgb.LGBMRegressor,
            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 10],
                'num_leaves': [31, 63, 127],
                'subsample': [0.8, 1.0],
            }
        }
    
    # Train models
    if verbose:
        print(f"\n[4/5] Training {len(models_config)} model types with hyperparameter search...")
        print(f"      (Using validation set for best model selection)")
    
    results = {}
    best_model_info = None
    best_val_r2 = -np.inf
    
    for model_name, config in models_config.items():
        if verbose:
            print(f"\n  {model_name}:")
        
        ModelClass = config['model']
        params_dict = config['params']
        
        # Grid search (simplified for speed on large datasets)
        param_combinations = _generate_param_combinations(params_dict)
        
        model_results = {
            'val_r2': -np.inf,
            'val_rmse': np.inf,
            'val_mae': np.inf,
            'test_r2': 0,
            'test_rmse': 0,
            'test_mae': 0,
            'best_model': None,
            'best_params': None,
        }
        
        # For speed, sample parameter combinations if there are many
        if len(param_combinations) > random_search_iters:
            import random
            param_candidates = random.sample(param_combinations, min(random_search_iters, len(param_combinations)))
        else:
            param_candidates = param_combinations[:2]

        for params in param_candidates:
            try:
                # Create and train model (do not force random_state into params blindly)
                model = ModelClass(**params)
                # Fit on transformed target if applicable
                model.fit(X_train_scaled, y_train_t)

                # Validate (transform predictions back when needed)
                y_val_pred_t = model.predict(X_val_scaled)
                y_val_pred = inverse_transform(y_val_pred_t) if inverse_transform is not None else y_val_pred_t
                val_r2 = r2_score(y_val, y_val_pred)
                val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
                val_mae = mean_absolute_error(y_val, y_val_pred)

                # Track best
                if val_r2 > model_results['val_r2']:
                    model_results['val_r2'] = val_r2
                    model_results['val_rmse'] = val_rmse
                    model_results['val_mae'] = val_mae
                    model_results['best_model'] = model
                    model_results['best_params'] = params

                    # Update global best
                    if val_r2 > best_val_r2:
                        best_val_r2 = val_r2
                        best_model_info = {
                            'name': model_name,
                            'model': model,
                            'params': params,
                        }

            except Exception as e:
                if verbose:
                    print(f"    Error with params {params}: {e}")
                continue
        
        # Test set evaluation (using best model for this type)
        if model_results['best_model'] is not None:
            y_test_pred_t = model_results['best_model'].predict(X_test_scaled)
            y_test_pred = inverse_transform(y_test_pred_t) if inverse_transform is not None else y_test_pred_t
            model_results['test_r2'] = r2_score(y_test, y_test_pred)
            model_results['test_rmse'] = np.sqrt(mean_squared_error(y_test, y_test_pred))
            model_results['test_mae'] = mean_absolute_error(y_test, y_test_pred)
        
        results[model_name] = model_results
        
        if verbose and model_results['best_model'] is not None:
            print(f"    Val R²: {model_results['val_r2']:.4f} | "
                  f"Test R²: {model_results['test_r2']:.4f}")
    
    # Save best model
    if verbose:
        print(f"\n[5/5] Saving best model...")
    
    # Attempt stacking of top estimators to improve generalization
    try:
        from sklearn.ensemble import StackingRegressor
        from sklearn.linear_model import RidgeCV
        base_estimators = []
        for name, r in results.items():
            if r.get('best_model') is not None:
                base_estimators.append((name, r['best_model']))
        if len(base_estimators) >= 2:
            if verbose:
                print("Attempting stacking of top estimators...")
            stacker = StackingRegressor(estimators=base_estimators, final_estimator=RidgeCV(), cv=5, n_jobs=-1, passthrough=False)
            # Fit on scaled training data (transformed target if used)
            try:
                stacker.fit(X_train_scaled, y_train_t)
                # Evaluate on validation
                y_val_pred_t = stacker.predict(X_val_scaled)
                y_val_pred = inverse_transform(y_val_pred_t) if inverse_transform is not None else y_val_pred_t
                val_r2 = r2_score(y_val, y_val_pred)
                if verbose:
                    print(f"  Stacked model Val R²: {val_r2:.4f}")
                # If stacking improved over global best, set as best
                if val_r2 > best_val_r2:
                    best_val_r2 = val_r2
                    best_model_info = {
                        'name': 'Stacked',
                        'model': stacker,
                        'params': None,
                    }
            except Exception as e:
                if verbose:
                    print(f"  Stacking failed: {e}")
    except Exception:
        # sklearn might not expose StackingRegressor in very old versions
        pass

    if best_model_info is not None:
        best_model_obj = SurrogateModel(
            model=best_model_info['model'],
            preprocessor=scaler,
            feature_names=feature_names,
            metadata={
                'model_type': best_model_info['name'],
                'validation_r2': float(best_val_r2),
                'n_samples': n_samples,
                'n_features': n_features,
                'target_transform': target_transform,
            }
        )
        
        model_path = output_dir / 'surrogate_best.pkl'
        best_model_obj.save(model_path)
        
        if verbose:
            print(f"  Saved to {model_path}")
            print(f"  Model: {best_model_info['name']}")
            print(f"  Validation R²: {best_val_r2:.4f}")
    
    # Print summary table
    if verbose:
        print("\n" + "="*80)
        print("MODEL COMPARISON TABLE")
        print("="*80)
        
        summary_df = pd.DataFrame([
            {
                'Model': name,
                'Val R²': f"{results[name]['val_r2']:.4f}",
                'Val RMSE': f"{results[name]['val_rmse']:.1f}",
                'Test R²': f"{results[name]['test_r2']:.4f}",
                'Test RMSE': f"{results[name]['test_rmse']:.1f}",
            }
            for name in results.keys()
        ])
        print(summary_df.to_string(index=False))
        
        elapsed = time.time() - start_time
        print(f"\nTotal training time: {elapsed:.1f}s")
        print("="*80 + "\n")
    
    return {
        'results': results,
        'best_model': best_model_info,
        'best_val_r2': best_val_r2,
        'scaler': scaler,
        'feature_names': feature_names,
    }


def _generate_param_combinations(params_dict: Dict) -> list:
    """Generate parameter combinations from dict of lists."""
    keys = list(params_dict.keys())
    values = [params_dict[k] if isinstance(params_dict[k], list) else [params_dict[k]] 
              for k in keys]
    
    # Cartesian product
    import itertools
    combinations = []
    for combo in itertools.product(*values):
        combinations.append(dict(zip(keys, combo)))
    
    return combinations


if __name__ == "__main__":
    # Test
    import sys
    
    dataset_path = "data/final_50k/dataset_final_50000.csv"
    
    if Path(dataset_path).exists():
        results = train_surrogate(dataset_path, verbose=True)
        print("Training completed successfully!")
    else:
        print(f"Dataset not found at {dataset_path}")
        print(f"Looking in: {Path(dataset_path).resolve()}")
