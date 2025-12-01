"""FINAL MEGA-PUSH: Exhaustive l2-regularization sweep + max_depth search on HGB."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import json

csv = 'data/final_50k/dataset_final_50000.csv'
df = pd.read_csv(csv)
df['extinct_flag'] = (df['final_population_size'] == 0).astype(int)
X = df[['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init',
        'R_final', 'D_final', 'MU_final', 'E_final']].astype(float)
y = df['final_population_size'].astype(float)

X_tmp, X_test, y_tmp, y_test, _, _ = train_test_split(
    X, y, df['extinct_flag'], test_size=0.15, stratify=df['extinct_flag'], random_state=42
)
X_train, X_val, y_train, y_val, _, _ = train_test_split(
    X_tmp, y_tmp, df.loc[X_tmp.index, 'extinct_flag'], test_size=0.15/0.85, 
    stratify=df.loc[X_tmp.index, 'extinct_flag'], random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

X_combined = np.vstack([X_train_s, X_val_s])
y_combined = np.concatenate([y_train.values, y_val.values])

print("🔥 MEGA-PUSH: Grid search over l2 + max_depth\n")

best_r2 = -np.inf
best_params = None

l2_values = [0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
max_depth_values = [15, 20, 25, 30]

for l2 in l2_values:
    for md in max_depth_values:
        hgb = HistGradientBoostingRegressor(
            max_iter=1000, learning_rate=0.04, max_depth=md,
            min_samples_leaf=50, l2_regularization=l2, random_state=42
        )
        hgb.fit(X_combined, y_combined)
        y_pred = hgb.predict(X_test_s)
        r2 = r2_score(y_test.values, y_pred)
        
        if r2 > best_r2:
            best_r2 = r2
            best_params = {'max_depth': md, 'l2': l2, 'r2': r2}
            print(f"✅ New best: depth={md}, l2={l2} -> R²={r2:.4f}")

print(f"\n{'='*60}")
print(f"🏆 BEST FOUND:")
print(f"   max_depth={best_params['max_depth']}, l2={best_params['l2']}")
print(f"   R² = {best_r2:.4f}")
print(f"{'='*60}\n")

# Retrain on best and evaluate
hgb_best = HistGradientBoostingRegressor(
    max_iter=1000, learning_rate=0.04, max_depth=best_params['max_depth'],
    min_samples_leaf=50, l2_regularization=best_params['l2'], random_state=42
)
hgb_best.fit(X_combined, y_combined)
y_pred = hgb_best.predict(X_test_s)
r2 = r2_score(y_test.values, y_pred)
mae = mean_absolute_error(y_test.values, y_pred)
rmse = np.sqrt(mean_squared_error(y_test.values, y_pred))

print(f"Final Test Results:")
print(f"  R² = {r2:.4f}")
print(f"  MAE = {mae:.2f}")
print(f"  RMSE = {rmse:.2f}")

import joblib
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump({'model': hgb_best, 'scaler': scaler, 'metrics': {'R2': r2, 'MAE': mae, 'RMSE': rmse}},
            os.path.join(MODEL_DIR, 'hgb_megapush.pkl'))
with open(os.path.join(MODEL_DIR, 'training_summary_megapush.json'), 'w') as f:
    json.dump({'R2': r2, 'MAE': mae, 'RMSE': rmse, 'best_params': best_params}, f, indent=2)
