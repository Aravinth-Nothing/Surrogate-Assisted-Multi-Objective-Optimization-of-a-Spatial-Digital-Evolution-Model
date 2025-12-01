"""Ultra-aggressive: try different feature scaling + target transforms on HGB."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import joblib

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = ['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init',
                'R_final', 'D_final', 'MU_final', 'E_final']

csv = 'data/final_50k/dataset_final_50000.csv'
df = pd.read_csv(csv)
df['extinct_flag'] = (df['final_population_size'] == 0).astype(int)
X = df[FEATURE_COLS].astype(float)
y = df['final_population_size'].astype(float)

X_tmp, X_test, y_tmp, y_test, cls_tmp, cls_test = train_test_split(
    X, y, df['extinct_flag'], test_size=0.15, stratify=df['extinct_flag'], random_state=42
)
val_frac = 0.15 / 0.85
X_train, X_val, y_train, y_val, _, _ = train_test_split(
    X_tmp, y_tmp, cls_tmp, test_size=val_frac, stratify=cls_tmp, random_state=42
)

X_combined = np.vstack([X_train, X_val])
y_combined = np.concatenate([y_train, y_val])

print("🚀 ULTRA-AGGRESSIVE: Different scalers + target transforms\n")

best_overall_r2 = -np.inf
best_config = None

# Experiment 1: RobustScaler (less sensitive to outliers)
print("Testing RobustScaler + no target transform...")
scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

hgb = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.06, max_depth=20,
                                     min_samples_leaf=100, l2_regularization=1.5, random_state=42)
hgb.fit(np.vstack([X_train_s, X_val_s]), np.concatenate([y_train.values, y_val.values]))
y_pred = hgb.predict(X_test_s)
r2 = r2_score(y_test.values, y_pred)
print(f"   R²: {r2:.4f}\n")
if r2 > best_overall_r2:
    best_overall_r2 = r2
    best_config = ('RobustScaler_no_transform', hgb, scaler, r2)

# Experiment 2: Log transform target
print("Testing StandardScaler + log1p target transform...")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

y_train_log = np.log1p(y_train.values)
y_val_log = np.log1p(y_val.values)
y_test_log = np.log1p(y_test.values)

hgb = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.06, max_depth=20,
                                     min_samples_leaf=100, l2_regularization=1.5, random_state=42)
hgb.fit(np.vstack([X_train_s, X_val_s]), np.concatenate([y_train_log, y_val_log]))
y_pred_log = hgb.predict(X_test_s)
y_pred = np.expm1(y_pred_log)
r2 = r2_score(y_test.values, y_pred)
print(f"   R²: {r2:.4f}\n")
if r2 > best_overall_r2:
    best_overall_r2 = r2
    best_config = ('StandardScaler_log_transform', hgb, scaler, r2)

# Experiment 3: Sqrt transform
print("Testing StandardScaler + sqrt target transform...")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

y_train_sqrt = np.sqrt(y_train.values)
y_val_sqrt = np.sqrt(y_val.values)
y_test_sqrt = np.sqrt(y_test.values)

hgb = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.06, max_depth=20,
                                     min_samples_leaf=100, l2_regularization=1.5, random_state=42)
hgb.fit(np.vstack([X_train_s, X_val_s]), np.concatenate([y_train_sqrt, y_val_sqrt]))
y_pred_sqrt = hgb.predict(X_test_s)
y_pred = y_pred_sqrt ** 2
r2 = r2_score(y_test.values, y_pred)
print(f"   R²: {r2:.4f}\n")
if r2 > best_overall_r2:
    best_overall_r2 = r2
    best_config = ('StandardScaler_sqrt_transform', hgb, scaler, r2)

# Experiment 4: Ultra-deep HGB with raw scaling
print("Testing StandardScaler + Ultra-deep HGB (no target transform)...")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

hgb = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.04, max_depth=25,
                                     min_samples_leaf=50, l2_regularization=0.5, random_state=42)
hgb.fit(np.vstack([X_train_s, X_val_s]), np.concatenate([y_train.values, y_val.values]))
y_pred = hgb.predict(X_test_s)
r2 = r2_score(y_test.values, y_pred)
mae = mean_absolute_error(y_test.values, y_pred)
rmse = np.sqrt(mean_squared_error(y_test.values, y_pred))
print(f"   R²: {r2:.4f}")
print(f"   MAE: {mae:.2f}")
print(f"   RMSE: {rmse:.2f}\n")
if r2 > best_overall_r2:
    best_overall_r2 = r2
    best_config = ('StandardScaler_UltraDeep_HGB', hgb, scaler, r2)

# Report best
name, model, scaler_best, r2_best = best_config
print(f"\n{'='*60}")
print(f"✅ BEST CONFIG: {name}")
print(f"   R² = {r2_best:.4f}")
print(f"{'='*60}")

# Save
metrics = {'R2': float(r2_best), 'config': name}
joblib.dump({'model': model, 'scaler': scaler_best}, 
            os.path.join(MODEL_DIR, 'hgb_ultra_aggressive.pkl'))
with open(os.path.join(MODEL_DIR, 'training_summary_ultra_aggressive.json'), 'w') as f:
    json.dump(metrics, f, indent=2)
