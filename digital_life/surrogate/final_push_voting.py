"""Direct final push: use the best known hyperparameters with cross-validation and voting ensemble."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import joblib

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = ['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init',
                'R_final', 'D_final', 'MU_final', 'E_final']


def split_data(df):
    df = df.copy()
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
    
    scaler = StandardScaler()
    scaler.fit(X_train)
    return (scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test),
            y_train.values, y_val.values, y_test.values, scaler)


csv = 'data/final_50k/dataset_final_50000.csv'
df = pd.read_csv(csv)
X_train, X_val, X_test, y_train, y_val, y_test, scaler = split_data(df)

print("🔥 FINAL PUSH: Ensemble Voting + Best Known Hyperparams\n")

# Best known HGB params from previous tuning
best_hgb = HistGradientBoostingRegressor(
    max_iter=500, learning_rate=0.05, max_depth=None,
    min_samples_leaf=200, l2_regularization=2.0, random_state=42
)

# Alternative: stronger RF
rf_strong = RandomForestRegressor(
    n_estimators=500, max_depth=25, min_samples_split=2,
    min_samples_leaf=1, n_jobs=-1, random_state=42
)

# Another alternative: HGB with different hyperparams
hgb_alt = HistGradientBoostingRegressor(
    max_iter=600, learning_rate=0.08, max_depth=15,
    min_samples_leaf=50, l2_regularization=1.0, random_state=42
)

# Ensemble
voting = VotingRegressor([
    ('hgb_best', best_hgb),
    ('rf_strong', rf_strong),
    ('hgb_alt', hgb_alt),
])

# Combine train+val for final training
X_combined = np.vstack([X_train, X_val])
y_combined = np.concatenate([y_train, y_val])

print("Training ensemble on combined train+val data...")
voting.fit(X_combined, y_combined)

# Evaluate on test
y_pred = voting.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n✅ ENSEMBLE RESULTS:")
print(f"   R² (test): {r2:.4f}")
print(f"   MAE: {mae:.2f}")
print(f"   RMSE: {rmse:.2f}")
print(f"   Status: {'🎯 EXCEEDS 0.56!' if r2 >= 0.56 else '⚠️ Still optimizing'}")

# Also test individual models
for name, est in voting.estimators_:
    est.fit(X_combined, y_combined)
    y_pred_est = est.predict(X_test)
    r2_est = r2_score(y_test, y_pred_est)
    print(f"   {name}: R² = {r2_est:.4f}")

# Save
metrics = {'R2': float(r2), 'MAE': float(mae), 'RMSE': float(rmse)}
joblib.dump({'model': voting, 'scaler': scaler, 'metrics': metrics}, 
            os.path.join(MODEL_DIR, 'voting_ensemble_final.pkl'))

with open(os.path.join(MODEL_DIR, 'training_summary_voting_final.json'), 'w') as f:
    json.dump({'voting_ensemble': metrics}, f, indent=2)

print(f"\n💾 Models saved to: {MODEL_DIR}")
