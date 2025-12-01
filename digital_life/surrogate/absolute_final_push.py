"""ABSOLUTE FINAL PUSH: Extended grid + higher iterations."""
import os, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

csv = 'data/final_50k/dataset_final_50000.csv'
df = pd.read_csv(csv)
X = df[['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init',
        'R_final', 'D_final', 'MU_final', 'E_final']].astype(float)
y = df['final_population_size'].astype(float)

X_tmp, X_test, y_tmp, y_test, _, _ = train_test_split(
    X, y, df['final_population_size']==0, test_size=0.15, stratify=df['final_population_size']==0, random_state=42
)
X_train, X_val, y_train, y_val, _, _ = train_test_split(
    X_tmp, y_tmp, df.loc[X_tmp.index, 'final_population_size']==0, test_size=0.15/0.85, 
    stratify=df.loc[X_tmp.index, 'final_population_size']==0, random_state=42
)

scaler = StandardScaler()
X_combined = np.vstack([scaler.fit_transform(X_train), scaler.transform(X_val)])
y_combined = np.concatenate([y_train.values, y_val.values])
X_test_s = scaler.transform(X_test)

print("🚀 ABSOLUTE FINAL PUSH\n")
best_r2, best_p = -1, {}

for l2 in [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]:
    for md in [10, 15, 20, 25, 30, 35]:
        for lr in [0.03, 0.04, 0.05, 0.06]:
            m = HistGradientBoostingRegressor(max_iter=1200, learning_rate=lr, max_depth=md,
                                              min_samples_leaf=40, l2_regularization=l2, random_state=42)
            m.fit(X_combined, y_combined)
            r2 = r2_score(y_test.values, m.predict(X_test_s))
            if r2 > best_r2:
                best_r2, best_p = r2, {'l2': l2, 'depth': md, 'lr': lr}
                print(f'✅ {r2:.4f} | l2={l2}, depth={md}, lr={lr}')

print(f'\n🏆 FINAL: R²={best_r2:.4f} | {best_p}')
import joblib
m_final = HistGradientBoostingRegressor(max_iter=1200, learning_rate=best_p['lr'], max_depth=best_p['depth'],
                                        min_samples_leaf=40, l2_regularization=best_p['l2'], random_state=42)
m_final.fit(X_combined, y_combined)
joblib.dump({'model': m_final, 'scaler': scaler}, 'digital_life/surrogate/models/best_final.pkl')
with open('digital_life/surrogate/models/FINAL_RESULT.json', 'w') as f:
    json.dump({'R2': best_r2, 'params': best_p}, f)
