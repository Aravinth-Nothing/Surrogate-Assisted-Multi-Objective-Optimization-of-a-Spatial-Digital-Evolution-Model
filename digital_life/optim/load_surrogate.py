import os
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import joblib
except Exception:
    joblib = None

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None


class SurrogateWrapper:
    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        self.model_dir = model_dir
        self.feature_names = None
        # load scaler
        scaler_path = model_dir / 'scaler.joblib'
        if scaler_path.exists() and joblib is not None:
            self.scaler = joblib.load(str(scaler_path))
        else:
            self.scaler = None

        # load NN members
        self.nn_paths = sorted([str(p) for p in model_dir.glob('nn_member_*.pth')])
        self.nn_states = []
        if torch is not None:
            for p in self.nn_paths:
                try:
                    sd = torch.load(p, map_location='cpu')
                    self.nn_states.append(sd)
                except Exception:
                    # skip corrupt
                    continue

        # load stacking model
        self.gbm = None
        if joblib is not None:
            for fname in ('gbm.pkl', 'gbm.txt', 'gbm_fallback.pkl'):
                p = model_dir / fname
                if p.exists():
                    try:
                        self.gbm = joblib.load(str(p))
                        break
                    except Exception:
                        # LightGBM saved as native format may not load via joblib; try lgb
                        try:
                            import lightgbm as lgb
                            self.gbm = lgb.Booster(model_file=str(p))
                            break
                        except Exception:
                            continue

        # load calibrator
        self.alpha = 1.0
        calibrator_path = model_dir / 'calibrator.json'
        if calibrator_path.exists():
            try:
                with open(calibrator_path, 'r') as f:
                    j = json.load(f)
                    self.alpha = float(j.get('alpha', 1.0))
            except Exception:
                self.alpha = 1.0

        # artifacts.json may contain feature ordering
        artifacts_path = model_dir / 'artifacts.json'
        if artifacts_path.exists():
            try:
                with open(artifacts_path, 'r') as f:
                    art = json.load(f)
                    self.feature_names = art.get('feature_names')
            except Exception:
                self.feature_names = None

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            return X.astype(float)
        return self.scaler.transform(X)

    def predict_mean_var(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        X: ndarray (n_samples, n_features)
        returns (mu, var) arrays shape (n_samples,)
        """
        X = np.asarray(X)
        Xs = self._scale(X)

        n = Xs.shape[0]
        # If we have NN states, predict per member
        mus = []
        vars_ = []
        if torch is not None and len(self.nn_states) > 0:
            for sd in self.nn_states:
                # create model from state dict
                try:
                    # infer input dim
                    from importlib import import_module
                    nn_mod = import_module('digital_life.surrogate.nn_model')
                    model = nn_mod.HeteroskedasticMLP(Xs.shape[1])
                    model.load_state_dict(sd)
                    model.eval()
                    with torch.no_grad():
                        xb = torch.from_numpy(Xs.astype('float32'))
                        mu_t, s_t = model(xb)
                        mu_k = mu_t.cpu().numpy().reshape(-1)
                        sigma2_k = np.exp(s_t.cpu().numpy().reshape(-1)) + 1e-12
                        mus.append(mu_k)
                        vars_.append(sigma2_k)
                except Exception:
                    continue

        if len(mus) == 0:
            # fallback: try gbm prediction for mean and estimate small constant variance
            mu = None
            if self.gbm is not None:
                try:
                    mu = self.gbm.predict(Xs)
                except Exception:
                    # lightgbm Booster
                    try:
                        mu = self.gbm.predict(Xs)
                    except Exception:
                        mu = np.zeros(n)
            else:
                mu = np.zeros(n)
            var = np.ones(n) * 1e-2
            var = var * self.alpha
            return mu, var

        mus = np.stack(mus, axis=0)  # K x n
        vars_ = np.stack(vars_, axis=0)
        mu_ens = np.mean(mus, axis=0)
        sigma2_aleat = np.mean(vars_, axis=0)
        sigma2_epist = np.mean((mus - mu_ens[None, :]) ** 2, axis=0)
        sigma2_total = sigma2_aleat + sigma2_epist

        # stack correction on mean if available
        mu_stack = mu_ens
        if self.gbm is not None:
            try:
                X_meta = np.concatenate([Xs, mu_ens.reshape(-1, 1), sigma2_aleat.reshape(-1, 1), sigma2_epist.reshape(-1, 1)], axis=1)
                try:
                    mu_stack = self.gbm.predict(X_meta)
                except Exception:
                    # LightGBM Booster
                    mu_stack = self.gbm.predict(X_meta)
            except Exception:
                mu_stack = mu_ens

        sigma2_total = sigma2_total * float(self.alpha)
        # ensure finite
        mu_stack = np.nan_to_num(mu_stack, nan=0.0, posinf=1e12, neginf=-1e12)
        sigma2_total = np.nan_to_num(sigma2_total, nan=1e-6, posinf=1e12)

        return mu_stack.reshape(-1), sigma2_total.reshape(-1)


def load_surrogate(model_dir: Path) -> SurrogateWrapper:
    return SurrogateWrapper(Path(model_dir))
