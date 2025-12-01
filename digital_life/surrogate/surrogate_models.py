"""Surrogate model wrappers for regression and classification.

Each model class implements train(), predict(), save(path), load(path) and stores metrics.
"""
import os
from typing import Any, Dict
import pickle

# Prefer joblib if available, otherwise fallback to pickle for save/load
try:
    import joblib as _joblib
    _HAVE_JOBLIB = True
except Exception:
    _joblib = None
    _HAVE_JOBLIB = False

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import math

try:
    from xgboost import XGBRegressor, XGBClassifier
    has_xgb = True
except Exception:
    has_xgb = False

try:
    import lightgbm as lgb
    has_lgb = True
except Exception:
    has_lgb = False


class BaseModel:
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.metrics: Dict[str, Any] = {}

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {"model": self.model, "metrics": self.metrics}
        if _HAVE_JOBLIB:
            _joblib.dump(payload, path)
        else:
            with open(path, 'wb') as f:
                pickle.dump(payload, f)

    def load(self, path: str):
        if _HAVE_JOBLIB:
            d = _joblib.load(path)
        else:
            with open(path, 'rb') as f:
                d = pickle.load(f)
        self.model = d.get("model")
        self.metrics = d.get("metrics", {})


class RegressionModel(BaseModel):
    def train(self, X_train, y_train, X_val=None, y_val=None):
        raise NotImplementedError()

    def predict(self, X):
        return self.model.predict(X)


class ClassificationModel(BaseModel):
    def train(self, X_train, y_train, X_val=None, y_val=None):
        raise NotImplementedError()

    def predict(self, X):
        return self.model.predict(X)


class RFRegressor(RegressionModel):
    def __init__(self, **kwargs):
        super().__init__("rf_reg")
        self.model = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42, **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        self.metrics = _reg_metrics(y_val if y_val is not None else y_train, preds)


class ExtraTreesReg(RegressionModel):
    def __init__(self, **kwargs):
        super().__init__("extra_reg")
        self.model = ExtraTreesRegressor(n_estimators=200, n_jobs=-1, random_state=42, **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        self.metrics = _reg_metrics(y_val if y_val is not None else y_train, preds)


class GBReg(RegressionModel):
    def __init__(self, **kwargs):
        super().__init__("gb_reg")
        self.model = GradientBoostingRegressor(n_estimators=200, random_state=42, **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        self.metrics = _reg_metrics(y_val if y_val is not None else y_train, preds)


class XGBReg(RegressionModel):
    def __init__(self, **kwargs):
        super().__init__("xgb_reg")
        if not has_xgb:
            raise RuntimeError("xgboost not installed")
        self.model = XGBRegressor(n_estimators=200, random_state=42, tree_method='hist', **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)] if X_val is not None else None, verbose=False)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        self.metrics = _reg_metrics(y_val if y_val is not None else y_train, preds)


class MLPReg(RegressionModel):
    def __init__(self, **kwargs):
        super().__init__("mlp_reg")
        self.model = MLPRegressor(hidden_layer_sizes=(128,64), max_iter=300, random_state=42, **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        self.metrics = _reg_metrics(y_val if y_val is not None else y_train, preds)


# Classification models
class RFClass(ClassificationModel):
    def __init__(self, **kwargs):
        super().__init__("rf_cls")
        self.model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        probs = self.model.predict_proba(X_val)[:,1] if X_val is not None else self.model.predict_proba(X_train)[:,1]
        self.metrics = _cls_metrics(y_val if y_val is not None else y_train, preds, probs)


class GBClass(ClassificationModel):
    def __init__(self, **kwargs):
        super().__init__("gb_cls")
        self.model = GradientBoostingClassifier(n_estimators=200, random_state=42, **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        probs = self.model.predict_proba(X_val)[:,1] if X_val is not None else self.model.predict_proba(X_train)[:,1]
        self.metrics = _cls_metrics(y_val if y_val is not None else y_train, preds, probs)


class XGBClass(ClassificationModel):
    def __init__(self, **kwargs):
        super().__init__("xgb_cls")
        if not has_xgb:
            raise RuntimeError("xgboost not installed")
        self.model = XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric='logloss', random_state=42, **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)] if X_val is not None else None, verbose=False)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        probs = self.model.predict_proba(X_val)[:,1] if X_val is not None else self.model.predict_proba(X_train)[:,1]
        self.metrics = _cls_metrics(y_val if y_val is not None else y_train, preds, probs)


class MLPClass(ClassificationModel):
    def __init__(self, **kwargs):
        super().__init__("mlp_cls")
        self.model = MLPClassifier(hidden_layer_sizes=(128,64), max_iter=300, random_state=42, **kwargs)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_val) if X_val is not None else self.model.predict(X_train)
        probs = self.model.predict_proba(X_val)[:,1] if X_val is not None else self.model.predict_proba(X_train)[:,1]
        self.metrics = _cls_metrics(y_val if y_val is not None else y_train, preds, probs)


def _reg_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def _cls_metrics(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": auc}
