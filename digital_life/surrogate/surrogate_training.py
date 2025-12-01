"""Training harness for surrogate models.

Usage:
    Run as a script to train all models and save to disk.
"""
import os
import json
from typing import Dict

import numpy as np
import pandas as pd

from digital_life.surrogate.surrogate_utils import load_dataset, split_and_scale, save_scaler
from digital_life.surrogate.surrogate_models import RFRegressor, ExtraTreesReg, GBReg, XGBReg, MLPReg, RFClass, GBClass, XGBClass, MLPClass

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = ['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init']
TARGET_REG = 'final_population_size'
TARGET_CLS = 'final_population_size'


def train_all(csv_path: str, random_state: int = 42):
    df = pd.read_csv(csv_path)

    # define extinction flag
    df['extinct_flag'] = (df[TARGET_REG] == 0).astype(int)

    split = split_and_scale(df, FEATURE_COLS, TARGET_REG, 'extinct_flag', test_size=0.15, val_size=0.15, random_state=random_state, scaler_path=os.path.join(MODEL_DIR, 'scaler.pkl'))

    X_train = split['X_train']
    X_val = split['X_val']
    X_test = split['X_test']

    y_reg_train = split['y_reg_train']
    y_reg_val = split['y_reg_val']
    y_reg_test = split['y_reg_test']

    y_cls_train = split['y_cls_train']
    y_cls_val = split['y_cls_val']
    y_cls_test = split['y_cls_test']

    models_reg = {
        'rf_reg': RFRegressor(),
        'extra_reg': ExtraTreesReg(),
        'gb_reg': GBReg(),
        'mlp_reg': MLPReg(),
    }

    # optionally add xgboost if available
    try:
        models_reg['xgb_reg'] = XGBReg()
    except Exception:
        pass

    models_cls = {
        'rf_cls': RFClass(),
        'gb_cls': GBClass(),
        'mlp_cls': MLPClass(),
    }
    try:
        models_cls['xgb_cls'] = XGBClass()
    except Exception:
        pass

    results = {'reg': {}, 'cls': {}}

    # Train regression
    for name, m in models_reg.items():
        print('Training', name)
        m.train(X_train, y_reg_train, X_val, y_reg_val)
        m.save(os.path.join(MODEL_DIR, f'{name}.pkl'))
        results['reg'][name] = m.metrics

    # Train classification
    for name, m in models_cls.items():
        print('Training', name)
        m.train(X_train, y_cls_train, X_val, y_cls_val)
        m.save(os.path.join(MODEL_DIR, f'{name}.pkl'))
        results['cls'][name] = m.metrics

    # Save results summary
    with open(os.path.join(MODEL_DIR, 'training_summary.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print('Training complete. Models saved to', MODEL_DIR)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'data', 'final_50k', 'dataset_final_50000.csv'))
    args = parser.parse_args()
    train_all(args.csv)
