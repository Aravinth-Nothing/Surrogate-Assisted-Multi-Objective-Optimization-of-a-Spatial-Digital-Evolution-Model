"""
Fast Inference Module for Digital Life Surrogate Models

Provides optimized prediction function using pre-trained best model
with on-the-fly feature engineering.
"""

import os
import pickle
import numpy as np
import pandas as pd
from digital_life.sim.feature_engineering import add_engineered_features

# Import Pipeline for pickle loading compatibility
try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False
    from sklearn.pipeline import Pipeline


def predict_final_population(config_dict, model_path=None):
    """
    Predict final population size using engineered features.
    
    Parameters
    ----------
    config_dict : dict
        Configuration dictionary with keys:
        - init_pop: Initial population size
        - timesteps: Simulation duration
        - sigma_frac: Mutation standard deviation fraction
        - R_init: Initial reproduction rate
        - D_init: Initial death rate
        - MU_init: Initial mutation rate
        - E_init: Initial energy level
        
        Optional keys (will be set to 0 if missing):
        - seed, R_final, D_final, MU_final, E_final, final_population_size
    
    model_path : str, optional
        Path to saved best model. If None, uses default location.
        Expected format: {'model': sklearn_model, 'scaler': scaler, 'metrics': dict}
    
    Returns
    -------
    dict
        Dictionary with keys:
        - 'final_population_size': Predicted final population (float)
        - 'prediction_confidence': Model's uncertainty estimate (if available)
    """
    
    # Set default model path if not provided
    if model_path is None:
        model_path = os.path.join(
            os.path.dirname(__file__),
            'models',
            'surrogate_best.pkl'
        )
    
    # Load model, scaler, and metadata
    try:
        if HAS_JOBLIB:
            model_data = joblib.load(model_path)
        else:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Best model not found at {model_path}. "
            "Please train models first using the training notebook."
        )
    
    model = model_data.get('model')
    feature_cols = model_data.get('feature_cols')
    
    if model is None:
        raise ValueError("Invalid model file: missing 'model' key")
    if feature_cols is None:
        raise ValueError("Invalid model file: missing 'feature_cols' key")
    
    # Note: scaler may be embedded in Pipeline or None - both are okay
    
    # Create single-row dataframe from config_dict
    row = config_dict.copy()
    
    # Fill missing optional columns with defaults
    optional_cols = ['seed', 'R_final', 'D_final', 'MU_final', 'E_final', 'final_population_size']
    for col in optional_cols:
        if col not in row:
            row[col] = 0
    
    df = pd.DataFrame([row])
    
    # Apply feature engineering
    df = add_engineered_features(df)
    
    # Extract features in same order as training
    X = df[feature_cols].values
    
    # Make prediction (scaler may be embedded in Pipeline)
    y_pred = model.predict(X)[0]
    
    # Clamp to valid range (population size cannot be negative)
    y_pred = max(0.0, float(y_pred))
    
    # Calculate confidence if model supports predict_std
    confidence = None
    if hasattr(model, 'score'):
        try:
            # For tree-based models, use mean absolute error approximation
            confidence = None  # Reserved for future use
        except:
            pass
    
    return {
        'final_population_size': y_pred,
        'prediction_confidence': confidence
    }


def batch_predict_final_population(config_list, model_path=None):
    """
    Batch predict final population sizes.
    
    Parameters
    ----------
    config_list : list of dict
        List of configuration dictionaries
    
    model_path : str, optional
        Path to saved best model
    
    Returns
    -------
    list of dict
        List of prediction results, one per input config
    """
    return [predict_final_population(config, model_path) for config in config_list]


if __name__ == '__main__':
    # Test inference
    test_config = {
        'init_pop': 100,
        'timesteps': 100,
        'sigma_frac': 0.5,
        'R_init': 1.2,
        'D_init': 0.3,
        'MU_init': 0.01,
        'E_init': 0.8
    }
    
    try:
        result = predict_final_population(test_config)
        print("Prediction successful!")
        print(f"Predicted final population: {result['final_population_size']:.1f}")
    except FileNotFoundError as e:
        print(f"Model not trained yet: {e}")
    except Exception as e:
        print(f"Error: {e}")
