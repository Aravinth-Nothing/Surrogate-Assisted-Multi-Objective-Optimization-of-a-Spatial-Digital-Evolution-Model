"""Surrogate model package for digital_life ecosystem.

This package contains utilities, model wrappers, and training harness for surrogate modeling.
Import submodules explicitly (e.g. `from digital_life.surrogate import surrogate_utils`).
"""

try:
    from .feature_processing import (
        load_dataset,
        prepare_features_for_inference,
        FEATURE_COLUMNS,
        TARGET_COLUMN,
        get_feature_names,
        get_feature_categories,
    )
    from .surrogate_model import SurrogateModel
    from .train_surrogate import train_surrogate
    
    __all__ = [
        'load_dataset',
        'prepare_features_for_inference',
        'SurrogateModel',
        'train_surrogate',
        'FEATURE_COLUMNS',
        'TARGET_COLUMN',
        'get_feature_names',
        'get_feature_categories',
    ]
except ImportError:
    # Fallback if modules not available
    __all__ = ["surrogate_utils", "surrogate_models", "surrogate_training"]
