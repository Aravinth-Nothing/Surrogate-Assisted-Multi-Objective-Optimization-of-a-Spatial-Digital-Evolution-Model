"""Feature processing for surrogate model training and inference."""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import os


# Define feature columns in correct order
ORIGINAL_COLUMNS = [
    'seed', 'init_pop', 'timesteps', 'sigma_frac',
    'R_init', 'D_init', 'MU_init', 'E_init',
    'R_final', 'D_final', 'MU_final', 'E_final',
    'final_population_size'
]

EARLY_FEATURE_COLUMNS = [
    'early_pop_5', 'early_mean_R_5', 'early_mean_D_5', 'early_mean_MU_5', 'early_mean_E_5',
    'early_pop_10', 'early_mean_R_10', 'early_mean_D_10', 'early_mean_MU_10', 'early_mean_E_10'
]

ENGINEERED_FEATURES = [
    'R_over_D', 'R_times_E', 'E_over_D', 'R_times_D', 'R_times_MU', 'D_times_MU', 'E_times_MU', 'R_times_sigma',
    'R_init_sq', 'D_init_sq', 'MU_init_sq', 'E_init_sq',
    'log_R', 'log_D', 'log_MU', 'log_E',
    'expected_offspring', 'expected_deaths', 'mutation_load', 'energy_pressure',
    'crowding_initial', 'crowding_decay', 'repro_efficiency', 'chaos_factor'
]

# Feature columns for ML (excluding target and seed)
CONFIG_FEATURES = ['init_pop', 'timesteps', 'sigma_frac']
INITIAL_TRAITS = ['R_init', 'D_init', 'MU_init', 'E_init']
FINAL_TRAITS = ['R_final', 'D_final', 'MU_final', 'E_final']

FEATURE_COLUMNS = (
    CONFIG_FEATURES + 
    INITIAL_TRAITS + 
    FINAL_TRAITS + 
    EARLY_FEATURE_COLUMNS + 
    ENGINEERED_FEATURES
)

TARGET_COLUMN = 'final_population_size'


def _add_polynomial_and_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add polynomial and cross-interaction features for nonlinear modeling."""
    df = df.copy()
    
    # Core traits
    traits = ['R_init', 'D_init', 'MU_init', 'E_init']
    config = ['init_pop', 'timesteps', 'sigma_frac']
    early_t5 = ['early_pop_5', 'early_mean_R_5', 'early_mean_D_5', 'early_mean_MU_5', 'early_mean_E_5']
    early_t10 = ['early_pop_10', 'early_mean_R_10', 'early_mean_D_10', 'early_mean_MU_10', 'early_mean_E_10']
    
    # Polynomial features (select high-impact ones)
    for col in traits + config + early_t5 + early_t10:
        if col in df.columns and col not in ['init_pop', 'timesteps', 'sigma_frac']:  # avoid exploding config
            df[f'{col}_pow3'] = np.power(np.clip(df[col], 0.001, 1e6), 3)
            df[f'{col}_sqrt'] = np.sqrt(np.clip(df[col], 0.001, 1e6))
    
    # 3-way interactions: trait × early × config
    if 'R_init' in df.columns and 'early_pop_5' in df.columns and 'timesteps' in df.columns:
        df['R_early_time'] = df['R_init'] * df['early_pop_5'] * (df['timesteps'] / 1000.0)
    if 'E_init' in df.columns and 'early_pop_10' in df.columns and 'sigma_frac' in df.columns:
        df['E_early_noise'] = df['E_init'] * df['early_pop_10'] * df['sigma_frac']
    if 'MU_init' in df.columns and 'early_mean_MU_5' in df.columns:
        df['mutation_feedback'] = df['MU_init'] * df['early_mean_MU_5'] * 1e4
    
    # Growth trajectory: (pop_t10 - pop_t5) / pop_t5
    if 'early_pop_5' in df.columns and 'early_pop_10' in df.columns:
        df['growth_rate_5to10'] = np.divide(
            df['early_pop_10'] - df['early_pop_5'],
            df['early_pop_5'] + 1,
            where=df['early_pop_5'] > 0,
            out=np.zeros_like(df['early_pop_5'])
        )
    
    # Trait convergence: final vs initial
    if 'R_init' in df.columns and 'R_final' in df.columns:
        df['R_evolution_ratio'] = np.divide(df['R_final'], df['R_init'] + 1e-6)
    if 'E_init' in df.columns and 'E_final' in df.columns:
        df['E_evolution_ratio'] = np.divide(df['E_final'], df['E_init'] + 1e-6)
    
    return df


def load_dataset(path: str, add_engineered: bool = True, add_polynomial: bool = True) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, list]:
    """Load dataset and prepare features.
    
    Args:
        path: Path to CSV file
        add_engineered: Whether to add engineered features (requires feature_engineering module)
        add_polynomial: Whether to add polynomial and interaction features
    
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Target vector (n_samples,)
        df: Full dataframe with all columns
    """
    # Load CSV
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape}")
    
    # Add engineered features if requested
    if add_engineered:
        try:
            from digital_life.sim.feature_engineering import add_engineered_features
            df = add_engineered_features(df)
            print(f"After feature engineering: {df.shape}")
        except Exception as e:
            print(f"Warning: Could not add engineered features: {e}")
    
    # Add polynomial and interaction features
    if add_polynomial:
        df = _add_polynomial_and_interaction_features(df)
        print(f"After polynomial/interaction features: {df.shape}")
    
    # Extract target
    y = df[TARGET_COLUMN].values.astype(np.float32)
    
    # Extract features (handle missing columns)
    available_features = [col for col in FEATURE_COLUMNS if col in df.columns]
    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    X = df[available_features].values.astype(np.float32)
    
    # Add any new polynomial/interaction columns to X
    poly_cols = [col for col in df.columns if col not in FEATURE_COLUMNS and col != TARGET_COLUMN and col != 'seed']
    if poly_cols:
        X_poly = df[poly_cols].values.astype(np.float32)
        X = np.hstack([X, X_poly])
        available_features.extend(poly_cols)
        print(f"Added {len(poly_cols)} polynomial/interaction features")

    print(f"Features used: {len(available_features)}")
    if missing_features:
        print(f"Missing expected features ({len(missing_features)}): {missing_features}")
    print(f"Target: {TARGET_COLUMN}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")

    return X, y, df, available_features


def prepare_features_for_inference(sample_dict: Dict[str, Any], df_template: pd.DataFrame = None) -> np.ndarray:
    """Prepare features from a configuration dictionary for inference.
    
    Args:
        sample_dict: Dictionary with keys matching FEATURE_COLUMNS
        df_template: Optional template dataframe for consistent column ordering
    
    Returns:
        features: 1D array of shape (n_features,)
    """
    # Create dataframe from dict
    if df_template is not None:
        # Use template columns
        sample_data = {col: [sample_dict.get(col, 0.0)] for col in df_template.columns if col != TARGET_COLUMN}
        df_sample = pd.DataFrame(sample_data)
    else:
        # Use FEATURE_COLUMNS
        sample_data = {col: sample_dict.get(col, 0.0) for col in FEATURE_COLUMNS}
        df_sample = pd.DataFrame([sample_data])
    
    # Select available features
    available_features = [col for col in FEATURE_COLUMNS if col in df_sample.columns]
    features = df_sample[available_features].values[0].astype(np.float32)
    
    return features


def get_feature_names() -> list:
    """Get ordered list of feature column names."""
    return FEATURE_COLUMNS.copy()


def get_feature_categories() -> Dict[str, list]:
    """Get features grouped by category."""
    return {
        'config': CONFIG_FEATURES,
        'initial_traits': INITIAL_TRAITS,
        'final_traits': FINAL_TRAITS,
        'early_features': EARLY_FEATURE_COLUMNS,
        'engineered': ENGINEERED_FEATURES,
    }


if __name__ == "__main__":
    # Test
    print("Feature processing module test")
    print(f"Total features: {len(FEATURE_COLUMNS)}")
    print(f"  - Config: {len(CONFIG_FEATURES)}")
    print(f"  - Initial traits: {len(INITIAL_TRAITS)}")
    print(f"  - Final traits: {len(FINAL_TRAITS)}")
    print(f"  - Early features: {len(EARLY_FEATURE_COLUMNS)}")
    print(f"  - Engineered: {len(ENGINEERED_FEATURES)}")
