"""
Feature Engineering Module for Digital Life Surrogate Models

This module implements domain-informed feature engineering to improve
surrogate model accuracy for predicting final_population_size.

Features include:
- Trait interactions (nonlinear relationships)
- Nonlinear transforms (squares, safe logarithms)
- Evolutionary pressure metrics
- Crowding and competition predictors
"""

import numpy as np
import pandas as pd


def safe_log(x, epsilon=1e-9):
    """Safe logarithm that avoids log(0) by adding small epsilon."""
    return np.log(np.maximum(x, epsilon))


def add_engineered_features(df):
    """
    Add engineered features derived from domain logic.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with columns: seed, init_pop, timesteps, sigma_frac,
        R_init, D_init, MU_init, E_init, R_final, D_final, MU_final, E_final,
        final_population_size
    
    Returns
    -------
    pd.DataFrame
        Expanded dataframe with original columns + engineered features
    
    Features Added
    ---------------
    Trait Interactions (8 features):
        R_over_D: Reproduction to death rate ratio
        R_times_E: Reproduction-energy interaction
        E_over_D: Energy to death rate ratio
        R_times_D: Reproduction-death interaction
        R_times_MU: Reproduction-mutation interaction
        D_times_MU: Death-mutation interaction
        E_times_MU: Energy-mutation interaction
        R_times_sigma: Reproduction-mutation magnitude interaction
    
    Nonlinear Transforms (8 features):
        R_init_sq: Squared reproduction rate
        D_init_sq: Squared death rate
        MU_init_sq: Squared mutation rate
        E_init_sq: Squared energy level
        log_R: Safe logarithm of reproduction rate
        log_D: Safe logarithm of death rate
        log_MU: Safe logarithm of mutation rate
        log_E: Safe logarithm of energy level
    
    Evolutionary Pressure Metrics (4 features):
        expected_offspring: Total expected offspring over simulation
        expected_deaths: Total expected deaths over simulation
        mutation_load: Mutation pressure (mutation rate × expected offspring)
        energy_pressure: Energy constraint pressure
    
    Crowding & Competition Predictors (4 features):
        crowding_initial: Initial crowding pressure
        crowding_decay: Death-driven crowding pressure
        repro_efficiency: Reproduction efficiency (R × E)
        chaos_factor: Chaos factor (uncertainty from mutation)
    """
    
    # Start with a copy to avoid modifying input
    df = df.copy()
    
    # Extract key columns for feature engineering
    R_init = df['R_init']
    D_init = df['D_init']
    MU_init = df['MU_init']
    E_init = df['E_init']
    sigma_frac = df['sigma_frac']
    init_pop = df['init_pop']
    timesteps = df['timesteps']
    
    # =========================================================================
    # 1. TRAIT INTERACTIONS (8 features)
    # =========================================================================
    df['R_over_D'] = R_init / (D_init + 1e-9)  # Reproduction dominance
    df['R_times_E'] = R_init * E_init  # Favorable conditions multiplier
    df['E_over_D'] = E_init / (D_init + 1e-9)  # Energy buffer relative to death
    df['R_times_D'] = R_init * D_init  # Balance of growth/decay
    df['R_times_MU'] = R_init * MU_init  # Mutation pressure on growth
    df['D_times_MU'] = D_init * MU_init  # Mutation pressure on death
    df['E_times_MU'] = E_init * MU_init  # Energy vulnerability to mutation
    df['R_times_sigma'] = R_init * sigma_frac  # Growth variability
    
    # =========================================================================
    # 2. NONLINEAR TRANSFORMS (8 features)
    # =========================================================================
    df['R_init_sq'] = R_init ** 2  # Quadratic reproduction
    df['D_init_sq'] = D_init ** 2  # Quadratic death
    df['MU_init_sq'] = MU_init ** 2  # Quadratic mutation
    df['E_init_sq'] = E_init ** 2  # Quadratic energy
    df['log_R'] = safe_log(R_init)  # Log-scale reproduction
    df['log_D'] = safe_log(D_init)  # Log-scale death
    df['log_MU'] = safe_log(MU_init)  # Log-scale mutation
    df['log_E'] = safe_log(E_init)  # Log-scale energy
    
    # =========================================================================
    # 3. EVOLUTIONARY PRESSURE METRICS (4 features)
    # =========================================================================
    # Expected population dynamics over the simulation
    df['expected_offspring'] = R_init * timesteps  # Total reproduction opportunity
    df['expected_deaths'] = D_init * timesteps  # Total death opportunity
    df['mutation_load'] = MU_init * (R_init * timesteps)  # Genetic drift pressure
    df['energy_pressure'] = (R_init * timesteps) / (E_init + 1e-9)  # Stress from demand
    
    # =========================================================================
    # 4. CROWDING & COMPETITION PREDICTORS (4 features)
    # =========================================================================
    # Population pressure and ecological niches
    df['crowding_initial'] = init_pop * R_init  # Initial reproductive pressure
    df['crowding_decay'] = init_pop * D_init  # Population limitation via death
    df['repro_efficiency'] = R_init * E_init  # Quality of reproduction conditions
    df['chaos_factor'] = sigma_frac * MU_init * R_init  # Uncertainty multiplier
    
    # =========================================================================
    # Summary of engineered features
    # =========================================================================
    engineered_cols = [
        # Trait Interactions
        'R_over_D', 'R_times_E', 'E_over_D', 'R_times_D', 
        'R_times_MU', 'D_times_MU', 'E_times_MU', 'R_times_sigma',
        # Nonlinear Transforms
        'R_init_sq', 'D_init_sq', 'MU_init_sq', 'E_init_sq',
        'log_R', 'log_D', 'log_MU', 'log_E',
        # Evolutionary Pressure
        'expected_offspring', 'expected_deaths', 'mutation_load', 'energy_pressure',
        # Crowding & Competition
        'crowding_initial', 'crowding_decay', 'repro_efficiency', 'chaos_factor'
    ]
    
    # Verify all engineered features were created
    missing = [col for col in engineered_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Failed to create engineered features: {missing}")
    
    return df


def get_engineered_feature_names():
    """Return list of all engineered feature names."""
    return [
        # Trait Interactions (8)
        'R_over_D', 'R_times_E', 'E_over_D', 'R_times_D', 
        'R_times_MU', 'D_times_MU', 'E_times_MU', 'R_times_sigma',
        # Nonlinear Transforms (8)
        'R_init_sq', 'D_init_sq', 'MU_init_sq', 'E_init_sq',
        'log_R', 'log_D', 'log_MU', 'log_E',
        # Evolutionary Pressure (4)
        'expected_offspring', 'expected_deaths', 'mutation_load', 'energy_pressure',
        # Crowding & Competition (4)
        'crowding_initial', 'crowding_decay', 'repro_efficiency', 'chaos_factor'
    ]


def get_original_feature_names():
    """Return list of original (non-engineered) feature names."""
    return ['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init']


if __name__ == '__main__':
    # Test: Load dataset and apply feature engineering
    import os
    csv_path = os.path.join('data', 'final_50k', 'dataset_final_50000.csv')
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Original shape: {df.shape}")
        df_engineered = add_engineered_features(df)
        print(f"Engineered shape: {df_engineered.shape}")
        print(f"\nNew columns added: {len(get_engineered_feature_names())}")
        print(f"Original features: {get_original_feature_names()}")
        print(f"Engineered features: {get_engineered_feature_names()}")
        print(f"\nFirst row of engineered features:")
        for col in get_engineered_feature_names():
            print(f"  {col}: {df_engineered[col].iloc[0]:.4f}")
    else:
        print(f"Dataset not found at {csv_path}")
