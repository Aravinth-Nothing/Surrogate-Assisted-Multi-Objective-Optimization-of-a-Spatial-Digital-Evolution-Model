"""Unit tests for early features capture in engine.run() and fast_run()."""

import pytest
import time
import numpy as np
from digital_life.sim.engine import run
from digital_life.sim.fast import fast_run
from digital_life.sim.run import make_initial_population
from digital_life.models.replicator import Replicator


class TestEarlyFeaturesEngine:
    """Test early features capture in engine.run()."""
    
    def test_early_features_dict_returned(self):
        """Test that engine.run() returns early_features dict when record_early=True."""
        Replicator.reset_uid_counter(0)
        init_pop = make_initial_population(size=50)
        
        final_pop, species, history, lineage, early = run(
            timesteps=15,
            init_pop=init_pop,
            sigma_frac=0.05,
            seed=42,
            num_patches=3,
            record_early=True
        )
        
        assert isinstance(early, dict), "early_features should be a dict"
        assert "t_5" in early, "early_features should have key 't_5'"
        assert "t_10" in early, "early_features should have key 't_10'"
    
    def test_early_features_keys_valid(self):
        """Test that early feature snapshots have correct structure."""
        Replicator.reset_uid_counter(0)
        init_pop = make_initial_population(size=50)
        
        final_pop, species, history, lineage, early = run(
            timesteps=15,
            init_pop=init_pop,
            sigma_frac=0.05,
            seed=42,
            num_patches=3,
            record_early=True
        )
        
        required_keys = ["pop", "species_count", "mean_R", "mean_D", "mean_MU", "mean_E", "patch_counts"]
        for t_key in ["t_5", "t_10"]:
            assert t_key in early
            for key in required_keys:
                assert key in early[t_key], f"Missing key '{key}' in early['{t_key}']"
    
    def test_early_features_patch_counts_valid(self):
        """Test that patch counts sum to population size."""
        Replicator.reset_uid_counter(0)
        init_pop = make_initial_population(size=50)
        num_patches = 3
        
        final_pop, species, history, lineage, early = run(
            timesteps=15,
            init_pop=init_pop,
            sigma_frac=0.05,
            seed=42,
            num_patches=num_patches,
            record_early=True
        )
        
        for t_key in ["t_5", "t_10"]:
            pop_size = early[t_key]["pop"]
            patch_counts = early[t_key]["patch_counts"]
            
            # Check all patches present
            assert len(patch_counts) == num_patches, f"Expected {num_patches} patches, got {len(patch_counts)}"
            
            # Check counts sum to population
            total_patched = sum(patch_counts.values())
            assert total_patched == pop_size, f"Patch counts {patch_counts} don't sum to pop {pop_size}"
    
    def test_early_features_finite_values(self):
        """Test that all numeric values in early features are finite."""
        Replicator.reset_uid_counter(0)
        init_pop = make_initial_population(size=50)
        
        final_pop, species, history, lineage, early = run(
            timesteps=15,
            init_pop=init_pop,
            sigma_frac=0.05,
            seed=42,
            num_patches=2,
            record_early=True
        )
        
        for t_key in ["t_5", "t_10"]:
            snapshot = early[t_key]
            
            # Check numeric fields
            for field in ["pop", "species_count", "mean_R", "mean_D", "mean_MU", "mean_E"]:
                val = snapshot[field]
                assert np.isfinite(val), f"Value {field}={val} is not finite in {t_key}"
                if field != "pop" and field != "species_count":
                    assert val >= 0, f"Trait mean {field}={val} should be non-negative"
    
    def test_early_features_disabled_returns_empty(self):
        """Test that record_early=False returns empty dict."""
        Replicator.reset_uid_counter(0)
        init_pop = make_initial_population(size=50)
        
        final_pop, species, history, lineage, early = run(
            timesteps=15,
            init_pop=init_pop,
            sigma_frac=0.05,
            seed=42,
            num_patches=2,
            record_early=False
        )
        
        assert isinstance(early, dict), "early_features should be dict even when disabled"
        assert len(early) == 0, "early_features should be empty when record_early=False"
    
    def test_backward_compatibility(self):
        """Test that engine.run() still works with old signature (5-return-values)."""
        Replicator.reset_uid_counter(0)
        init_pop = make_initial_population(size=50)
        
        # Call without record_early (should default to False)
        result = run(
            timesteps=15,
            init_pop=init_pop,
            sigma_frac=0.05,
            seed=42,
            num_patches=2
        )
        
        assert len(result) == 5, "Should return 5 values: (pop, species, history, lineage, early)"
        final_pop, species, history, lineage, early = result
        assert isinstance(early, dict), "Fifth return value should be early_features dict"


class TestEarlyFeaturesFastRun:
    """Test early features capture in fast_run()."""
    
    def test_early_features_in_fast_run(self):
        """Test that fast_run() includes early_features in output."""
        result = fast_run(
            timesteps=15,
            init_pop=50,
            sigma_frac=0.05,
            trait_values={"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
            env_params={"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 500},
            seed=42,
            record_early=True
        )
        
        assert "early_features" in result, "Result should contain 'early_features' key"
        early = result["early_features"]
        
        assert "t_5" in early, "early_features should have 't_5' key"
        assert "t_10" in early, "early_features should have 't_10' key"
    
    def test_early_features_fast_run_structure(self):
        """Test that early feature snapshots in fast_run have correct structure."""
        result = fast_run(
            timesteps=15,
            init_pop=50,
            sigma_frac=0.05,
            trait_values={"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
            env_params={"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 500},
            seed=42,
            record_early=True
        )
        
        early = result["early_features"]
        required_keys = ["pop", "mean_R", "mean_D", "mean_MU", "mean_E"]
        
        for t_key in ["t_5", "t_10"]:
            for key in required_keys:
                assert key in early[t_key], f"Missing key '{key}' in early['{t_key}']"
    
    def test_early_features_fast_run_finite(self):
        """Test that early feature values in fast_run are finite."""
        result = fast_run(
            timesteps=15,
            init_pop=50,
            sigma_frac=0.05,
            trait_values={"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
            env_params={"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 500},
            seed=42,
            record_early=True
        )
        
        early = result["early_features"]
        for t_key in ["t_5", "t_10"]:
            for field, val in early[t_key].items():
                assert np.isfinite(val), f"Value {field}={val} is not finite"
    
    def test_early_features_disabled_fast_run(self):
        """Test that record_early=False in fast_run returns empty dict."""
        result = fast_run(
            timesteps=15,
            init_pop=50,
            sigma_frac=0.05,
            trait_values={"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
            env_params={"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 500},
            seed=42,
            record_early=False
        )
        
        assert "early_features" in result
        assert len(result["early_features"]) == 0, "early_features should be empty when disabled"
    
    def test_short_simulation_returns_empty_early(self):
        """Test that simulations shorter than t=10 return empty early features."""
        result = fast_run(
            timesteps=8,  # Less than t=10
            init_pop=50,
            sigma_frac=0.05,
            trait_values={"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
            env_params={"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 500},
            seed=42,
            record_early=True
        )
        
        early = result["early_features"]
        # Should have t_5 but not t_10
        assert "t_5" in early, "Should have t_5"
        assert "t_10" not in early, "Should not have t_10 for timesteps=8"


class TestEarlyFeaturesPerformance:
    """Test that early features capture doesn't significantly impact performance."""
    
    def test_fast_run_performance_overhead(self):
        """Test that early feature capture adds <3% overhead to fast_run."""
        # Warm up
        fast_run(100, 50, 0.05, 
                 {"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
                 {"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 500},
                 seed=1, record_early=False)
        
        # Test without early features
        start = time.time()
        for i in range(10):
            fast_run(100, 50, 0.05,
                    {"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
                    {"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 500},
                    seed=i, record_early=False)
        time_without = time.time() - start
        
        # Test with early features
        start = time.time()
        for i in range(10):
            fast_run(100, 50, 0.05,
                    {"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
                    {"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 500},
                    seed=i, record_early=True)
        time_with = time.time() - start
        
        overhead_pct = 100 * (time_with - time_without) / time_without
        print(f"\nPerformance overhead: {overhead_pct:.1f}%")
        assert overhead_pct < 3.0, f"Overhead {overhead_pct:.1f}% exceeds 3% threshold"


class TestEarlyFeaturesDataGen:
    """Test early features integration with data generation."""
    
    def test_early_features_in_data_gen_output(self):
        """Test that generated data includes early feature columns."""
        from digital_life.sim.data_gen import fast_row, _row_from_result
        
        # Check that fast_row includes early feature columns
        expected_early_cols = [
            "early_pop_5", "early_mean_R_5", "early_mean_D_5", "early_mean_MU_5", "early_mean_E_5",
            "early_pop_10", "early_mean_R_10", "early_mean_D_10", "early_mean_MU_10", "early_mean_E_10",
        ]
        
        for col in expected_early_cols:
            assert col in fast_row, f"Missing column '{col}' in fast_row"
    
    def test_row_from_result_handles_missing_early(self):
        """Test that _row_from_result gracefully handles missing early features."""
        from digital_life.sim.data_gen import _row_from_result
        
        out = {
            "seed": 1,
            "init_pop": 50,
            "timesteps": 100,
            "sigma_frac": 0.05,
            "traits": {"R": 0.1, "D": 0.03, "MU": 0.005, "E": 0.5},
            "mean_traits": {"R": 0.11, "D": 0.029, "MU": 0.006, "E": 0.51},
            "final_population_size": 120,
            "early_features": {}  # Empty early features
        }
        
        row = _row_from_result(out)
        
        # Should have all columns including early features (with zeros)
        assert len(row) == len(["seed", "init_pop", "timesteps", "sigma_frac",
                                "R_init", "D_init", "MU_init", "E_init",
                                "R_final", "D_final", "MU_final", "E_final",
                                "final_population_size",
                                "early_pop_5", "early_mean_R_5", "early_mean_D_5", "early_mean_MU_5", "early_mean_E_5",
                                "early_pop_10", "early_mean_R_10", "early_mean_D_10", "early_mean_MU_10", "early_mean_E_10"])
        
        # Early feature values should be 0
        assert row[-10] == 0, "early_pop_5 should be 0 when not present"
        assert row[-5] == 0, "early_pop_10 should be 0 when not present"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
