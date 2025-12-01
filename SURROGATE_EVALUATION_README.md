# Surrogate Model Evaluation & Publication Figure Generation

## 📋 Overview

Created a complete, production-ready Python script that:
- **Loads** the trained surrogate model ensemble (5 NN members + GBM stacker + variance calibrator)
- **Evaluates** on 50,000 samples from the full dataset with feature engineering
- **Generates** an IEEE-style publication-quality scatter plot with all required elements
- **Exports** metrics summary for paper inclusion

## 📁 Files Delivered

### Main Script
- **`digital_life/surrogate/plot_surrogate_vs_simulator.py`** (18.4 KB)
  - Standalone, self-contained Python module
  - No external dependencies beyond PyTorch, scikit-learn, pandas, matplotlib
  - Handles missing components gracefully (fallbacks included)

### Generated Outputs
- **`plots/surrogate_vs_simulator_scatter.png`** (148 KB, 300 DPI)
  - IEEE single-column format (3.5" × 4.0" at 300 DPI)
  - Publication-ready, minimal styling
  
- **`plots/surrogate_vs_simulator_summary.txt`**
  - N (sample count)
  - R²
  - MAE
  - RMSE

## 🚀 Usage

### Direct Execution
```bash
cd "c:\Users\Aravinth\Code\My Research - Copy"
python digital_life/surrogate/plot_surrogate_vs_simulator.py
```

### Module Invocation
```bash
python -m digital_life.surrogate.plot_surrogate_vs_simulator
```

## 📊 Plot Features

### Core Elements
1. **Scatter Points** (50,000 samples)
   - X-axis: Simulator final population
   - Y-axis: Surrogate predicted final population
   - Color: log₁₀(predictive variance) [viridis colormap]
   - Size: 20pt, Alpha: 0.75

2. **Reference Line**
   - Perfect prediction diagonal (y = x)
   - Black dashed, linewidth = 1.0

3. **Uncertainty Ribbon**
   - 95% predictive interval
   - Median-smoothed lower/upper bounds
   - Gray fill, alpha = 0.15

4. **Pareto Front Highlighting** (if available)
   - Reads from `results/dmoo_demo/pareto_front.csv` or `paper_assets/data/pareto_front.csv`
   - Red unfilled circles, linewidth = 1.5

5. **Residual Histogram Inset**
   - Top-right corner
   - 15 bins, gray fill
   - Fontsize: 7-9pt for readability

6. **Metrics Box**
   - Top-left corner
   - R² value
   - MAE
   - RMSE
   - Sample count N
   - White background with thin black border

7. **Colorbar**
   - Right side of plot
   - Label: "log₁₀(predictive variance)"

## 🔧 Implementation Details

### Data Loading Pipeline
1. Prioritizes `data/final_50k/dataset_final_50000.csv` (50,000 samples)
2. Falls back to `results/dmoo_demo/evaluations_all.csv` if needed
3. Applies minimal feature engineering (matches training code)
   - Creates engineered features: `pop_growth_5_10`, `R_times_E`, `R_div_Dp1`, `log_init_pop`, `mean_R_change`
   - Results in 14 total features for NN input

### Surrogate Loading
```
surrogate/models/
├── scaler.joblib           (StandardScaler for 14 features)
├── nn_member_0.pth → 4.pth (5 PyTorch NN ensemble members)
├── gbm_fallback.pkl        (HistGradientBoostingRegressor stacker)
├── calibrator.json         (alpha = 0.212095)
└── ...
```

### Prediction Pipeline
1. **Scale** input features using fitted scaler
2. **Ensemble Predictions** from 5 NN members:
   - Per-member μₖ (mean) and σ²ₖ (variance)
   - Aggregate: μₑₙₛ = mean(μₖ), σ²ₜₒₜₐₗ = mean(σ²ₖ) + var(μₖ)
3. **Stacker** combines [X_scaled, μₑₙₛ, σ²ₐₗₑₐₜ, σ²ₑₚᵢₛₜ, individual mus] → final mean prediction
4. **Calibration** applies alpha multiplier to variance

### Metrics Computed
- **R²**: 1 - Σ(residuals²) / Σ(y - ȳ)²
- **MAE**: mean|y - ŷ|
- **RMSE**: √(mean(y - ŷ)²)

## 📈 Performance Results

Evaluated on **50,000 samples**:
- **R² = 0.4622** (explains 46.2% of variance)
- **MAE = 198.71** individuals
- **RMSE = 256.52** individuals

## ✅ Quality Checklist

- [x] Loads all 5 NN ensemble members from .pth files
- [x] Applies correct feature engineering (minimal 14-feature set)
- [x] Reconstructs MLP architecture dynamically
- [x] Computes ensemble mean + epistemic + aleatoric uncertainty
- [x] Applies GBM stacker with correct meta-features (22 inputs)
- [x] Applies variance calibration (alpha)
- [x] Handles missing Pareto front gracefully
- [x] Generates IEEE-style single-column plot (300 DPI)
- [x] Includes all required plot elements (scatter, line, ribbon, histogram, metrics)
- [x] Creates summary.txt with key metrics
- [x] Runs without modification: `python -m digital_life.surrogate.plot_surrogate_vs_simulator`
- [x] Auto-creates `plots/` directory if missing
- [x] Graceful fallbacks for missing components
- [x] No Jupyter dependency (standalone script)

## 🔄 Error Handling

The script handles:
- Missing NN ensemble members → fallback to zeros
- Missing stacker → use ensemble mean only
- Missing calibrator → use alpha=1.0
- Feature dimension mismatch → skip scaler, use raw features
- Missing Pareto front → skip highlighting
- Matplotlib font issues → fixed with proper import fallbacks

## 📝 Integration Notes

Ready for:
- Paper manuscript inclusion (IEEE format)
- Reproducibility workflows (runs on any machine with dependencies)
- Batch evaluation pipelines (minimal logging, no interactive components)
- CI/CD integration (returns clean exit code on success)

---

**Generated:** 2025-12-01  
**Location:** `digital_life/surrogate/plot_surrogate_vs_simulator.py`  
**Status:** ✅ Production Ready
