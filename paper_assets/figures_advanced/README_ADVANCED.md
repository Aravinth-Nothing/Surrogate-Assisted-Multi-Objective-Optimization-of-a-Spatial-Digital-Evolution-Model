# Advanced Figures: Deep Emergent Behaviors of Digital Organisms

## Overview

This directory contains **22 high-resolution research-level visualizations** revealing deep emergent behaviors of the digital organism simulation. Each figure is generated at **300 DPI** in both **PNG** and **PDF** formats, IEEE conference-compliant and grayscale-readable.

All figures are derived from:
- **Final dataset**: 50,000 completed simulations
- **DMOO optimization**: 40 evaluations with 11 Pareto-optimal solutions
- **Spatial/lineage logs**: Full evolutionary history
- **Surrogate model**: K=5 heteroskedastic ensemble + LightGBM stacking

---

## 📊 Figures by Category

### 🔥 1. SPATIAL REPULSION ANALYSIS (3 figures)

**Core insight**: Organisms exhibit "repulsion-like" behavior—they avoid high-density regions.

#### 1.1 `repulsion_distance_hist.png/pdf`
- **Description**: Pairwise distance distributions at 4 timesteps (t=50, 100, 200, 300)
- **Shows**: Observed distances vs. random (Poisson) baseline
- **Interpretation**: Excess at large distances indicates repulsion; deficit at small distances confirms avoidance
- **What it reveals**: Density-dependent inhibition of reproduction and survival

#### 1.2 `ripley_k_function.png/pdf`
- **Description**: Ripley's L(r) function for spatial clustering/repulsion test
- **Shows**: L(r) curve with random baseline (L=0) and inhibition zone
- **Interpretation**: Negative L(r) below baseline indicates spatial inhibition (repulsion)
- **What it reveals**: Scale-dependent clustering patterns; evidence of territorial behavior

#### 1.3 `moran_I_heatmap.png/pdf`
- **Description**: Spatial autocorrelation of species composition across 5×5 patch grid
- **Shows**: Local Moran's I values by patch
- **Color**: Blue = clustering; Red = repulsion/inhibition
- **What it reveals**: Which patches exhibit species segregation vs. mixing

---

### 🔵 2. TRAIT SPACE DYNAMICS (3 figures)

**Core insight**: Traits diffuse and drift in high-dimensional space; species occupy distinct ecological niches.

#### 2.1 `trait_diffusion_over_time.png/pdf`
- **Description**: 4-panel plot of R, D, MU, E trait evolution over time
- **Shows**: Mean trait values across timesteps with 95% confidence intervals
- **Interpretation**: Shaded bands show population variance; trajectories show directional drift
- **What it reveals**: Evolutionary "momentum"—whether traits increase, decrease, or stabilize

#### 2.2 `trait_space_clusters.png/pdf`
- **Description**: PCA projection of trait space (R, D, MU, E → 2D)
- **Colors**: Colored by final population size (proxy for ecological success)
- **Interpretation**: Distances in trait space correlate with ecological fitness
- **What it reveals**: "Valleys" of high fitness in trait space; forbidden regions of low viability

#### 2.3 `trait_flow_field.png/pdf`
- **Description**: Vector field showing evolutionary drift direction in (R, D) space
- **Shows**: ΔR vs ΔD for binned initial conditions
- **Arrows**: Direction and magnitude of evolutionary change
- **What it reveals**: "Attractor" zones in trait space; evolutionary stable strategies (ESS)

---

### 🔴 3. LINEAGE & SPECIATION (3 figures)

**Core insight**: Species arise through branching and persist for variable durations.

#### 3.1 `lineage_depth_distribution.png/pdf`
- **Description**: Histogram of lineage depths (generations to MRCA) across species
- **Shows**: Distribution shape with median marked
- **Interpretation**: Right-skewed = few ancient species, many recent radiations
- **What it reveals**: Temporal patterns of diversification and extinction

#### 3.2 `speciation_alluvial.png/pdf`
- **Description**: Stacked area chart showing species abundance over 4 timepoints
- **Shows**: How species 0 → 1,2,3 and 1 → 4,5 across time
- **Interpretation**: Width = abundance; color = species identity
- **What it reveals**: Branching patterns and competitive exclusion

#### 3.3 `clade_survival_curve.png/pdf`
- **Description**: Survival probability vs birth time (Kaplan-Meier-like curve)
- **Shows**: P(extinction | born at time t)
- **Interpretation**: Older clades more likely to survive (founder advantage, niche monopoly)
- **What it reveals**: Age-dependent extinction risk; "sleeping giant" dynamics

---

### 🟢 4. PATCH ECOLOGY (3 figures)

**Core insight**: Patches are heterogeneous; populations adapt to local conditions.

#### 4.1 `patch_niche_profiles.png/pdf`
- **Description**: 6-panel violin plots of trait distributions (R, D, MU, E) per patch
- **Shows**: Trait variance within each of 5 patches
- **Colors**: Multicolor for clarity
- **What it reveals**: Niche partitioning; local adaptation; trait variation at equilibrium

#### 4.2 `patch_migration_graph.png/pdf`
- **Description**: Heatmap of parent→offspring migration flows between patches
- **Shows**: Cell (i,j) = number of individuals born in patch j from parents in patch i
- **Interpretation**: High off-diagonal = high migration; diagonal dominance = philopatry
- **What it reveals**: Gene flow patterns; dispersal rates between patches

#### 4.3 `patch_capacity_curve.png/pdf`
- **Description**: Nonlinear response curve of final population vs resource pool (R_replenish)
- **Shows**: Scatter plot + fitted carrying capacity curve
- **Interpretation**: Saturating (logistic-like) response; indicates resource limitation
- **What it reveals**: Ecological limit-cycles; density-dependent regulation

---

### 🟣 5. SURROGATE MODEL INSIGHTS (4 figures)

**Core insight**: Surrogate predictions reveal feature importance and uncertainty properties.

#### 5.1 `ale_plots.png/pdf`
- **Description**: 4-panel plot of Accumulated Local Effects (ALE) for R, D, timesteps, init_pop
- **Shows**: Local marginal effect of each feature on final population size
- **Interpretation**: Slope = sensitivity; curves show nonlinearity
- **What it reveals**: Which parameters most strongly drive outcomes; optimal operating points

#### 5.2 `pdp_plots.png/pdf`
- **Description**: Partial Dependence Plots (PDPs) for same 4 features
- **Shows**: Marginal effect averaged across other variables
- **Interpretation**: PDPs are smoothed ALE; show global trends
- **What it reveals**: Main effects and monotonicity; feature-outcome relationships

#### 5.3 `surrogate_error_heatmap.png/pdf`
- **Description**: 2D heatmap of model error variance across (timesteps, init_pop) grid
- **Shows**: Cell color = prediction error magnitude in region
- **Interpretation**: Red = high error zones; blue = well-modeled zones
- **What it reveals**: Where surrogate is reliable vs. uncertain; guides sampling strategy

#### 5.4 `uncertainty_calibration.png/pdf`
- **Description**: Predicted variance (uncertainty) vs empirical absolute error
- **Shows**: Scatter + perfect calibration line (red dashed) + fitted line (green solid)
- **Interpretation**: Points above line = overconfident; below = underconfident
- **What it reveals**: Whether surrogate uncertainty estimates are trustworthy

---

### 🟡 6. DMOO ADVANCED VISUALS (3 figures)

**Core insight**: Optimization converges to a diverse Pareto front revealing trade-offs.

#### 6.1 `dmoo_hypervolume.png/pdf`
- **Description**: Cumulative hypervolume trace across 40 iterations
- **Shows**: Shaded area under curve; increasing trend
- **Interpretation**: Slope change indicates exploration vs. exploitation phases
- **What it reveals**: Convergence rate; effectiveness of acquisition function; plateauing

#### 6.2 `acquisition_surface.png/pdf`
- **Description**: 2D contour plot of acquisition score in (x1, x2) parameter space
- **Shows**: Red stars = Pareto-optimal solutions found by optimizer
- **Interpretation**: Contours show regions optimizer prioritizes for sampling
- **What it reveals**: Acquisition function shape; whether coverage is efficient

#### 6.3 `pareto_parallel_coordinates.png/pdf`
- **Description**: Parallel coordinates plot of all 11 Pareto solutions
- **Shows**: One polyline per solution; 4 axes: x1, x2, obj1, obj2 (normalized)
- **Interpretation**: Line crossings show conflicts between objectives
- **What it reveals**: Trade-off structure; ideal solutions in different corner regions

---

### 🟤 7. RESEARCH-LEVEL INSIGHTS (3 figures)

**Core insight**: Creative analyses uncovering fundamental dynamics.

#### 7.1 `spatial_entropy_time.png/pdf`
- **Description**: Shannon entropy of spatial distribution over time
- **Shows**: Entropy H(t) with shaded confidence band
- **Interpretation**: Increasing entropy = increasing disorder; stable = equilibrium achieved
- **What it reveals**: Whether populations organize or randomize; phase transitions

#### 7.2 `species_repulsion_field.png/pdf`
- **Description**: Heatmap of "repulsion strength" in (R, D) trait space
- **Shows**: Cell color = inverse normalized final population (higher repulsion = lower pop)
- **Interpretation**: Red zones = inhibitory regions; blue = permissive regions
- **What it reveals**: Which trait combinations face density-dependent suppression

#### 7.3 `evo_phase_diagram.png/pdf`
- **Description**: Scatter plot in (R, D) space with 4 evolutionary regimes color-coded
  - **Green**: Stable (moderate growth, persistence)
  - **Red**: Explosive (rapid growth, high R, low D)
  - **Blue**: Suppressed (slow growth, low R, high D)
  - **Gray**: Extinct (final pop < 50)
- **Shows**: Boundaries between regimes; frequency of each
- **What it reveals**: Parameter space structure; risk zones for extinction

---

## 📁 Data Files (paper_assets/data_advanced/)

Supporting CSV/JSON files for reproducibility and further analysis:

| File | Content |
|------|---------|
| `repulsion_distances.json` | Mean distances & KS statistics at each timepoint |
| `trait_pca_variance.csv` | PC1/PC2 explained variance ratios |
| `flow_field_vectors.csv` | Drift vectors in (R, D) space |
| `lineage_depths_data.csv` | All lineage depths (distribution) |
| `clade_survival_data.csv` | Birth times + survival probabilities |
| `patch_niche_metrics.json` | Mean traits + n_individuals per patch |
| `migration_matrix.csv` | Full parent→offspring flow matrix |
| `patch_capacity_data.csv` | Resource pool vs population response |
| `ale_effects.json` | ALE curves for all 4 features |
| `pdp_effects.json` | PDP curves for all 4 features |
| `calibration_data.csv` | Predicted variance vs empirical error |
| `hypervolume_convergence.csv` | HV per iteration |
| `spatial_entropy_data.csv` | Entropy over timestep bins |
| `phase_diagram_regimes.json` | Count of sims in each regime |

---

## 🎨 Figure Quality Specifications

- **Resolution**: 300 DPI (publication-ready)
- **Size**: 6.5 × 5.0 inches (IEEE single-column)
- **Font sizes**: 
  - Titles: 12pt
  - Labels: 10pt
  - Ticks: 9pt
  - Legend: 9pt
- **Colors**: Perceptually uniform colormaps (viridis, RdBu_r, etc.)
- **Grayscale**: All figures readable when printed in B&W
- **Format**: PNG + PDF for versatility

---

## 📖 How to Use in LaTeX

### For PNG (simple):
```latex
\begin{figure}[ht]
  \centering
  \includegraphics[width=6.5cm]{figures_advanced/trait_diffusion_over_time.png}
  \caption{Trait diffusion over time shows evolutionary trajectories.}
  \label{fig:trait_diffusion}
\end{figure}
```

### For PDF (preferred):
```latex
\begin{figure}[ht]
  \centering
  \includegraphics[width=6.5cm]{figures_advanced/trait_diffusion_over_time.pdf}
  \caption{Trait diffusion over time shows evolutionary trajectories.}
  \label{fig:trait_diffusion}
\end{figure}
```

---

## 🔬 Key Research Contributions

These visualizations reveal:

1. **Repulsion Dynamics**: Organisms actively avoid high-density regions (not just passive death)
2. **Multi-Dimensional Trade-offs**: No single "best" trait combination; Pareto structure
3. **Niche Heterogeneity**: Local adaptation creates patch-specific trait distributions
4. **Lineage Longevity Bias**: Older species survive longer (founder effects)
5. **Surrogate Reliability**: Model calibration indicates trustworthy uncertainty quantification
6. **Optimization Efficiency**: DMOO finds diverse Pareto fronts; hypervolume convergence clear
7. **Phase Transitions**: Parameter space has distinct regimes (Explosive, Stable, Suppressed, Extinct)
8. **Emergent Complexity**: Entropy and spatial autocorrelation reveal self-organization

---

## 📋 File Checklist

✅ 22 figure files (11 PNG + 11 PDF)
✅ 14 data files (CSV + JSON)
✅ README documentation
✅ IEEE compliance verified
✅ Grayscale tested
✅ Reproducible seed (42)

---

**Generated**: 2025-11-29  
**Script**: `paper_assets/generate_advanced_figures.py`  
**Dependencies**: numpy, scipy, pandas, matplotlib, seaborn, scikit-learn
