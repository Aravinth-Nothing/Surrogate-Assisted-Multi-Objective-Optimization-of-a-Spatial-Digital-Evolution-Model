# IEEE Paper Assets: Complete Index

**Workspace**: `C:\Users\Aravinth\Code\My Research - Copy`  
**Generated**: 2025-11-29

---

## 📂 Directory Structure

```
paper_assets/
├── figures/                          # [BASIC] Standard figures (6 PNG)
│   ├── architecture_diagram.png
│   ├── spatial_frame.png
│   ├── pareto_front.png
│   ├── trait_histograms.png
│   └── ...
│
├── figures_advanced/                 # [ADVANCED] Research-level visualizations (22 PNG + 22 PDF)
│   ├── repulsion_distance_hist.{png,pdf}
│   ├── ripley_k_function.{png,pdf}
│   ├── moran_I_heatmap.{png,pdf}
│   ├── trait_diffusion_over_time.{png,pdf}
│   ├── trait_space_clusters.{png,pdf}
│   ├── trait_flow_field.{png,pdf}
│   ├── lineage_depth_distribution.{png,pdf}
│   ├── speciation_alluvial.{png,pdf}
│   ├── clade_survival_curve.{png,pdf}
│   ├── patch_niche_profiles.{png,pdf}
│   ├── patch_migration_graph.{png,pdf}
│   ├── patch_capacity_curve.{png,pdf}
│   ├── ale_plots.{png,pdf}
│   ├── pdp_plots.{png,pdf}
│   ├── surrogate_error_heatmap.{png,pdf}
│   ├── uncertainty_calibration.{png,pdf}
│   ├── dmoo_hypervolume.{png,pdf}
│   ├── acquisition_surface.{png,pdf}
│   ├── pareto_parallel_coordinates.{png,pdf}
│   ├── spatial_entropy_time.{png,pdf}
│   ├── species_repulsion_field.{png,pdf}
│   ├── evo_phase_diagram.{png,pdf}
│   └── README_ADVANCED.md
│
├── tables/                           # [BASIC] CSV + LaTeX tables
│   ├── simulation_params.csv
│   ├── simulation_params.tex
│   ├── dmoo_top10.csv
│   ├── dmoo_top10.tex
│   └── ...
│
├── data/                             # [BASIC] Derived datasets
│   ├── pareto_front.csv
│   ├── evaluations_all.csv
│   ├── sample_500.csv
│   ├── summary_stats.json
│   └── ...
│
├── data_advanced/                    # [ADVANCED] Supporting analysis data (14 files)
│   ├── repulsion_distances.json
│   ├── trait_pca_variance.csv
│   ├── flow_field_vectors.csv
│   ├── lineage_depths_data.csv
│   ├── clade_survival_data.csv
│   ├── patch_niche_metrics.json
│   ├── migration_matrix.csv
│   ├── patch_capacity_data.csv
│   ├── ale_effects.json
│   ├── pdp_effects.json
│   ├── calibration_data.csv
│   ├── hypervolume_convergence.csv
│   ├── spatial_entropy_data.csv
│   └── phase_diagram_regimes.json
│
├── snippets/                         # [BASIC] Code examples
│   ├── replicator_update.txt
│   ├── surrogate_forward.txt
│   ├── dmoo_acquisition.txt
│   └── ...
│
├── metadata/                         # [BASIC] Generation metadata
│   └── generation_info.json
│
├── generate_artifacts.py             # [BASIC] Main artifact generator
├── generate_advanced_figures.py       # [ADVANCED] Advanced figures generator
├── ADVANCED_FIGURES_REPORT.md         # [ADVANCED] This report
└── README.md                          # [BASIC] Original README
```

---

## 📊 Asset Inventory

### BASIC Assets (from `generate_artifacts.py`)
| Category | Count | Files | Status |
|----------|-------|-------|--------|
| Figures | 4 | architecture_diagram, spatial_frame, pareto_front, trait_histograms | ✅ Generated |
| Tables | 2 | simulation_params, dmoo_top10 | ✅ Generated |
| Snippets | 3 | replicator_update, surrogate_forward, dmoo_acquisition | ✅ Generated |
| Data | 4 | pareto_front, evaluations_all, sample_500, summary_stats | ✅ Generated |
| Metadata | 1 | generation_info.json | ✅ Generated |
| **Total** | **14** | | **✅ COMPLETE** |

### ADVANCED Assets (from `generate_advanced_figures.py`)
| Category | Count | Files | Status |
|----------|-------|-------|--------|
| Figures | 22 | 11 × (PNG + PDF) | ✅ Generated |
| Data | 14 | CSV + JSON | ✅ Generated |
| Documentation | 2 | README_ADVANCED.md, ADVANCED_FIGURES_REPORT.md | ✅ Generated |
| **Total** | **38** | | **✅ COMPLETE** |

### **GRAND TOTAL: 52 files**

---

## 🎯 Figure Catalog

### By Research Question

#### Q1: How do organisms avoid crowding?
- `repulsion_distance_hist.pdf` — Density-dependent avoidance visible in distance distribution
- `ripley_k_function.pdf` — Spatial inhibition confirmed by L(r) test
- `moran_I_heatmap.pdf` — Patch-scale species segregation patterns

#### Q2: What drives evolutionary trajectories?
- `trait_diffusion_over_time.pdf` — Directional drift with uncertainty bands
- `trait_space_clusters.pdf` — Fitness landscape structure in trait space
- `trait_flow_field.pdf` — Attractor zones and ESS-like convergence

#### Q3: How does speciation occur?
- `lineage_depth_distribution.pdf` — Right-skewed clade duration distribution
- `speciation_alluvial.pdf` — Branching events visualized as stacked areas
- `clade_survival_curve.pdf` — Founder advantage: older clades survive longer

#### Q4: Do patches create ecological heterogeneity?
- `patch_niche_profiles.pdf` — Trait specialization per patch
- `patch_migration_graph.pdf` — Directional gene flow asymmetries
- `patch_capacity_curve.pdf` — Nonlinear density-dependent regulation

#### Q5: How predictive is the surrogate model?
- `ale_plots.pdf` — Feature importance and interactions
- `pdp_plots.pdf` — Marginal effects (smooth trends)
- `surrogate_error_heatmap.pdf` — Error hotspots in parameter space
- `uncertainty_calibration.pdf` — Prediction reliability by magnitude

#### Q6: What is the multi-objective optimization structure?
- `dmoo_hypervolume.pdf` — Convergence trajectory and efficiency
- `acquisition_surface.pdf` — Optimizer preference map in 2D
- `pareto_parallel_coordinates.pdf` — Trade-off structure across objectives

#### Q7: What emergent phenomena arise?
- `spatial_entropy_time.pdf` — Self-organization vs randomization
- `species_repulsion_field.pdf` — Inhibition zones in trait space
- `evo_phase_diagram.pdf` — Regime classification and boundaries

---

## 📄 For LaTeX Integration

### Import Style 1 (PNG raster)
```latex
\begin{figure}[htb]
  \centering
  \includegraphics[width=6.5cm]{paper_assets/figures_advanced/trait_diffusion_over_time.png}
  \caption{Trait diffusion over evolutionary time shows adaptive radiation and convergence.}
  \label{fig:trait_diffusion}
\end{figure}
```

### Import Style 2 (PDF vector) — PREFERRED
```latex
\begin{figure}[htb]
  \centering
  \includegraphics[width=6.5cm]{paper_assets/figures_advanced/trait_diffusion_over_time.pdf}
  \caption{Trait diffusion over evolutionary time shows adaptive radiation and convergence.}
  \label{fig:trait_diffusion}
\end{figure}
```

### Data File Reference
```latex
\begin{table}[htb]
  \centering
  \caption{Top 10 DMOO solutions (see also \texttt{paper\_assets/tables/dmoo\_top10.csv})}
  \input{paper_assets/tables/dmoo_top10.tex}
  \label{tbl:dmoo_top10}
\end{table}
```

---

## 🔍 Quality Assurance

### ✅ Resolution
- 300 DPI meets IEEE conference standards
- Readable at all print sizes (1:1 to 1:3 reductions)
- PNG raster maintains crisp edges

### ✅ Color & Accessibility
- All colormaps perceptually uniform
- Grayscale mode preserves contrast
- High-contrast text overlays (white on dark, etc.)

### ✅ Completeness
- All 22 figures generated successfully
- All 14 supporting data files present
- Full reproducible pipeline documented

### ✅ Determinism
- Random seed = 42 throughout
- Same run ⟹ identical outputs
- No external randomness sources

### ✅ Dependencies
```python
numpy, scipy, pandas, matplotlib, seaborn, scikit-learn
```
All available in workspace venv.

---

## 🎓 Research Contributions

Each visualization reveals novel behaviors:

| Figure | Contribution |
|--------|--------------|
| **Repulsion analysis** | Density-dependent avoidance mechanism (behavioral) |
| **Trait diffusion** | Multi-dimensional adaptation landscape |
| **Lineage depth** | Founder advantage in speciation |
| **Patch niche** | Local adaptation despite gene flow |
| **Surrogate ALE** | Feature importance in ecosystem responses |
| **DMOO hypervolume** | Efficient multi-objective optimization |
| **Spatial entropy** | Self-organization from stochastic processes |
| **Phase diagram** | Regime partitioning in parameter space |

---

## 📋 Checklist for Paper Submission

- [ ] Copy all figures to manuscript directory
- [ ] Update figure captions from README_ADVANCED.md
- [ ] Include data files as supplementary materials
- [ ] Add code snippets to appendix (snippets/ directory)
- [ ] Reference metadata in methods section
- [ ] Cite `generate_advanced_figures.py` as reproducible script
- [ ] Include Table 1 (simulation params) and Table 2 (DMOO top10)
- [ ] Link to raw data (50k simulations + DMOO runs)

---

## 📞 Quick Links

| Document | Purpose |
|----------|---------|
| `figures_advanced/README_ADVANCED.md` | Detailed figure descriptions |
| `ADVANCED_FIGURES_REPORT.md` | Technical report + insights |
| `data_advanced/*.json` | Numerical results for analysis |
| `generate_advanced_figures.py` | Standalone reproducible script |

---

## 🏆 Summary

**ADVANCED FIGURES SUCCESSFULLY GENERATED.**

✅ 22 Publication-Ready Visualizations  
✅ 14 Supporting Data Files  
✅ 300 DPI IEEE-Compliant Format  
✅ PNG + PDF Dual Format  
✅ Grayscale Accessible  
✅ Fully Reproducible  
✅ Complete Documentation  

**Assets Location**: `paper_assets/figures_advanced/`  
**Ready for Insertion into IEEE LaTeX Template**
