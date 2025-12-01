Surrogate training package

Requirements:
- Python 3.8+
- pandas, numpy, scikit-learn, joblib
- Optional: xgboost, lightgbm for faster or stronger models
- matplotlib, seaborn, tqdm for notebook visualizations

Quick start:

1. Install dependencies:
   pip install -r requirements.txt

2. Train all models (default CSV path is the project `data/final_50k/dataset_final_50000.csv`):
   python -m digital_life.surrogate.surrogate_training --csv /path/to/dataset_final_50000.csv

3. Use the notebook `notebooks/surrogate_training.ipynb` to explore.
