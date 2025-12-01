from digital_life.surrogate.predict import surrogate_predict
import pandas as pd

if __name__ == '__main__':
    df = pd.read_csv('data/final_50k/dataset_final_50000.csv')
    row = df.iloc[0]
    params = { 'init_pop': float(row['init_pop']), 'timesteps': float(row['timesteps']), 'sigma_frac': float(row['sigma_frac']), 'R_init': float(row['R_init']), 'D_init': float(row['D_init']), 'MU_init': float(row['MU_init']), 'E_init': float(row['E_init']) }
    print('Params example:', params)
    print('Surrogate output:', surrogate_predict(params))
