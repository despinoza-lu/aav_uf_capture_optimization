import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

df = pd.read_csv('data/R0_experiment_permeate_flow.csv')

flow = df['permeate flowrate [ml/min]'].to_numpy()
TMP = df['TMP [bar]'].to_numpy()

slope, intercept, r_value, p_value, std_err = linregress(flow, TMP)

filter_area = 50.0  # cm^2 (SartoSlice 50)
dyn_visc = 1.753e-10  # bar·min, water at 18 degrees Celsius

R_0 = slope * filter_area / dyn_visc
print(f"Estimated R_0: {R_0:.4e} 1/cm")

plt.plot(flow, TMP, label="Experimental Data", marker='x', linestyle='None')
plt.plot(flow, slope * flow + intercept, 'k--', label=f'Linear Fit (R²={r_value**2:.3f})')
plt.xlabel('Flow Rate [mL/min]')
plt.ylabel('TMP [bar]')
plt.title('R0 Experiment Data')
plt.legend()
plt.show()