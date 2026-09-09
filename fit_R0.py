import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

df = pd.read_csv('data/R0_experiment_permeate_flow.csv')

flow = df['permeate flowrate [ml/min]'].to_numpy() * 1e-6 / 60  # Convert to m^3/s
TMP = df['TMP [bar]'].to_numpy() * 1e5  # Convert to Pa

slope, intercept, r_value, p_value, std_err = linregress(flow, TMP)

filter_area = 50e-4  # m^2 (SartoSlice 50)
dyn_visc = 0.0010518  # Water at 18 degrees Celsius

R_0 = slope * filter_area / dyn_visc
print(f"Estimated R_0: {R_0:.4e} Pa·s/m^3")

plt.plot(flow, TMP, label="Experimental Data", marker='x', linestyle='None')
plt.plot(flow, slope * flow + intercept, 'k--', label=f'Linear Fit (R²={r_value**2:.3f})')
plt.xlabel('Flow Rate [m^3/s]')
plt.ylabel('TMP [Pa]')
plt.title('R0 Experiment Data')
plt.legend()
plt.show()