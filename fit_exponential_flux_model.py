import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import pandas as pd
from uf_model import find_processed_volume, standard_flux_model, uf_model, find_feed_flow, exponential_resistance_model
from scipy.integrate import solve_ivp
from pathlib import Path


def response_function(t_data, R_0, R_max, alpha, params, scaling_factors=[1.0, 1.0], print_message=False):
    t_data = np.asarray(t_data, dtype=float)
    t_final = t_data[-1]

    params = params.copy()
    params["R_0"] = R_0
    params["R_max"] = R_max
    params["alpha"] = alpha

    c_0 = params["c_0"]

    t_span = [0, t_final]
    y_0 = [df_1_5["weight1"].iloc[0] / ret_density, c_0]
    volume_floor = max(y_0[0] * 1e-10, 1e-12)

    def dydt(t, y):
        if y[0] <= volume_floor:
            return np.zeros(2)
        return uf_model(t, y, params)

    def volume_event(t, y):
        return y[0] - volume_floor

    volume_event.terminal = True
    volume_event.direction = -1

    sol = solve_ivp(dydt,
                    t_span,
                    y_0,
                    t_eval=t_data,
                    events=volume_event,
                    method='BDF')

    if not sol.success and sol.t.size == 0:
        raise RuntimeError(f"UF simulation failed: {sol.message}")

    V = sol.y[0].copy()
    c = sol.y[1].copy()

    if sol.t.size < t_data.size:
        V = np.pad(V, (0, t_data.size - sol.t.size), constant_values=volume_floor)
        c = np.pad(c, (0, t_data.size - sol.t.size), constant_values=c[-1])

    y_sim = np.hstack((V / scaling_factors[0], c / scaling_factors[1]))
    if print_message:
        print(sol.message, f"({sol.nfev} function evaluations)")
    return y_sim

data_path = Path("data/UF_Experiments")

df_1_5 = pd.read_csv(data_path / "UF_Opt_Model_1_5TMPSP_20260907/data.csv")

t = df_1_5["time"].to_numpy() / 60  # minutes
perm_weight = df_1_5["weight2"].to_numpy()  # grams
tmp = df_1_5["tmpPres"].to_numpy()  # bar
feed_flow = df_1_5["flowSamp"].to_numpy()  # mL/min
ret_weight = df_1_5["weight1"].to_numpy()  # grams
ret_density = 1.0 # g/mL
ret_vol = ret_weight / ret_density  # mL

processed_volume = cumulative_trapezoid(feed_flow, t, initial=0)  # mL
perm_weight_smoothed = np.convolve(perm_weight, np.ones(10)/10, mode='same')  # Simple moving average
perm_flow = np.gradient(perm_weight_smoothed, t) / ret_density  # mL/min
perm_flow_smoothed = np.convolve(perm_flow, np.ones(10)/10, mode='same')  # Simple moving average
perm_flow_smoothed[perm_flow_smoothed < 0] = 0  # Set negative values to zero

c_0 = 1.2e11  # capsids/mL
ret_vol_init = ret_weight[0] / ret_density  # mL
m_0 = c_0 * ret_vol_init # Initial mass in capsids
c_data = m_0 / ret_vol  # capsids/mL

flux_model = exponential_resistance_model

# fig, weight_ax = plt.subplots(figsize=(6.4*2, 4.8))
# tmp_ax = weight_ax.twinx()
# flow_ax = weight_ax.twinx()
# vol_ax = weight_ax.twinx()
# conc_ax = weight_ax.twinx()

# weight_ax.plot(t, perm_weight, label="Permeate Weight", c="tab:blue")
# # weight_ax.plot(t, perm_weight_smoothed, label="Permeate Weight (Smoothed)", c="tab:blue", linestyle='--')
# tmp_ax.plot(t, tmp, label="TMP", c="tab:orange")
# flow_ax.plot(t, feed_flow, label="Feed Flow", c="tab:green")
# vol_ax.plot(t, processed_volume, label="Processed Volume", c="tab:red")


# flow_ax.spines["right"].set_position(("outward", 60))
# flow_ax.set_frame_on(True)
# flow_ax.patch.set_visible(False)

# vol_ax.spines["right"].set_position(("outward", 120))
# vol_ax.set_frame_on(True)
# vol_ax.patch.set_visible(False)

# weight_ax.set_ylabel("Permeate Weight [g]")
# tmp_ax.set_ylabel("TMP [bar]")
# flow_ax.set_ylabel("Feed Flow [mL/min]")
# vol_ax.set_ylabel("Processed Volume [mL]")

# fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4)

# fig.tight_layout(rect=(0, 0.08, 1, 1))

#%% Perform parameter fitting for K_f

if 0:
    t_data = t  # minutes
    V_data = np.column_stack((t_data, processed_volume))
    feed_flow_data = np.column_stack((t_data, feed_flow))  # mL/min

    params = {
        'TMP': 1.5,  # bar
        'mu': 1.753e-10,  # bar·min, water at 18 degrees Celsius
        'R_0': 1.8491e10,  # 1/cm, from fit to R0_experiment.csv
        'alpha': 3.88,  # 1/mL
        'V': lambda t: find_processed_volume(t, V_data),
        'A': 50.0,  # cm^2 (SartoSlice 50)
        'flux_model': flux_model,
        'Q_feed': lambda t: find_feed_flow(t, feed_flow_data),
        'c_0': c_0  # Capsids per mL
    }

    V_scaling = 500.0
    c_scaling = c_0 * 10
    scaling_factors = [V_scaling, c_scaling]

    # uf_model predicts retentate volume; processed_volume is only the
    # throughput used by the fouling correlation.
    y_data = np.hstack((ret_vol / V_scaling, c_data / c_scaling))

    # Keep R_f finite over the complete processed-volume range.
    r_0_initial = 1.8491e12
    R_max_initial = 1.8491e12
    alpha_initial = 1e-3
    popt, pcov = curve_fit(lambda t, R_0, R_max, alpha: response_function(t, R_0, R_max, alpha, params, scaling_factors),
                           t_data, y_data,
                           p0=[r_0_initial, R_max_initial, alpha_initial],
                           bounds=(0, np.inf), 
                           ftol=1e-12,
                           maxfev=1000)

    optimal_R_0 = popt[0]
    optimal_R_max = popt[1]
    optimal_alpha = popt[2]

    print(f"Fitted R_0: {optimal_R_0:.4f}")
    print(f"Fitted R_max: {optimal_R_max:.4f}")
    print(f"Fitted alpha: {optimal_alpha:.4f}")
else:
    optimal_R_0 = 82293874349.1702
    optimal_R_max = 1568734791516.8101
    optimal_alpha = 0.0005876649551071192 * 5

#%% Test simulation

t_data = t  # minutes
V_data = np.column_stack((t_data, processed_volume))
feed_flow_data = np.column_stack((t_data, feed_flow))  # mL/min

params = {
    'TMP': 1.5,  # bar
    'mu': 1.753e-10,  # bar·min, water at 18 degrees Celsius
    'R_0': optimal_R_0,  # 1/cm, from fit to R0_experiment.csv
    'R_max': optimal_R_max,
    'alpha': optimal_alpha,
    'V': lambda t: find_processed_volume(t, V_data),
    'A': 50.0,  # cm^2 (SartoSlice 50)
    'flux_model': flux_model,
    'Q_feed': lambda t: find_feed_flow(t, feed_flow_data),
    'c_0': c_0  # Capsids per mL
}

y_sim = response_function(t_data, params['R_0'], params['R_max'], params['alpha'], params, print_message=True)
V, c = y_sim[:len(t_data)], y_sim[len(t_data):]

flux_over_time = np.array([params['flux_model'](ti, [Vi, ci], params) for ti, Vi, ci in zip(t, V, c)])
permeate_flow_over_time = flux_over_time * params['A']

fig, ax = plt.subplots(nrows=4, sharex=True, figsize=(10, 12))
ax[0].plot(t, V, label='Simulated retentate volume')
ax[0].plot(t, ret_weight / ret_density, label='Experimental retentate volume', linestyle='--')
ax[1].plot(t, c, label='Concentration (c)')
ax[1].plot(t, c_data, label='Experimental concentration', linestyle='--')
ax[0].set_ylabel('Volume')
ax[1].set_ylabel('Concentration')
ax[0].legend()
ax[1].legend()

ax[2].plot(t, permeate_flow_over_time, label='Simulated Permeate Flow Rate')
ax[2].plot(t, perm_flow_smoothed, label='Experimental Permeate Flow', linestyle='--')
ax[2].set_ylabel('Permeate Flow Rate [mL/min]')
ax[2].legend()

ax[3].plot(t, flux_over_time, label='Flux [cm/min]')
ax[3].set_ylabel('Flux [cm/min]')
ax[3].set_xlabel('Time [min]')
ax[3].legend()

fig.suptitle(f"UF Experiment Simulation with Fitted R_0 = {optimal_R_0:.2f},  R_max = {optimal_R_max:.2f} and alpha = {optimal_alpha:.2f}")
fig.tight_layout()

plt.show()