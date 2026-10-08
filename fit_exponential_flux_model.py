import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import pandas as pd
from uf_model import find_processed_volume, standard_flux_model, uf_model, find_feed_flow, exponential_resistance_model
from scipy.integrate import solve_ivp
from pathlib import Path


def response_function(t_data, R_0, R_max, alpha, params, scaling_factors=[1.0, 1.0], print_message=False, return_full=False):
    t_data = np.asarray(t_data, dtype=float)
    t_final = t_data[-1]

    params = params.copy()
    params["R_0"] = R_0
    params["R_max"] = R_max
    params["alpha"] = alpha

    c_0 = params["c_0"]
    V_0 = params["V_0"]

    t_span = [0, t_final]
    y_0 = [V_0, c_0]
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

    flux_over_time = np.array([params['flux_model'](ti, [Vi, ci], params) for ti, Vi, ci in zip(t_data, V, c)])
    Q_perm = flux_over_time * params['A']

    if sol.t.size < t_data.size:
        V = np.pad(V, (0, t_data.size - sol.t.size), constant_values=volume_floor)
        c = np.pad(c, (0, t_data.size - sol.t.size), constant_values=c[-1])
        Q_perm = np.pad(Q_perm, (0, t_data.size - sol.t.size), constant_values=Q_perm[-1])
    if print_message:
                print(sol.message, f"({sol.nfev} function evaluations)")
    if return_full:
        y_sim = np.hstack((V, c, Q_perm))
        return y_sim
    else:

        y_sim = np.hstack((V / scaling_factors[0], Q_perm / scaling_factors[1]))
        # bug
        if print_message:
            print(sol.message, f"({sol.nfev} function evaluations)")
        return y_sim

def get_exp_data(df):
    t = df["time"].to_numpy() / 60  # minutes
    perm_weight = df["weight2"].to_numpy()  # grams
    tmp = df["tmpPres"].to_numpy()  # bar
    feed_flow = df["flowSamp"].to_numpy()  # mL/min
    ret_weight = df["weight1"].to_numpy()  # grams
    ret_density = 1.0 # g/mL
    ret_vol = ret_weight / ret_density  # mL

    perm_weight = ret_weight[0] - ret_weight

    processed_volume = cumulative_trapezoid(feed_flow, t, initial=0)  # mL
    perm_weight_smoothed = np.convolve(perm_weight, np.ones(10)/10, mode='same')  # Simple moving average
    perm_flow = np.gradient(perm_weight_smoothed, t) / ret_density  # mL/min
    perm_flow_smoothed = np.convolve(perm_flow, np.ones(10)/10, mode='same')  # Simple moving average
    perm_flow_smoothed[perm_flow_smoothed < 0] = 0  # Set negative values to zero

    c_0 = 1.2e11  # capsids/mL
    ret_vol_init = ret_weight[0] / ret_density  # mL
    m_0 = c_0 * ret_vol_init # Initial mass in capsids
    c_data = m_0 / ret_vol  # capsids/mL

    data_dict =  {"time": t,
                  "V_ret": ret_vol,
                  "c": c_data,
                  "Q_perm": perm_flow_smoothed,
                  "V_processed": processed_volume,
                  "Q_feed": feed_flow,
                  "TMP": tmp
                  }

    return data_dict

def multiple_data_response_function(t_data, R_0, R_max, alpha, params_list, t_data_sorted, scaling_factors=[1.0, 1.0]):
    y_sim = []
    for i, params in enumerate(params_list):
        y_sim_i = response_function(t_data_sorted[i], R_0, R_max, alpha, params, scaling_factors=scaling_factors)
        y_sim.append(y_sim_i)
    return np.hstack(y_sim)

def get_y_data(data_dict_list, scaling_factors=[1.0, 1.0]):
    t_data = []
    y_data = []
    for data_dict in data_dict_list:
        t_data.append(data_dict["time"])
        y_data.append(data_dict["V_ret"] / scaling_factors[0])
        y_data.append(data_dict["Q_perm"] / scaling_factors[1])

    return t_data, np.hstack(y_data)

def engineering_format(value):
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(value)) / 3) * 3)
    mantissa = value / 10**exponent
    return f"{mantissa:.3g}e{exponent:+d}"

def plot_fit(data_dict, params):
    V_ret_data = data_dict["V_ret"]
    Q_perm_data = data_dict["Q_perm"]
    c_data = data_dict["c"]
    t = data_dict["time"]

    y_sim = response_function(t, params['R_0'], params['R_max'], params['alpha'], params, print_message=True, return_full=True)
    V, c, Q_perm = y_sim[:len(t)], y_sim[len(t):2*len(t)], y_sim[2*len(t):]

    flux_over_time = np.array([params['flux_model'](ti, [Vi, ci], params) for ti, Vi, ci in zip(t, V, c)])

    fig, ax = plt.subplots(nrows=4, sharex=True, figsize=(10, 12))
    ax[0].plot(t, V, label='Simulated retentate volume')
    ax[0].plot(t, V_ret_data, label='Experimental retentate volume', linestyle='--')
    ax[1].plot(t, c, label='Concentration (c)')
    ax[1].plot(t, c_data, label='Experimental concentration', linestyle='--')
    ax[0].set_ylabel('Volume')
    ax[1].set_ylabel('Concentration')
    ax[0].legend()
    ax[1].legend()

    ax[2].plot(t, Q_perm, label='Simulated Permeate Flow Rate')
    ax[2].plot(t, Q_perm_data, label='Experimental Permeate Flow', linestyle='--')
    ax[2].set_ylabel('Permeate Flow Rate [mL/min]')
    ax[2].legend()

    ax[3].plot(t, flux_over_time, label='Flux [cm/min]')
    ax[3].set_ylabel('Flux [cm/min]')
    ax[3].set_xlabel('Time [min]')
    ax[3].legend()

    TMP = params["TMP"]

    fig.suptitle(
        f"UF Experiment Simulation at TMP {TMP} bars with "
        f"Fitted R_0 = {engineering_format(optimal_R_0)}, "
        f"R_max = {engineering_format(optimal_R_max)} and "
        f"alpha = {engineering_format(optimal_alpha)}"
    )
    fig.tight_layout()
    
data_path = Path("data/UF_Experiments")
c_0 = 1.2e11  # capsids/mL

df_1_0 = pd.read_csv(data_path / "UF_Opt_Model_1_0_TMPSP_20260908_083128/data.csv")
df_1_5 = pd.read_csv(data_path / "UF_Opt_Model_1_5TMPSP_20260907/data.csv")
df_2_0 = pd.read_csv(data_path / "UF_Opt_Model_2_0_TMPSP_20260910_Part1/data.csv")

df_list = [df_1_0, df_1_5, df_2_0]
data_dict_list = [get_exp_data(df) for df in df_list]

V_scaling = 500.0
c_scaling = c_0 * 10
Q_perm_scaling = float(np.max(data_dict_list[0]["Q_perm"]))
scaling_factors = [V_scaling, Q_perm_scaling]

t_data, y_data = get_y_data(data_dict_list, scaling_factors)

flux_model = exponential_resistance_model

params = {
        'mu': 1.753e-10,  # bar·min, water at 18 degrees Celsius
        'R_0': 1.8491e10,  # 1/cm, from fit to R0_experiment.csv
        'R_max': 1.8491e10,
        'alpha': 3.88,  # 1/mL
        'A': 50.0,  # cm^2 (SartoSlice 50)
        'flux_model': flux_model,
        'c_0': c_0,  # Capsids per mL
        }

params_1_0 = params.copy()
params_1_5 = params.copy()
params_2_0 = params.copy()

params_1_0["TMP"] = 1.0
params_1_0["V"] = lambda t: find_processed_volume(t, np.column_stack((data_dict_list[0]["time"], data_dict_list[0]["V_processed"])))
params_1_0["Q_feed"] = lambda t: find_feed_flow(t, np.column_stack((data_dict_list[0]["time"], data_dict_list[0]["Q_feed"])))
params_1_0["V_0"] = data_dict_list[0]["V_ret"][0]

params_1_5["TMP"] = 1.5
params_1_5["V"] = lambda t: find_processed_volume(t, np.column_stack((data_dict_list[1]["time"], data_dict_list[1]["V_processed"])))
params_1_5["Q_feed"] = lambda t: find_feed_flow(t, np.column_stack((data_dict_list[1]["time"], data_dict_list[1]["Q_feed"])))
params_1_5["V_0"] = data_dict_list[1]["V_ret"][0]

params_2_0["TMP"] = 2.0
params_2_0["V"] = lambda t: find_processed_volume(t, np.column_stack((data_dict_list[2]["time"], data_dict_list[2]["V_processed"])))
params_2_0["Q_feed"] = lambda t: find_feed_flow(t, np.column_stack((data_dict_list[2]["time"], data_dict_list[2]["Q_feed"])))
params_2_0["V_0"] = data_dict_list[2]["V_ret"][0]

params_list = [params_1_0, params_1_5, params_2_0]

#%% Perform parameter fitting for K_f

if 1:

    # Keep R_f finite over the complete processed-volume range.
    R_0_initial = 4.3e10
    R_max_initial = 7.0e11
    alpha_initial = 2.1e-3
    popt, pcov = curve_fit(lambda t, R_0, R_max, alpha: multiple_data_response_function(t, R_0, R_max, alpha, params_list, t_data, scaling_factors),
                           np.hstack(t_data), y_data,
                           p0=[R_0_initial, R_max_initial, alpha_initial],
                           bounds=(0, np.inf), 
                           ftol=1e-12,
                           x_scale=[1e12, 1e12, 1e-3],
                           maxfev=1000)

    optimal_R_0 = popt[0]
    optimal_R_max = popt[1]
    optimal_alpha = popt[2]

    print(f"Fitted R_0: {optimal_R_0:.4f}")
    print(f"Fitted R_max: {optimal_R_max:.4f}")
    print(f"Fitted alpha: {optimal_alpha:.4f}")
else:
    optimal_R_0 = 4.3e10
    optimal_R_max = 7.0e11
    optimal_alpha = 2.1e-3

params_opt = []
for params_dict in params_list:
    new_dict = params_dict.copy()
    new_dict["R_0"] = optimal_R_0
    new_dict["R_max"] = optimal_R_max
    new_dict["alpha"] = optimal_alpha
    params_opt.append(new_dict)

#%% Test simulation

for idx, params in enumerate(params_opt):
    plot_fit(data_dict_list[idx], params)

plt.show()