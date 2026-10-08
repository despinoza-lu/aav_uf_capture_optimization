import json
import matplotlib.pyplot as plt
import numpy as np
from fit_power_law_flux_model import simulate

with open("optimal_power_law_params.json", encoding="utf-8") as file:
    params = json.load(file)


TMP_BAR = 1.0
INITIAL_RETENTATE_VOLUME_ML = 500.0
SIMULATION_END_TIME_MIN = 200.0
NUMBER_OF_TIME_POINTS = 1000

CAPTURE_RESIDENCE_TIME = 3.0  # ml/min
CAPTURE_CV = 1.0  # ml
CAPTURE_FLOW_RATE = CAPTURE_CV / CAPTURE_RESIDENCE_TIME  # ml/min

def run_simulation(TMP, V_init, t_end, n_points, plot=False):
    time = np.linspace(0.0, t_end, n_points)
    experiment_params = {
        "TMP": lambda _time: TMP,
        "V_0": V_init,
        "use_simulated_processed_volume": True,
    }

    volume, concentration, permeate_flow = simulate(
        time,
        params,
        experiment_params,
        return_full=True,
    )
    processed_volume = V_init - volume

    if plot:
        fig, axes = plt.subplots(nrows=4, sharex=True, figsize=(9, 8))
        axes[0].plot(time, volume)
        axes[0].set_ylabel("Retentate volume [mL]")
        axes[1].plot(time, processed_volume)
        axes[1].set_ylabel("Processed volume [mL]")
        axes[2].plot(time, permeate_flow)
        axes[2].set_ylabel("Permeate flow [mL/min]")
        axes[2].set_xlabel("Time [min]")
        axes[3].plot(time, concentration)
        axes[3].set_ylabel("Retentate concentration [capsids/mL]")
        fig.suptitle(f"Power-law UF simulation at constant TMP={TMP:g} bar")
        fig.tight_layout()

    return volume, processed_volume, permeate_flow, concentration

def objective_function(t_filtration, TMP, V_init):
    V_ret, V_proc, Q_perm, c_ret = run_simulation(
        TMP,
        V_init,
        t_filtration,
        NUMBER_OF_TIME_POINTS,
        plot=False,
    )
    final_volume = V_ret[-1]
    t_load = final_volume / CAPTURE_FLOW_RATE
    t_total = t_load + t_filtration

    return t_total

t_filtration_values = np.linspace(SIMULATION_END_TIME_MIN/8, SIMULATION_END_TIME_MIN*10, 50)
objective_values = [objective_function(t, TMP_BAR, INITIAL_RETENTATE_VOLUME_ML) for t in t_filtration_values]

fig, ax = plt.subplots()
ax.plot(t_filtration_values, objective_values)
ax.set_xlabel("Filtration time [min]")
ax.set_ylabel("Total time [min]")
ax.set_title(f"Objective function vs. filtration time at TMP={TMP_BAR:g} bar")


TMP_values = np.linspace(1.5, 4.0, 50)
objective_values_full = np.zeros((len(TMP_values), len(t_filtration_values)))
for i, TMP in enumerate(TMP_values):
    for j, t in enumerate(t_filtration_values):
        objective_values_full[i, j] = objective_function(t, TMP, INITIAL_RETENTATE_VOLUME_ML)

X, Y = np.meshgrid(TMP_values, t_filtration_values)

fig, ax = plt.subplots()
contour = ax.contourf(X, Y, objective_values_full.T, levels=50)
cbar = fig.colorbar(contour)
cbar.set_label("Total time [min]")
ax.set_xlabel("TMP [bar]")
ax.set_ylabel("Filtration time [min]")
ax.set_title("Objective function (total time) vs. TMP and filtration time")


# V_ret, V_proc, Q_perm, c_ret = run_simulation(
#     TMP_BAR,
#     INITIAL_RETENTATE_VOLUME_ML,
#     SIMULATION_END_TIME_MIN,
#     NUMBER_OF_TIME_POINTS,
#     plot=True,
# )


plt.show()



