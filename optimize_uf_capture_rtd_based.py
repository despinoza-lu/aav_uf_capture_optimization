import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from fit_power_law_flux_model import simulate

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["font.family"] = "Times New Roman"

RESISTANCE_MODEL = "linear"  # Choose "linear" or "power_law".
PARAMETER_FILES = {
    "linear": "optimal_linear_resistance_params.json",
    "power_law": "optimal_power_law_params.json",
}
if RESISTANCE_MODEL not in PARAMETER_FILES:
    raise ValueError(f"Unsupported resistance model: {RESISTANCE_MODEL}")

parameter_path = Path(__file__).with_name(PARAMETER_FILES[RESISTANCE_MODEL])
with parameter_path.open(encoding="utf-8") as file:
    params = json.load(file)
params["resistance_model"] = RESISTANCE_MODEL


TMP_BAR = 1.0
INITIAL_RETENTATE_VOLUME_ML = 500.0
VOLUME_FLOOR_ML = 10  # Set an absolute floor in mL, or None for the default.
SIMULATION_END_TIME_MIN = 200.0
NUMBER_OF_TIME_POINTS = 1000

CAPTURE_RESIDENCE_TIME = 3.0  # min
CAPTURE_CV = 1.0  # ml
CAPTURE_FLOW_RATE = CAPTURE_CV / CAPTURE_RESIDENCE_TIME  # ml/min

def run_simulation(
    TMP, V_init, t_end, n_points, plot=False, volume_floor=VOLUME_FLOOR_ML
):
    time = np.linspace(0.0, t_end, n_points)
    experiment_params = {
        "TMP": lambda _time: TMP,
        "V_0": V_init,
        "use_simulated_processed_volume": True,
    }

    simulated_time, volume, concentration, permeate_flow = simulate(
        time,
        params,
        experiment_params,
        return_full=True,
        volume_floor=volume_floor,
    )
    processed_volume = V_init - volume

    if plot:
        fig, axes = plt.subplots(nrows=4, sharex=True, figsize=(9, 8))
        axes[0].plot(simulated_time, volume)
        axes[0].set_ylabel("Retentate volume [mL]")
        axes[1].plot(simulated_time, processed_volume)
        axes[1].set_ylabel("Processed volume [mL]")
        axes[2].plot(simulated_time, permeate_flow)
        axes[2].set_ylabel("Permeate flow [mL/min]")
        axes[2].set_xlabel("Time [min]")
        axes[3].plot(simulated_time, concentration)
        axes[3].set_ylabel("Retentate concentration [capsids/mL]")
        fig.suptitle(
            f"{RESISTANCE_MODEL.replace('_', ' ').title()} UF simulation "
            f"at constant TMP={TMP:g} bar"
        )
        fig.tight_layout()

    return simulated_time, volume, processed_volume, permeate_flow, concentration

def evaluate_objective(t_filtration, TMP, V_init):
    simulated_time, V_ret, V_proc, Q_perm, c_ret = run_simulation(
        TMP,
        V_init,
        t_filtration,
        NUMBER_OF_TIME_POINTS,
        plot=False,
    )

    t_end_simulation = simulated_time[-1]

    final_volume = V_ret[-1]
    t_load = final_volume / CAPTURE_FLOW_RATE
    t_total = t_load + t_end_simulation

    return t_total, final_volume

def objective_function(t_filtration, TMP, V_init):
    t_total, _ = evaluate_objective(t_filtration, TMP, V_init)
    return t_total

t_filtration_values = np.linspace(SIMULATION_END_TIME_MIN/8, SIMULATION_END_TIME_MIN*5, 100)
objective_values = [objective_function(t, 2.5, INITIAL_RETENTATE_VOLUME_ML) for t in t_filtration_values]

fig, ax = plt.subplots()
ax.plot(t_filtration_values, objective_values)
ax.set_xlabel("Filtration time [min]")
ax.set_ylabel("Total time [min]")
ax.set_title(f"Objective function vs. filtration time at TMP={TMP_BAR:g} bar")


TMP_values = np.linspace(1.5, 2.7, 100)
objective_values_full = np.zeros((len(TMP_values), len(t_filtration_values)))
final_volume_values_full = np.zeros_like(objective_values_full)
for i, TMP in enumerate(TMP_values):
    for j, t in enumerate(t_filtration_values):
        (
            objective_values_full[i, j],
            final_volume_values_full[i, j],
        ) = evaluate_objective(t, TMP, INITIAL_RETENTATE_VOLUME_ML)

optimal_indices_by_tmp = np.argmin(objective_values_full, axis=1)
minimum_objective_by_tmp = np.min(objective_values_full, axis=1)
optimal_filtration_time_by_tmp = t_filtration_values[optimal_indices_by_tmp]
optimal_final_volume_by_tmp = final_volume_values_full[
    np.arange(len(TMP_values)), optimal_indices_by_tmp
]
effective_volume_floor = (
    VOLUME_FLOOR_ML
    if VOLUME_FLOOR_ML is not None
    else max(INITIAL_RETENTATE_VOLUME_ML * 1e-10, 1e-12)
)
floor_reached_by_tmp = optimal_final_volume_by_tmp <= effective_volume_floor * (1 + 1e-6)

fig1, ax = plt.subplots()
ax.plot(TMP_values, minimum_objective_by_tmp, marker="")
# ax.scatter(
#     TMP_values[floor_reached_by_tmp],
#     minimum_objective_by_tmp[floor_reached_by_tmp],
#     marker="D",
#     s=70,
#     color="crimson",
#     edgecolors="white",
#     linewidths=0.7,
#     label="Filtration floor reached",
#     zorder=3,
# )
ax.set_xlabel("TMP [bar]")
ax.set_ylabel("Minimum total time [min]")
ax.set_title("Minimum objective value vs. TMP")
ax.grid(True, alpha=0.3)
# ax.legend()

X, Y = np.meshgrid(TMP_values, t_filtration_values)

fig2, ax = plt.subplots()
contour = ax.contourf(X, Y, objective_values_full.T)#, levels=20)
cbar = fig.colorbar(contour)
cbar.set_label("Total time [min]")
ax.set_xlabel("TMP [bar]")
ax.set_ylabel("Filtration time [min]")
ax.set_ylim(t_filtration_values[0], 400)
ax.set_title("Objective function (total time) vs. TMP and filtration time")
fig.tight_layout()

fig3, ax = plt.subplots(subplot_kw={"projection": "3d"})
surface = ax.plot_surface(X, Y, objective_values_full.T, cmap="viridis", edgecolor="none")
cbar = fig.colorbar(surface, ax=ax)
cbar.set_label("Total time [min]")
ax.set_xlabel("TMP [bar]")
ax.set_ylabel("Filtration time [min]")
ax.set_zlabel("Total time [min]")
ax.set_title("Objective function (total time) vs. TMP and filtration time")

fig1.savefig(f"objective_vs_TMP.png", dpi=500)
fig2.savefig(f"objective_contour.png", dpi=500)

# simulated_time, V_ret, V_proc, Q_perm, c_ret = run_simulation(
#     TMP_BAR,
#     INITIAL_RETENTATE_VOLUME_ML,
#     SIMULATION_END_TIME_MIN,
#     NUMBER_OF_TIME_POINTS,
#     plot=True,
# )


plt.show()



