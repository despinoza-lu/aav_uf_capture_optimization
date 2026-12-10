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


TMP_BAR = 1.75
INITIAL_RETENTATE_VOLUME_ML = 500.0
VOLUME_FLOOR_ML = 10  # Set an absolute floor in mL, or None for the default.
SIMULATION_END_TIME_MIN = 200.0
NUMBER_OF_TIME_POINTS = 1000

CAPTURE_RESIDENCE_TIMES_MIN = (3.0, 2.0, 1.0)
CAPTURE_CV_ML = 1.0
FILTRATION_TIME_VALUES_MIN = np.linspace(
    SIMULATION_END_TIME_MIN / 8,
    SIMULATION_END_TIME_MIN * 2,
    100,
)


def evaluate_objective(t_filtration, tmp, initial_volume):
    time = np.linspace(0.0, t_filtration, NUMBER_OF_TIME_POINTS)
    experiment_params = {
        "TMP": lambda _time: tmp,
        "V_0": initial_volume,
        "use_simulated_processed_volume": True,
    }

    simulated_time, volume, _, _ = simulate(
        time,
        params,
        experiment_params,
        return_full=True,
        volume_floor=VOLUME_FLOOR_ML,
    )
    return simulated_time[-1], volume[-1]


def main():
    uf_elapsed_times = np.empty_like(FILTRATION_TIME_VALUES_MIN)
    final_volumes = np.empty_like(FILTRATION_TIME_VALUES_MIN)

    for index, t_filtration in enumerate(FILTRATION_TIME_VALUES_MIN):
        uf_elapsed_times[index], final_volumes[index] = evaluate_objective(
            t_filtration,
            TMP_BAR,
            INITIAL_RETENTATE_VOLUME_ML,
        )

    fig, ax = plt.subplots()
    for residence_time in CAPTURE_RESIDENCE_TIMES_MIN:
        total_times = (
            uf_elapsed_times
            + final_volumes * residence_time / CAPTURE_CV_ML
        )
        ax.plot(
            FILTRATION_TIME_VALUES_MIN,
            total_times,
            label=f"Column residence time = {residence_time:g} min",
        )

    min_total_time = np.min(total_times)
    min_total_time_index = np.argmin(total_times)
    min_total_time_uf_time = FILTRATION_TIME_VALUES_MIN[min_total_time_index]
    ax.axvline(
        min_total_time_uf_time,
        color="black",
        linestyle="--",
        label=f"Minimum total time = {min_total_time:.1f} min at UF time = {min_total_time_uf_time:.1f} min",
    )
    ax.set_xlabel("Ultrafiltration time [min]")
    ax.set_ylabel("Total time [min]")
    ax.set_title(f"Total time vs. ultrafiltration time at TMP={TMP_BAR:g} bar")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    ax.set_ylim(top=600)
    plt.show()
    fig.savefig(
        Path(__file__).with_name(f"total_time_vs_uf_time_{RESISTANCE_MODEL}.png"),
        dpi=500)


if __name__ == "__main__":
    main()