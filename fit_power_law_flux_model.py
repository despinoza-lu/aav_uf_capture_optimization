"""Fit an unbounded power-law resistance model to the UF experiments.

Resistance law:
    R_f = R_0 + R_growth * (V_processed / V_reference) ** exponent

Unlike the exponential saturation model, this resistance has no finite upper
limit as processed volume increases. TMP, processed volume, and the preprocessed
permeate-flow observations follow the workflow in fit_exponential_flux_model.py.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import least_squares

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["font.family"] = "Times New Roman"

DATA_PATH = Path("data/UF_Experiments")
EXPERIMENTS = (
    # ("UF_Opt_Model_1_0_TMPSP_20260908_083128", 1.0),
    ("UF_Opt_Model_1_5TMPSP_20260907", 1.5),
    ("UF_Opt_Model_2_0_TMPSP_20260910_Part1", 2.0),
)
# Relative influence of each experiment in the volume-only least-squares fit.
# Residuals are normalized by sqrt(number of samples), so each weight controls
# the total squared-error contribution of that experiment. Here, the 1-bar run
# receives twice the influence of either higher-TMP run.
EXPERIMENT_WEIGHTS = (1.0, 1.0, 1.0)

C_0 = 8.3e11  # capsids/mL
AREA = 50.0  # cm^2
MU = 1.753e-10  # bar min, water at 18 degrees C
V_REFERENCE = 100.0  # mL; keeps power-law parameters well-scaled
V_SCALE = 500.0  # mL


def get_exp_data(frame):
    """Prepare observations using the same flow smoothing as the original fit."""
    time = frame["time"].to_numpy(dtype=float) / 60.0  # minutes
    retentate_volume = frame["weight1"].to_numpy(dtype=float)  # g ~= mL
    permeate_weight = frame["weight2"].to_numpy(dtype=float)  # g ~= mL
    tmp = frame["tmpPres"].to_numpy(dtype=float)  # bar
    feed_flow = frame["flowSamp"].to_numpy(dtype=float)  # mL/min

    permeate_weight = retentate_volume[0] - retentate_volume

    processed_volume = cumulative_trapezoid(feed_flow, time, initial=0.0)
    permeate_weight_smoothed = np.convolve(
        permeate_weight, np.ones(10) / 10.0, mode="same"
    )
    permeate_flow = np.gradient(permeate_weight_smoothed, time)
    permeate_flow = np.convolve(permeate_flow, np.ones(10) / 10.0, mode="same")
    permeate_flow[permeate_flow < 0.0] = 0.0

    concentration = C_0 * retentate_volume[0] / retentate_volume
    return {
        "time": time,
        "V_ret": retentate_volume,
        "c": concentration,
        "Q_perm": permeate_flow,
        "V_processed": processed_volume,
        "Q_feed": feed_flow,
        "TMP": tmp,
    }


def interpolate_signal(time, values):
    """Return a linearly interpolated signal, clamped at its measured endpoints."""
    return lambda t: float(np.interp(t, time, values))


def unbounded_resistance_flux(t, y, params):
    """Flux from the selected resistance law and processed-volume history."""
    if params.get("use_simulated_processed_volume", False):
        processed_volume = max(params["V_0"] - y[0], 0.0)
    else:
        processed_volume = max(params["V_processed"](t), 0.0)
    resistance_model = params.get("resistance_model", "power_law")
    if resistance_model == "linear":
        resistance = params["R_0"] + params["alpha"] * processed_volume
    elif resistance_model == "power_law":
        resistance = params["R_0"] + params["R_growth"] * (
            processed_volume / V_REFERENCE
        ) ** params["exponent"]
    else:
        raise ValueError(f"Unsupported resistance model: {resistance_model}")
    tmp = max(params["TMP"](t), 0.0)
    return tmp / (MU * resistance)  # cm/min


def simulate(
    time,
    resistance_params,
    experiment_params,
    return_full=False,
    volume_floor=None,
):
    """Simulate retentate volume and permeate flow at requested observation times.

    With ``return_full=True``, return simulated time, volume, concentration, and
    permeate flow, including the exact terminal volume-event sample if reached.
    ``volume_floor`` is an optional absolute volume in mL; when omitted, it is
    derived from the initial volume as before.
    """
    time = np.asarray(time, dtype=float)
    params = {**experiment_params, **resistance_params}
    initial_volume = experiment_params["V_0"]
    initial_state = [initial_volume]
    if volume_floor is None:
        volume_floor = max(initial_volume * 1e-10, 1e-12)
    else:
        volume_floor = float(volume_floor)
        if not np.isfinite(volume_floor) or not 0.0 < volume_floor < initial_volume:
            raise ValueError(
                "volume_floor must be finite, positive, and less than the initial volume"
            )

    def rhs(t, state):
        volume = state[0]
        if volume <= volume_floor:
            return [0.0]
        flux = unbounded_resistance_flux(t, state, params)
        permeate_flow = flux * AREA
        return [-permeate_flow]

    def volume_event(t, state):
        return state[0] - volume_floor

    volume_event.terminal = True
    volume_event.direction = -1
    solution = solve_ivp(
        rhs,
        (0.0, float(time[-1])),
        initial_state,
        t_eval=time,
        events=volume_event,
        method="BDF",
        rtol=1e-7,
        atol=1e-7,
    )
    if not solution.success and solution.t.size == 0:
        raise RuntimeError(f"UF simulation failed: {solution.message}")

    if return_full:
        simulated_time = solution.t.copy()
        volume = solution.y[0].copy()
        concentration = C_0 * initial_volume / volume
        if solution.t_events[0].size:
            event_time = solution.t_events[0][-1]
            if event_time > simulated_time[-1]:
                event_volume = solution.y_events[0][-1, 0]
                simulated_time = np.append(simulated_time, event_time)
                volume = np.append(volume, event_volume)
                concentration = np.append(
                    concentration, C_0 * initial_volume / event_volume
                )
        permeate_flow = np.array(
            [
                unbounded_resistance_flux(t, [v, c], params) * AREA
                for t, v, c in zip(simulated_time, volume, concentration)
            ]
        )
        return simulated_time, volume, concentration, permeate_flow

    volume = solution.y[0].copy()
    concentration = C_0 * initial_volume / volume
    if solution.t.size < time.size:
        missing = time.size - solution.t.size
        volume = np.pad(volume, (0, missing), constant_values=volume_floor)
        concentration = np.pad(
            concentration,
            (0, missing),
            constant_values=C_0 * initial_volume / volume_floor,
        )

    permeate_flow = np.array(
        [
            unbounded_resistance_flux(t, [v, c], params) * AREA
            for t, v, c in zip(time, volume, concentration)
        ]
    )
    return volume, permeate_flow


def decode_parameters(log_parameters):
    """Map optimizer log-coordinates to positive, interpretable parameters."""
    return {
        "R_0": np.exp(log_parameters[0]) * 1e12,
        "R_growth": np.exp(log_parameters[1]) * 1e12,
        "exponent": np.exp(log_parameters[2]),
    }


def predict_volume_from_measured_inputs(data, resistance_params):
    """Predict volume by integrating flux over the measured TMP/throughput inputs."""
    processed_volume = np.maximum(data["V_processed"], 0.0)
    resistance = resistance_params["R_0"] + resistance_params["R_growth"] * (
        processed_volume / V_REFERENCE
    ) ** resistance_params["exponent"]
    permeate_flow = (
        AREA * np.maximum(data["TMP"], 0.0) / (MU * resistance)
    )
    return data["V_ret"][0] - cumulative_trapezoid(
        permeate_flow, data["time"], initial=0.0
    )


def plot_pairwise_residuals(data_dicts, optimal_log_parameters, lower_bounds, upper_bounds):
    """Plot volume RMSE over each parameter pair, holding the third at its fit."""
    parameter_names = ("R₀ [10¹² 1/cm]", "R_growth [10¹² 1/cm]", "Exponent n")
    parameter_indices = (0, 1, 2)
    pairs = ((0, 1), (0, 2), (1, 2))
    grid_size = 41
    grid_values = {
        index: np.geomspace(
            np.exp(lower_bounds[index]), np.exp(upper_bounds[index]), grid_size
        )
        for index in parameter_indices
    }

    fig, axes = plt.subplots(3, 4, figsize=(19, 13), constrained_layout=True)
    for row, (first, second) in enumerate(pairs):
        x_grid, y_grid = np.meshgrid(grid_values[first], grid_values[second])
        costs = np.empty((len(data_dicts) + 1, grid_size, grid_size))

        for y_index, y_value in enumerate(grid_values[second]):
            for x_index, x_value in enumerate(grid_values[first]):
                trial = optimal_log_parameters.copy()
                trial[first] = np.log(x_value)
                trial[second] = np.log(y_value)
                resistance_params = decode_parameters(trial)

                sum_squared_error = 0.0
                observation_count = 0
                for run_index, data in enumerate(data_dicts):
                    volume_prediction = predict_volume_from_measured_inputs(
                        data, resistance_params
                    )
                    residual = volume_prediction - data["V_ret"]
                    costs[run_index, y_index, x_index] = np.sqrt(
                        np.mean(residual**2)
                    )
                    sum_squared_error += np.sum(residual**2)
                    observation_count += residual.size

                costs[-1, y_index, x_index] = np.sqrt(
                    sum_squared_error / observation_count
                )

        panels = [*range(len(data_dicts)), len(data_dicts)]
        for panel_index in panels:
            ax = axes[row, panel_index]
            values = costs[panel_index]
            contour = ax.contourf(
                x_grid,
                y_grid,
                np.log10(np.maximum(values, 1e-6)),
                levels=24,
                cmap="viridis",
            )
            ax.contour(
                x_grid,
                y_grid,
                np.log10(np.maximum(values, 1e-6)),
                levels=8,
                colors="white",
                linewidths=0.45,
                alpha=0.75,
            )
            ax.scatter(
                np.exp(optimal_log_parameters[first]),
                np.exp(optimal_log_parameters[second]),
                marker="x",
                color="red",
                s=55,
                linewidths=1.8,
                label="Joint fit",
            )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(parameter_names[first])
            ax.set_ylabel(parameter_names[second])
            title = (
                f"{EXPERIMENTS[panel_index][1]:g} bar"
                if panel_index < len(data_dicts)
                else "All experiments (pooled)"
            )
            ax.set_title(f"{title}: volume RMSE")
            ax.legend(loc="best", fontsize="small")
            fig.colorbar(contour, ax=ax, label="log₁₀ RMSE [mL]")

    fig.suptitle(
        "Pairwise volume-residual surfaces\n"
        "The unplotted parameter is fixed at the joint-fit value"
    )
    return fig


def main():
    data_dicts = []
    experiment_params = []
    for folder, nominal_tmp in EXPERIMENTS:
        frame = pd.read_csv(DATA_PATH / folder / "data.csv")
        data = get_exp_data(frame)
        data_dicts.append(data)
        experiment_params.append(
            {
                "TMP": interpolate_signal(data["time"], data["TMP"]),
                "V_processed": interpolate_signal(data["time"], data["V_processed"]),
                "V_0": float(data["V_ret"][0]),
                "name": folder,
                "nominal_TMP": nominal_tmp,
            }
        )

    def residuals(log_parameters):
        resistance_params = decode_parameters(log_parameters)
        residual_blocks = []
        for data, exp_params, experiment_weight in zip(
            data_dicts, experiment_params, EXPERIMENT_WEIGHTS
        ):
            volume_sim, _ = simulate(
                data["time"], resistance_params, exp_params
            )
            sample_weight = np.sqrt(experiment_weight / len(data["time"]))
            residual_blocks.append(
                sample_weight * (volume_sim - data["V_ret"]) / V_SCALE
            )
        return np.concatenate(residual_blocks)

    # Optimize log-scaled parameters; bounds keep resistance and exponent positive
    # and avoid extreme power-law shapes unsupported by the measured throughput.
    # For exponent=1, matching the initial slope of the previous exponential
    # fit suggests R_growth ~= alpha * R_max * V_REFERENCE.
    initial = np.log([0.043, 0.15, 3.0])
    initial = np.log([7.45237e+10/1e12, 1.53809e+11/1e12, 3.35279])
    lower_bounds = np.log([0.005, 0.005, 0.15])
    upper_bounds = np.log([5.0, 20.0, 4.0])
    fit = least_squares(
        residuals,
        initial,
        bounds=(lower_bounds, upper_bounds),
        x_scale="jac",
        diff_step=1e-3,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=300,
        verbose=1,
    )
    optimal = decode_parameters(fit.x)
    params_path = Path(__file__).with_name("optimal_power_law_params.json")
    with params_path.open("w", encoding="utf-8") as params_file:
        json.dump(optimal, params_file, indent=2)
        params_file.write("\n")

    print("\nFitted unbounded power-law resistance parameters")
    print(f"R_0:       {optimal['R_0']:.6g} 1/cm")
    print(f"R_growth:  {optimal['R_growth']:.6g} 1/cm at {V_REFERENCE:g} mL processed")
    print(f"exponent:  {optimal['exponent']:.6g}")
    print(f"cost:      {fit.cost:.6g}")
    print(f"Saved optimal parameter dict to {params_path}")
    residual_figure = plot_pairwise_residuals(
        data_dicts, fit.x, lower_bounds, upper_bounds
    )
    residual_plot_path = Path(__file__).with_name("power_law_pairwise_residuals.png")
    residual_figure.savefig(residual_plot_path, dpi=180)
    print(f"Saved pairwise residual plots to {residual_plot_path}")

    for data, exp_params in zip(data_dicts, experiment_params):
        time_grid = np.linspace(0, data["time"][0] + 500, 1000)
        time_sim, volume_sim, concentration_sim, flow_sim = simulate(
            time_grid, optimal, exp_params, return_full=True
        )
        
        fig, axes = plt.subplots(nrows=3, sharex=True, figsize=(10, 9))
        axes[0].plot(data["time"], data["V_ret"], "--", label="Measured retentate volume")
        axes[0].plot(time_sim, volume_sim, label="Simulated retentate volume")
        axes[0].set_ylabel("Volume [mL]")
        axes[0].legend()

        axes[1].plot(data["time"], data["Q_perm"], "--", label="Measured permeate flow")
        axes[1].plot(time_sim, flow_sim, label="Simulated permeate flow")
        axes[1].set_ylabel("Permeate flow [mL/min]")
        axes[1].legend()

        axes[2].plot(data["time"], data["TMP"], label="Measured TMP")
        axes[2].set_ylabel("TMP [bar]")
        axes[2].set_xlabel("Time [min]")
        axes[2].legend()
        fig.suptitle(
            f"{exp_params['name']} (nominal TMP {exp_params['nominal_TMP']:g} bar)\n"
            f"R₀={optimal['R_0']:.3g}, R_growth={optimal['R_growth']:.3g}, "
            f"n={optimal['exponent']:.3g}"
        )
        fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
