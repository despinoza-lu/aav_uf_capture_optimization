"""Fit a linear resistance model to the UF experiments.

Resistance law:
    R_f = R_0 + alpha * V_processed

TMP, processed volume, and permeate-flow observations are prepared from the
experimental data files.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import least_squares

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["font.family"] = "Times New Roman"

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "UF_Experiments"
DEFAULT_FIGURE_DIR = ROOT / "figures"
EXPERIMENTS = (
    ("UF_Opt_Model_1_5TMPSP_20260907", 1.5),
    ("UF_Opt_Model_2_0_TMPSP_20260910_Part1", 2.0),
)
# Relative influence of each experiment in the volume-only least-squares fit.
# Residuals are normalized by sqrt(number of samples), so each weight controls
# the total squared-error contribution of that experiment.
EXPERIMENT_WEIGHTS = (1.0, 1.0)

C_0 = 8.3e11  # capsids/mL
AREA = 50.0  # cm^2
MU = 1.753e-10  # bar min, water at 18 degrees C
V_SCALE = 500.0  # mL
R_0_SCALE = 1e12
ALPHA_SCALE = 1e9


def load_fitted_parameters():
    """Load fit parameters saved by this script."""
    params_path = ROOT / "optimal_linear_resistance_params.json"
    if not params_path.is_file():
        raise FileNotFoundError(
            f"Fitted parameters not found at {params_path}; "
            "run fit_uf_resistance_model.py first."
        )
    with params_path.open(encoding="utf-8") as file:
        return json.load(file)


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


def linear_resistance_flux(t, y, params):
    """Calculate flux from linear resistance and processed-volume history."""
    if params.get("use_simulated_processed_volume", False):
        processed_volume = max(params["V_0"] - y[0], 0.0)
    else:
        processed_volume = max(params["V_processed"](t), 0.0)
    resistance = params["R_0"] + params["alpha"] * processed_volume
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
        flux = linear_resistance_flux(t, state, params)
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
                linear_resistance_flux(t, [v, c], params) * AREA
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
            linear_resistance_flux(t, [v, c], params) * AREA
            for t, v, c in zip(time, volume, concentration)
        ]
    )
    return volume, permeate_flow


def decode_parameters(log_parameters):
    """Map optimizer log-coordinates to positive linear-model parameters."""
    return {
        "R_0": np.exp(log_parameters[0]) * R_0_SCALE,
        "alpha": np.exp(log_parameters[1]) * ALPHA_SCALE,
    }


def predict_volume_from_measured_inputs(data, resistance_params):
    """Predict volume by integrating flux over measured TMP and throughput."""
    processed_volume = np.maximum(data["V_processed"], 0.0)
    resistance = resistance_params["R_0"] + resistance_params["alpha"] * processed_volume
    permeate_flow = (
        AREA * np.maximum(data["TMP"], 0.0) / (MU * resistance)
    )
    return data["V_ret"][0] - cumulative_trapezoid(
        permeate_flow, data["time"], initial=0.0
    )


def plot_pairwise_residuals(data_dicts, optimal_log_parameters, bounds):
    """Plot volume RMSE over R_0 and alpha for each run and the pooled data."""
    grid_size = 15
    r0_values = np.geomspace(
        np.exp(bounds[0][0]) * R_0_SCALE,
        np.exp(bounds[1][0]) * R_0_SCALE,
        grid_size,
    )
    alpha_values = np.geomspace(
        np.exp(bounds[0][1]) * ALPHA_SCALE,
        np.exp(bounds[1][1]) * ALPHA_SCALE,
        grid_size,
    )
    r0_grid, alpha_grid = np.meshgrid(r0_values, alpha_values)
    costs = np.empty((len(data_dicts) + 1, grid_size, grid_size))

    for alpha_index, alpha in enumerate(alpha_values):
        for r0_index, r0 in enumerate(r0_values):
            params = {"R_0": r0, "alpha": alpha}
            weighted_squared_errors = []
            for run_index, data in enumerate(data_dicts):
                prediction = predict_volume_from_measured_inputs(data, params)
                squared_error = (prediction - data["V_ret"]) ** 2
                costs[run_index, alpha_index, r0_index] = np.sqrt(
                    np.mean(squared_error)
                )
                weighted_squared_errors.append(
                    EXPERIMENT_WEIGHTS[run_index] * np.mean(squared_error)
                )
            costs[-1, alpha_index, r0_index] = np.sqrt(
                np.sum(weighted_squared_errors) / np.sum(EXPERIMENT_WEIGHTS)
            )

    figure, axes = plt.subplots(
        nrows=1,
        ncols=len(data_dicts) + 1,
        figsize=(15, 5),
        constrained_layout=True,
        squeeze=False,
    )
    titles = [f"{tmp:g} bar" for _, tmp in EXPERIMENTS] + ["Weighted pooled"]
    optimal = decode_parameters(optimal_log_parameters)
    for panel_index, axis in enumerate(axes[0]):
        values = costs[panel_index]
        contour = axis.contourf(
            r0_grid,
            alpha_grid,
            np.log10(np.maximum(values, 1e-6)),
            levels=24,
            cmap="viridis",
        )
        axis.contour(
            r0_grid,
            alpha_grid,
            np.log10(np.maximum(values, 1e-6)),
            levels=8,
            colors="white",
            linewidths=0.45,
            alpha=0.75,
        )
        axis.scatter(
            optimal["R_0"],
            optimal["alpha"],
            marker="x",
            color="red",
            s=55,
            linewidths=1.8,
            label="Joint fit",
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel(r"R$_0$ [1/cm]")
        axis.set_ylabel("alpha [1/(cm mL)]")
        axis.set_title(f"{titles[panel_index]}: volume RMSE")
        axis.legend(loc="best", fontsize="small")
        figure.colorbar(contour, ax=axis, label=r"log$_{10}$ RMSE [mL]")
    return figure


def main(output_dir=DEFAULT_FIGURE_DIR, show=True):
    data_dicts = [
        get_exp_data(pd.read_csv(DATA_PATH / folder / "data.csv"))
        for folder, _ in EXPERIMENTS
    ]

    def residuals(log_parameters):
        resistance_params = decode_parameters(log_parameters)
        residual_blocks = []
        for data, experiment_weight in zip(data_dicts, EXPERIMENT_WEIGHTS):
            experiment_params = {
                "TMP": interpolate_signal(data["time"], data["TMP"]),
                "V_processed": interpolate_signal(
                    data["time"], data["V_processed"]
                ),
                "V_0": float(data["V_ret"][0]),
            }
            volume_sim, _ = simulate(
                data["time"], resistance_params, experiment_params
            )
            sample_weight = np.sqrt(experiment_weight / len(data["time"]))
            residual_blocks.append(
                sample_weight * (volume_sim - data["V_ret"]) / V_SCALE
            )
        return np.concatenate(residual_blocks)

    initial = np.log([0.05, 1.3])
    lower_bounds = np.log([0.005, 0.005])
    upper_bounds = np.log([5.0, 20.0])
    bounds = (lower_bounds, upper_bounds)
    fit = least_squares(
        residuals,
        initial,
        bounds=bounds,
        x_scale="jac",
        diff_step=1e-4,
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-8,
        max_nfev=300,
        verbose=1,
    )
    optimal = decode_parameters(fit.x)
    params_path = ROOT / "optimal_linear_resistance_params.json"
    with params_path.open("w", encoding="utf-8") as params_file:
        json.dump(optimal, params_file, indent=2)
        params_file.write("\n")

    print("\nFitted linear resistance parameters")
    print(f"R_0:    {optimal['R_0']:.6g} 1/cm")
    print(f"alpha:  {optimal['alpha']:.6g} 1/(cm mL)")
    print(f"cost:      {fit.cost:.6g}")
    print(f"Saved optimal parameter dict to {params_path}")
    residual_figure = plot_pairwise_residuals(data_dicts, fit.x, bounds)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    residual_plot_path = output_dir / "linear_resistance_pairwise_residuals.png"
    residual_figure.savefig(residual_plot_path, dpi=180)
    print(f"Saved pairwise residual plots to {residual_plot_path}")

    for data, (_, nominal_tmp) in zip(data_dicts, EXPERIMENTS):
        experiment_params = {
            "TMP": interpolate_signal(data["time"], data["TMP"]),
            "V_processed": interpolate_signal(data["time"], data["V_processed"]),
            "V_0": float(data["V_ret"][0]),
        }
        volume_sim, flow_sim = simulate(
            data["time"], optimal, experiment_params
        )
        volume_error = volume_sim - data["V_ret"]
        print(
            f"{nominal_tmp:g} bar: volume RMSE="
            f"{np.sqrt(np.mean(volume_error**2)):.3f} mL; "
            f"ending error={volume_error[-1]:.3f} mL"
        )

        fig, axes = plt.subplots(nrows=3, sharex=True, figsize=(10, 9))
        axes[0].plot(
            data["time"],
            data["V_ret"],
            "--",
            label="Measured retentate volume",
        )
        axes[0].plot(
            data["time"],
            volume_sim,
            "--",
            label="Predicted retentate volume",
        )
        axes[0].set_ylabel("Volume [mL]")
        axes[0].legend()

        axes[1].plot(
            data["time"],
            data["Q_perm"],
            "--",
            label="Measured permeate flow",
        )
        axes[1].plot(data["time"], flow_sim, label="Predicted permeate flow")
        axes[1].set_ylabel("Permeate flow [mL/min]")
        axes[1].legend()

        axes[2].plot(data["time"], data["TMP"], label="Measured TMP")
        axes[2].set_ylabel("TMP [bar]")
        axes[2].set_xlabel("Time [min]")
        axes[2].legend()
        fig.suptitle(
            f"Linear resistance model at nominal TMP {nominal_tmp:g} bar\n"
            f"R$_0$={optimal['R_0']:.3g}, alpha={optimal['alpha']:.3g}"
        )
        fig.tight_layout()
        fit_plot_path = output_dir / (
            f"linear_resistance_model_fit_{nominal_tmp:g}_bar.png"
        )
        fig.savefig(fit_plot_path, dpi=300)
        print(f"Saved fit plot to {fit_plot_path}")

    if show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit the linear UF resistance model to experimental data."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_FIGURE_DIR,
        help=f"directory for fit figures (default: {DEFAULT_FIGURE_DIR})",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="save figures without opening interactive windows",
    )
    args = parser.parse_args()
    main(output_dir=args.output_dir, show=not args.no_show)
