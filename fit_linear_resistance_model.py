"""Fit R_f = R_0 + alpha * V_processed to UF retentate-volume data."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["font.family"] = "Times New Roman"

from fit_power_law_flux_model import (
    AREA,
    DATA_PATH,
    EXPERIMENTS,
    EXPERIMENT_WEIGHTS,
    MU,
    V_SCALE,
    get_exp_data,
    interpolate_signal,
    simulate,
)


R_0_SCALE = 1e12
ALPHA_SCALE = 1e9
GRID_SIZE = 15


def decode_parameters(log_parameters):
    """Convert optimizer log-coordinates to positive physical parameters."""
    return {
        "R_0": np.exp(log_parameters[0]) * R_0_SCALE,
        "alpha": np.exp(log_parameters[1]) * ALPHA_SCALE,
    }


def predict_volume(data, resistance_params):
    """Predict volume and permeate flow with the shared resistance ODE solver."""
    experiment_params = {
        "TMP": interpolate_signal(data["time"], data["TMP"]),
        "V_processed": interpolate_signal(data["time"], data["V_processed"]),
        "V_0": float(data["V_ret"][0]),
    }
    model_params = {**resistance_params, "resistance_model": "linear"}
    volume, permeate_flow = simulate(data["time"], model_params, experiment_params)
    return volume, permeate_flow


def plot_pairwise_residuals(data_dicts, weights, optimal_log_parameters, bounds):
    """Plot retentate-volume RMSE over R_0 and alpha for each run and pooled."""
    r0_values = np.geomspace(
        np.exp(bounds[0][0]) * R_0_SCALE,
        np.exp(bounds[1][0]) * R_0_SCALE,
        GRID_SIZE,
    )
    alpha_values = np.geomspace(
        np.exp(bounds[0][1]) * ALPHA_SCALE,
        np.exp(bounds[1][1]) * ALPHA_SCALE,
        GRID_SIZE,
    )
    r0_grid, alpha_grid = np.meshgrid(r0_values, alpha_values)
    costs = np.empty((len(data_dicts) + 1, GRID_SIZE, GRID_SIZE))

    for alpha_index, alpha in enumerate(alpha_values):
        for r0_index, r0 in enumerate(r0_values):
            parameters = {"R_0": r0, "alpha": alpha}
            squared_errors = []
            for run_index, data in enumerate(data_dicts):
                volume_prediction, _ = predict_volume(data, parameters)
                squared_error = (volume_prediction - data["V_ret"]) ** 2
                costs[run_index, alpha_index, r0_index] = np.sqrt(
                    np.mean(squared_error)
                )
                squared_errors.append(weights[run_index] * np.mean(squared_error))
            costs[-1, alpha_index, r0_index] = np.sqrt(
                np.sum(squared_errors) / np.sum(weights)
            )

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(data_dicts) + 1,
        figsize=(19, 5),
        constrained_layout=True,
        squeeze=False,
    )
    titles = [f"{tmp:g} bar" for _, tmp in EXPERIMENTS] + ["Weighted pooled"]
    for panel_index, ax in enumerate(axes[0]):
        values = costs[panel_index]
        contour = ax.contourf(
            r0_grid,
            alpha_grid,
            np.log10(np.maximum(values, 1e-6)),
            levels=24,
            cmap="viridis",
        )
        ax.contour(
            r0_grid,
            alpha_grid,
            np.log10(np.maximum(values, 1e-6)),
            levels=8,
            colors="white",
            linewidths=0.45,
            alpha=0.75,
        )
        ax.scatter(
            np.exp(optimal_log_parameters[0]) * R_0_SCALE,
            np.exp(optimal_log_parameters[1]) * ALPHA_SCALE,
            marker="x",
            color="red",
            s=55,
            linewidths=1.8,
            label="Joint fit",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("R_0 [1/cm]")
        ax.set_ylabel("alpha [1/(cm mL)]")
        ax.set_title(f"{titles[panel_index]}: volume RMSE")
        ax.legend(loc="best", fontsize="small")
        fig.colorbar(contour, ax=ax, label="log10 RMSE [mL]")
    return fig


def main():
    data_dicts = [
        get_exp_data(pd.read_csv(DATA_PATH / folder / "data.csv"))
        for folder, _ in EXPERIMENTS
    ]

    def residuals(log_parameters):
        resistance_params = decode_parameters(log_parameters)
        residual_blocks = []
        for data, weight in zip(data_dicts, EXPERIMENT_WEIGHTS):
            volume_prediction, _ = predict_volume(data, resistance_params)
            sample_weight = np.sqrt(weight / len(data["time"]))
            residual_blocks.append(
                sample_weight * (volume_prediction - data["V_ret"]) / V_SCALE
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

    params_path = Path(__file__).with_name("optimal_linear_resistance_params.json")
    with params_path.open("w", encoding="utf-8") as params_file:
        json.dump(optimal, params_file, indent=2)
        params_file.write("\n")

    print("\nFitted linear resistance parameters")
    print(f"R_0:    {optimal['R_0']:.6g} 1/cm")
    print(f"alpha:  {optimal['alpha']:.6g} 1/(cm mL)")
    print(f"cost:   {fit.cost:.6g}")
    print(f"Saved parameter dict to {params_path}")

    residual_figure = plot_pairwise_residuals(
        data_dicts, EXPERIMENT_WEIGHTS, fit.x, bounds
    )
    residual_plot_path = Path(__file__).with_name(
        "linear_resistance_pairwise_residuals.png"
    )
    residual_figure.savefig(residual_plot_path, dpi=180)
    print(f"Saved pairwise residual plots to {residual_plot_path}")

    for data, (folder, nominal_tmp) in zip(data_dicts, EXPERIMENTS):
        volume_prediction, flow_prediction = predict_volume(data, optimal)
        volume_error = volume_prediction - data["V_ret"]
        print(
            f"{nominal_tmp:g} bar: volume RMSE="
            f"{np.sqrt(np.mean(volume_error**2)):.3f} mL; "
            f"ending error={volume_error[-1]:.3f} mL"
        )

        prediction_color = "tab:orange"
        data_color = "tab:blue"

        fig, axes = plt.subplots(nrows=3, sharex=True, figsize=(10, 8))
        axes[0].plot(data["time"], data["V_ret"], label="Measured volume", color=data_color)
        axes[0].plot(data["time"], volume_prediction, "--", label="Predicted volume", color=prediction_color)
        axes[0].set_ylabel("Retentate volume [mL]")
        axes[0].legend()

        # axes[1].plot(data["time"], data["Q_perm"], "--", label="Derived permeate flow")
        axes[1].plot(data["time"], flow_prediction, label="Predicted permeate flow", color=prediction_color)
        axes[1].set_ylabel("Predicted permeate flow [mL/min]")
        # axes[1].legend()

        axes[2].plot(data["time"], data["TMP"], color=data_color)
        axes[2].set_ylabel("Measured TMP [bar]")
        axes[2].set_xlabel("Time [min]")
        # fig.suptitle(f"{folder}: linear resistance model ({nominal_tmp:g} bar)")
        fig.suptitle(f"Linear resistance model ({nominal_tmp:g} bar)")
        fig.tight_layout()

        fig.savefig(Path(__file__).with_name(f"linear_resistance_model_fit_{nominal_tmp:g}_bar.png"), dpi=500)
    plt.show()


if __name__ == "__main__":
    main()