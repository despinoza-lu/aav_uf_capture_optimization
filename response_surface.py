"""Explore total capture-plus-UF time over TMP and UF filtration time."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fit_uf_resistance_model import (
    DEFAULT_FIGURE_DIR,
    load_fitted_parameters,
    simulate,
)


def evaluate_total_time(
    filtration_time,
    tmp,
    initial_volume,
    time_points,
    volume_floor,
    capture_flow_rate,
    resistance_params,
):
    time = np.linspace(0.0, filtration_time, time_points)
    experiment_params = {
        "TMP": lambda _time: tmp,
        "V_0": initial_volume,
        "use_simulated_processed_volume": True,
    }
    simulated_time, volume, _, _ = simulate(
        time,
        resistance_params,
        experiment_params,
        return_full=True,
        volume_floor=volume_floor,
    )
    return simulated_time[-1] + volume[-1] / capture_flow_rate


def main(args):
    if args.tmp_span_bar[0] < 0 or args.tmp_span_bar[1] <= args.tmp_span_bar[0]:
        raise ValueError("TMP span must be non-negative and increasing.")
    if args.capture_column_residence_time_min <= 0 or args.capture_volume_ml <= 0:
        raise ValueError("Capture residence time and volume must be positive.")
    capture_flow_rate = args.capture_flow_rate_ml_min
    if capture_flow_rate is None:
        capture_flow_rate = (
            args.capture_volume_ml / args.capture_column_residence_time_min
        )
    if capture_flow_rate <= 0:
        raise ValueError("Capture flow rate must be positive.")
    if args.initial_retentate_volume_ml <= 0:
        raise ValueError("Initial retentate volume must be positive.")
    if not 0 < args.volume_floor_ml < args.initial_retentate_volume_ml:
        raise ValueError(
            "Volume floor must be positive and less than initial retentate volume."
        )
    if args.end_time_min <= 0 or args.time_points < 2:
        raise ValueError("End time must be positive and time points must be at least 2.")
    if args.surface_points < 2:
        raise ValueError("Surface points must be at least 2.")

    resistance_params = load_fitted_parameters()
    tmp_values = np.linspace(*args.tmp_span_bar, args.surface_points)
    filtration_times = np.linspace(args.end_time_min / 8, args.end_time_min, 100)
    total_times = np.empty((len(tmp_values), len(filtration_times)))
    for tmp_index, tmp in enumerate(tmp_values):
        for time_index, filtration_time in enumerate(filtration_times):
            total_times[tmp_index, time_index] = evaluate_total_time(
                filtration_time,
                tmp,
                args.initial_retentate_volume_ml,
                args.time_points,
                args.volume_floor_ml,
                capture_flow_rate,
                resistance_params,
            )

    figure, axis = plt.subplots(figsize=(9, 6))
    contour = axis.contourf(
        tmp_values,
        filtration_times,
        total_times.T,
        levels=24,
        cmap="viridis",
    )
    figure.colorbar(contour, ax=axis, label="Total time [min]")
    minimum_index = np.unravel_index(np.argmin(total_times), total_times.shape)
    axis.scatter(
        tmp_values[minimum_index[0]],
        filtration_times[minimum_index[1]],
        color="white",
        edgecolor="black",
        marker="*",
        s=120,
        label="Minimum",
    )
    axis.set_xlabel("TMP [bar]")
    axis.set_ylabel("UF filtration time [min]")
    axis.set_title(
        "Total time response surface "
        f"(capture flow {capture_flow_rate:g} mL/min)"
    )
    axis.legend()
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300)
    print(f"Saved response-surface contour to {args.output}")
    if args.show:
        plt.show()
    else:
        plt.close(figure)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Plot total capture-plus-UF time over TMP and UF time."
    )
    parser.add_argument(
        "--capture-column-residence-time-min",
        type=float,
        default=3.0,
        help="capture-column residence time (default: 3 min)",
    )
    parser.add_argument(
        "--capture-flow-rate-ml-min",
        type=float,
        default=None,
        help="capture flow; by default derived as capture volume / residence time",
    )
    parser.add_argument(
        "--capture-volume-ml",
        type=float,
        default=1.0,
        help="capture-column volume (default: 1 mL)",
    )
    parser.add_argument(
        "--tmp-span-bar",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(1.5, 2.7),
        help="inclusive TMP range in bar (default: 1.5 2.7)",
    )
    parser.add_argument(
        "--volume-floor-ml",
        type=float,
        default=10.0,
        help="minimum retentate volume in mL (default: 10)",
    )
    parser.add_argument(
        "--initial-retentate-volume-ml",
        type=float,
        default=500.0,
        help="initial retentate volume in mL (default: 500)",
    )
    parser.add_argument(
        "--end-time-min",
        type=float,
        default=200.0,
        help="maximum UF filtration time explored in min (default: 200)",
    )
    parser.add_argument(
        "--time-points",
        type=int,
        default=1000,
        help="simulation time points per UF run (default: 1000)",
    )
    parser.add_argument(
        "--surface-points",
        type=int,
        default=100,
        help="number of TMP values in the contour (default: 100)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FIGURE_DIR / "response_surface.png",
        help="output image path",
    )
    parser.add_argument("--no-show", action="store_false", dest="show")
    parser.set_defaults(show=True)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
