"""Compare capture-column residence times at a fixed TMP."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fit_uf_resistance_model import (
    DEFAULT_FIGURE_DIR,
    load_fitted_parameters,
    simulate,
)


INITIAL_RETENTATE_VOLUME_ML = 500.0
CAPTURE_VOLUME_ML = 1.0
VOLUME_FLOOR_ML = 10.0
SIMULATION_END_TIME_MIN = 200.0
NUMBER_OF_TIME_POINTS = 1000


def main(args):
    if not args.residence_times_min or any(
        residence_time <= 0 for residence_time in args.residence_times_min
    ):
        raise ValueError("Provide one or more positive capture residence times.")
    if args.tmp_bar < 0:
        raise ValueError("TMP must be non-negative.")

    resistance_params = load_fitted_parameters()
    filtration_times = np.linspace(
        SIMULATION_END_TIME_MIN / 8,
        SIMULATION_END_TIME_MIN * 2,
        100,
    )
    uf_elapsed_times = np.empty_like(filtration_times)
    final_volumes = np.empty_like(filtration_times)
    for index, filtration_time in enumerate(filtration_times):
        time = np.linspace(0.0, filtration_time, NUMBER_OF_TIME_POINTS)
        experiment_params = {
            "TMP": lambda _time: args.tmp_bar,
            "V_0": INITIAL_RETENTATE_VOLUME_ML,
            "use_simulated_processed_volume": True,
        }
        simulated_time, volume, _, _ = simulate(
            time,
            resistance_params,
            experiment_params,
            return_full=True,
            volume_floor=VOLUME_FLOOR_ML,
        )
        uf_elapsed_times[index] = simulated_time[-1]
        final_volumes[index] = volume[-1]

    figure, axis = plt.subplots(figsize=(9, 6))
    for residence_time in args.residence_times_min:
        capture_flow_rate = CAPTURE_VOLUME_ML / residence_time
        total_times = uf_elapsed_times + final_volumes / capture_flow_rate
        minimum_index = np.argmin(total_times)
        axis.plot(
            filtration_times,
            total_times,
            label=f"RTD {residence_time:g} min",
        )
        axis.scatter(
            filtration_times[minimum_index],
            total_times[minimum_index],
            marker="o",
            s=30,
        )
    axis.set_xlabel("UF filtration time [min]")
    axis.set_ylabel("Total time [min]")
    axis.set_title(f"Total time vs. UF time at TMP={args.tmp_bar:g} bar")
    axis.grid(True, alpha=0.3)
    axis.legend(title="Capture column")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300)
    print(f"Saved RTD screening plot to {args.output}")
    if args.show:
        plt.show()
    else:
        plt.close(figure)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Screen capture-column RTDs at a fixed TMP."
    )
    parser.add_argument(
        "--residence-times-min",
        type=float,
        nargs="+",
        default=(3.0, 2.0, 1.0),
        metavar="MIN",
        help="one or more capture residence times in min (default: 3 2 1)",
    )
    parser.add_argument(
        "--tmp-bar",
        type=float,
        default=1.75,
        help="fixed TMP in bar (default: 1.75)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FIGURE_DIR / "capture_rtd_screen.png",
        help="output image path",
    )
    parser.add_argument("--no-show", action="store_false", dest="show")
    parser.set_defaults(show=True)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
