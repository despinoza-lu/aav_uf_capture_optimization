# AAV UF capture-time optimization

This repository contains a linear ultrafiltration (UF) resistance fit and
two capture-time studies. The model combines measured transmembrane pressure
(TMP) and feed throughput with a simulated retentate-volume trajectory. The
capture-time objective is

```text
total time = simulated UF time + final retentate volume / capture flow rate
```

The capture calculation assumes a constant capture flow rate. It is a
comparative process-time model, not a chromatographic yield or binding model.

## Requirements

Python 3 with NumPy, SciPy, pandas, and Matplotlib is required:

```bash
python -m pip install numpy scipy pandas matplotlib
```

Run commands from the repository root. Start with the fit; the two study
scripts use the fitted parameter file it creates.

## 1. Fit the UF resistance model

```bash
python fit_uf_resistance_model.py
```

This jointly fits the retentate-volume observations from the configured 1.5
and 2.0 bar experiments in `data/UF_Experiments/`. The resistance model is

```text
R_f = R_0 + alpha * V_processed
```

It saves `optimal_linear_resistance_params.json` in the repository root and
writes fit-comparison figures and pairwise residual surfaces to `figures/`.
The comparison figures show measured and fitted retentate volume, measured
and fitted permeate flow, and measured TMP. To choose another figure directory
or run without opening plot windows:

```bash
python fit_uf_resistance_model.py --output-dir results --no-show
```

## 2. Explore the response surface

```bash
python response_surface.py
```

This writes `figures/response_surface.png`, a contour of total capture-plus-UF
time over TMP and UF filtration time. Its command-line options and defaults
are:

| Option | Default |
| --- | ---: |
| `--capture-column-residence-time-min` | 3 min |
| `--capture-flow-rate-ml-min` | Derived as capture volume / residence time (1/3 mL/min) |
| `--capture-volume-ml` | 1 mL |
| `--tmp-span-bar MIN MAX` | 1.5 2.7 bar |
| `--volume-floor-ml` | 10 mL |
| `--initial-retentate-volume-ml` | 500 mL |
| `--end-time-min` | 200 min |
| `--time-points` | 1000 |
| `--surface-points` | 100 TMP values |
| `--output` | `figures/response_surface.png` |

For example:

```bash
python response_surface.py \
  --capture-column-residence-time-min 2.5 \
  --capture-volume-ml 1.2 \
  --tmp-span-bar 1.2 2.4 \
  --volume-floor-ml 15 \
  --initial-retentate-volume-ml 450 \
  --end-time-min 240 \
  --time-points 800 \
  --no-show
```

Unless `--capture-flow-rate-ml-min` is supplied, flow is calculated from
capture volume and residence time. Supplying a flow rate overrides that
derived value. The UF-time axis spans one-eighth of the maximum end time
through the maximum end time.

## 3. Screen capture residence times

```bash
python screen_capture_rtd.py
```

This compares total-time curves for capture residence times of 3, 2, and
1 minute at a fixed TMP of 1.75 bar. It writes
`figures/capture_rtd_screen.png`. Set different residence times and TMP with:

```bash
python screen_capture_rtd.py \
  --residence-times-min 4 2.5 1 \
  --tmp-bar 2.0 \
  --output results/rtd_screen.png \
  --no-show
```

The screening calculation uses a 1 mL capture volume, so capture flow for
each curve is capture volume divided by residence time. The UF trajectory
uses the fitted linear-resistance parameters, a 500 mL initial retentate volume,
a 10 mL volume floor, and 1000 simulation time points.

Use `--help` with any script to see all available options.
