# Turbofan Engine RUL Prediction (PyTorch + TensorFlow)

![CI](https://github.com/sm-nasim/turbofan-rul/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Predictive maintenance for aircraft engines: deep-learning models read an engine's sensor history and
estimate how many flights it has left before failure, together with a calibrated uncertainty band.
Every model is implemented twice, in **PyTorch** and **TensorFlow/Keras**, and trained on the NASA C-MAPSS
turbofan run-to-failure dataset.

![Engine health animation](reports/figures/engine_health.gif)

*Left: the engine's core gas path coloured by how far the measured temperatures at stations T24, T30 and
T50 have drifted from their healthy level (values between stations are interpolated). Right: the live
remaining-useful-life (RUL) estimate with its 95% band against the true value, plus a maintenance status.*

## About this project

Unexpected engine failures are costly and unsafe, while replacing parts too early wastes useful life.
This project builds the full prognostics pipeline that sits between those two extremes:

- **Data pipeline:** cleaning, normalising per flight regime, and windowing the raw sensor streams of hundreds of engines.
- **Models:** 1D-CNN, LSTM and Transformer RUL predictors, built identically in both frameworks.
- **Uncertainty:** each prediction comes with a calibrated confidence interval, so a maintenance planner knows how far to trust it.
- **Deployment:** models exported to ONNX and TFLite for fast CPU or edge inference, plus a small interactive demo app.
- **Engineering:** one shared config, tests and CI, and fully scripted reproduction from the raw data.

## Problem

Each engine starts healthy, develops a fault and runs until failure. From the sensor history up to
the current cycle, predict how many operating cycles remain. Over-estimating the remaining life is
the unsafe error, so the evaluation uses RMSE together with the asymmetric PHM08 score, which
penalises late predictions more heavily than early ones.

## Dataset

| Subset | Train / test engines | Operating conditions | Fault modes |
| --- | --- | --- | --- |
| FD001 | 100 / 100 | 1 | HPC degradation |
| FD002 | 260 / 259 | 6 | HPC degradation |
| FD003 | 100 / 100 | 1 | HPC + fan degradation |
| FD004 | 248 / 249 | 6 | HPC + fan degradation |

Each record has 3 operating settings and 21 sensors per cycle. The data is downloaded by a script
and is not stored in this repository.

## Approach

- **Target:** RUL capped at 125 cycles (piece-wise linear), since early-life degradation is not observable.
- **Normalisation per operating condition:** flight regimes are identified by k-means on the operating
  settings, and each sensor is z-scored within its regime. This is essential for FD002/FD004.
- **Inputs:** 14 informative sensors in 30-cycle sliding windows. The 7 constant sensors are dropped.
- **Validation:** split by engine, not by row, to avoid leakage between training and validation.
- **Models:** 1D-CNN, LSTM and Transformer, each built with identical layer sizes in both frameworks.
- **Training:** Adam, MSE loss, early stopping on validation loss. A single YAML config is shared by both frameworks.
- **Uncertainty:** MC-dropout and deep ensembles, rescaled on validation engines so the intervals are calibrated.
- **Deployment:** ONNX (PyTorch), and SavedModel and TFLite (TensorFlow), each checked numerically against the original model.

## Results

All numbers are for the best model, the **LSTM** (2 × LSTM(64), 56 k parameters), on the official test sets.

### Prediction error: test RMSE in cycles (lower is better)

| Framework | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| PyTorch | 13.9 | 14.3 | 13.4 | 14.3 |
| TensorFlow | 13.3 | 14.1 | 15.4 | 15.6 |

### Fleet-wide health tracking

![Fleet health](reports/figures/fleet_health.gif)

*Predicted health (RUL / 125) of all 100 FD001 test engines, cycle by cycle.*

### Highlights

| | Result |
| --- | --- |
| Framework parity (FD001, 5 seeds) | 13.88 ± 0.51 (PyTorch) vs 13.69 ± 0.53 (TensorFlow) |
| Calibrated 95% uncertainty interval | 96–97% of test engines covered |
| Exported models (ONNX, TFLite) | match the originals to < 1e-4 cycles |
| CPU inference latency per engine | 0.05 ms (ONNX Runtime), 0.14 ms (TFLite) |

## Repository structure

```text
configs/default.yaml     shared hyper-parameters for both frameworks
src/rul/                 data pipeline, metrics, models, training backends, inference
scripts/                 download, train, benchmark, uncertainty, export, figures
app/app.py               Gradio demo (both frameworks side by side)
tests/                   pytest suite on synthetic data (runs in CI)
```

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
python scripts/download_data.py                  # NASA C-MAPSS (~12 MB)
python scripts/train.py --framework pytorch --model lstm --subset FD001   # one model
python scripts/run_benchmark.py                  # 4 subsets x 3 models x 2 frameworks
python scripts/uncertainty.py && python scripts/export_models.py
python scripts/make_figures.py && python scripts/make_animations.py
pytest -q
python app/app.py                                # demo at http://127.0.0.1:7860
```

## Data and licence

NASA C-MAPSS turbofan degradation data (public U.S. Government dataset), from
[data.nasa.gov](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). Citation:
A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Ames
Prognostics Data Repository. Code licence: [MIT](LICENSE).
