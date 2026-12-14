# Turbofan Engine RUL Prediction (PyTorch + TensorFlow)

![CI](https://github.com/sm-nasim/turbofan-rul/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Remaining-useful-life (RUL) prediction for turbofan engines from multivariate sensor data
(NASA C-MAPSS), with matched implementations in **PyTorch** and **TensorFlow/Keras**.

![Engine health animation](reports/figures/engine_health.gif)

*Left: turbofan gas path coloured by the measured drift of the station temperatures (T24, T30, T50) from
the engine's healthy baseline, interpolated between stations. Right: live RUL prediction with its 95%
uncertainty band against the true remaining life.*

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
- **Training:** Adam, MSE loss, early stopping on validation loss. A single YAML config is shared by both frameworks.
- **Uncertainty:** MC-dropout and deep ensembles, rescaled on validation engines so the intervals are calibrated.
- **Deployment:** ONNX (PyTorch), and SavedModel and TFLite (TensorFlow), each checked numerically against the original model.

## Models

| Model | Architecture | Parameters |
| --- | --- | --- |
| 1D-CNN | 3 × Conv1D (32-64-64) → dense 64 | 148 k |
| LSTM | 2 × LSTM(64) → dense 32 | 56 k |
| Transformer | 2 pre-norm encoder blocks, 4 heads, d=64, learned positions | 72 k |

Each architecture is implemented twice ([torch_models.py](src/rul/torch_models.py),
[tf_models.py](src/rul/tf_models.py)) with identical layer sizes, and tests confirm the parameter counts match.

## Results

Test RMSE in cycles (PyTorch / TensorFlow), single seed:

| Model | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| 1D-CNN | 15.1 / 15.9 | 15.6 / 16.2 | 14.2 / 15.6 | 16.8 / 18.5 |
| **LSTM** | **13.9 / 13.3** | **14.3 / 14.1** | **13.4 / 15.4** | **14.3 / 15.6** |
| Transformer | 19.4 / 18.9 | 15.1 / 18.7 | 18.1 / 20.5 | 15.8 / 17.9 |

![Results](reports/figures/rmse_comparison.png)

![Fleet health](reports/figures/fleet_health.gif)

*Predicted health (RUL / 125) of all 100 FD001 test engines, cycle by cycle.*

- **LSTM** is the most accurate model on every subset, in both frameworks.
- **Framework parity:** across 5 seeds, the FD001 LSTM scores 13.88 ± 0.51 (PyTorch) vs 13.69 ± 0.53
  (TensorFlow). Single-run gaps come from seeds and different default initialisers.
- **Uncertainty:** raw MC-dropout/ensemble intervals cover only about 77% of test engines at a 95% target.
  Calibration on validation engines raises this to 96-97%.
- **Deployment:** the exported models match the originals to < 1e-4 cycles, with 0.05 ms (ONNX Runtime)
  and 0.14 ms (TFLite) latency per engine on CPU.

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
