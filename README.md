# Turbofan Engine RUL Prediction (PyTorch + TensorFlow)

![CI](https://github.com/sm-nasim/turbofan-rul/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An AI system that watches a jet engine's sensors and predicts **how many flights (operating cycles) it has
left before it needs maintenance**, and how confident it is in that prediction. Built in both **PyTorch** and
**TensorFlow**, and tested on NASA's public engine-degradation dataset.

![Engine health animation](reports/figures/engine_health.gif)

*Left: the engine, coloured by how far its measured internal temperatures have drifted from their healthy
level (blue = healthy, red = worn). Right: the model's live estimate of the remaining life (blue line, with
a 95% confidence band) against the true value, plus the resulting maintenance status.*

## In plain words

- **The problem:** airlines either fix engines on a fixed schedule, which wastes parts that are still good, or
  wait for warning signs, which risks failures. Knowing the *remaining useful life* (RUL) of each engine lets
  them plan maintenance at the right time.
- **What this project does:** it reads the history of 14 engine sensors (temperatures, pressures, speeds),
  learns how wear shows up in them, and predicts the remaining life of an engine it has never seen.
- **Why it can be trusted:** every prediction comes with a confidence range that was checked to contain the
  true value about 95% of the time, so a planner knows when to act and when to wait.
- **Turns predictions into decisions:** a maintenance simulator replaces each engine when the model's cautious
  (lower-bound) estimate runs low. Compared with the best fixed schedule, this cuts maintenance cost by 23–46%
  on three of the four datasets.
- **Ready to use:** the trained models are exported to lightweight formats that run in a fraction of a
  millisecond on an ordinary CPU, and a small web demo lets anyone try them.

## Key results

| What was measured | Result |
| --- | --- |
| Average prediction error (best model, FD001) | about **13–14 flights** out of engine lives of 130–360 flights |
| Confidence range covers the true value | **96–97%** of test engines (95% target) |
| PyTorch vs TensorFlow versions | same accuracy (13.9 vs 13.7 average error over 5 runs) |
| Speed of the deployed model | **0.05 ms** per engine on a CPU |
| Maintenance cost vs the best fixed schedule (FD001–FD003) | **23–46% lower**, with no unplanned failures |
| Guaranteed-coverage (conformal) intervals, 90% target | **89–97%** coverage, vs about 50% for standard dropout intervals |
| Physics-consistent training | health trend up to **39% smoother**, same accuracy |

## Monitoring a whole fleet

![Fleet health](reports/figures/fleet_health.gif)

*All 100 test engines at once. Each square is one engine with its predicted remaining life; colours show
which engines are healthy, need monitoring, or need maintenance soon.*

## Skills demonstrated

| Area | Tools and techniques |
| --- | --- |
| Deep learning | LSTM, 1D-CNN and Transformer models in **PyTorch** and **TensorFlow/Keras** |
| Data processing | time-series windowing, per-regime normalisation and clustering (pandas, scikit-learn) |
| Reliability | uncertainty quantification (MC-dropout, deep ensembles), calibration, conformal prediction |
| Decision making | cost-aware maintenance simulation, physics-consistent loss, integrated-gradients attributions |
| Deployment | ONNX Runtime, TensorFlow Lite, SavedModel, Gradio web demo |
| Software engineering | tests (pytest), continuous integration (GitHub Actions), one shared config, reproducible scripts |

## Technical details

### Problem

Each engine starts healthy, develops a fault and runs until failure. From the sensor history up to
the current cycle, predict how many operating cycles remain. Over-estimating the remaining life is
the unsafe error, so the evaluation uses RMSE together with the asymmetric PHM08 score, which
penalises late predictions more heavily than early ones.

### Dataset

| Subset | Train / test engines | Operating conditions | Fault modes |
| --- | --- | --- | --- |
| FD001 | 100 / 100 | 1 | HPC degradation |
| FD002 | 260 / 259 | 6 | HPC degradation |
| FD003 | 100 / 100 | 1 | HPC + fan degradation |
| FD004 | 248 / 249 | 6 | HPC + fan degradation |

Each record has 3 operating settings and 21 sensors per cycle. The data is downloaded by a script
and is not stored in this repository.

### Approach

- **Target:** RUL capped at 125 cycles (piece-wise linear), since early-life degradation is not observable.
- **Normalisation per operating condition:** flight regimes are identified by k-means on the operating
  settings, and each sensor is z-scored within its regime. This is essential for FD002/FD004.
- **Inputs:** 14 informative sensors in 30-cycle sliding windows. The 7 constant sensors are dropped.
- **Validation:** split by engine, not by row, to avoid leakage between training and validation.
- **Models:** 1D-CNN, LSTM and Transformer, each built with identical layer sizes in both frameworks.
- **Training:** Adam, MSE loss, early stopping on validation loss. A single YAML config is shared by both frameworks.
- **Uncertainty:** MC-dropout and deep ensembles, rescaled on validation engines so the intervals are calibrated.
- **Deployment:** ONNX (PyTorch), and SavedModel and TFLite (TensorFlow), each checked numerically against the original model.

## Detailed results

All numbers are for the best model, the **LSTM** (2 × LSTM(64), 56 k parameters), on the official test sets.

### Prediction error: test RMSE in cycles (lower is better)

| Framework | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| PyTorch | 13.9 | 14.3 | 13.4 | 14.3 |
| TensorFlow | 13.3 | 14.1 | 15.4 | 15.6 |

## Repository structure

```text
configs/default.yaml     shared hyper-parameters for both frameworks
src/rul/                 data pipeline, metrics, models, training backends, inference
scripts/                 download, train, benchmark, uncertainty, export, figures, conformal, maintenance,
                         health index, diffusion forecaster (experimental)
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
python scripts/conformal.py && python scripts/maintenance.py && python scripts/health_index.py
python scripts/make_figures.py && python scripts/make_animations.py
pytest -q
python app/app.py                                # demo at http://127.0.0.1:7860
```

## Data and licence

NASA C-MAPSS turbofan degradation data (public U.S. Government dataset), from
[data.nasa.gov](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). Citation:
A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Ames
Prognostics Data Repository. Code licence: [MIT](LICENSE).
