# Turbofan Engine RUL Prediction (PyTorch + TensorFlow)

![CI](https://github.com/sm-nasim/turbofan-rul/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Remaining-useful-life (RUL) prediction for turbofan engines from multivariate sensor data
(NASA C-MAPSS), with matched implementations in **PyTorch** and **TensorFlow/Keras**.

## What's inside

- Shared data pipeline: RUL labels, per-flight-condition normalisation, sliding windows
- 1D-CNN, LSTM and Transformer, each written in both frameworks
- Uncertainty estimates (MC-dropout, deep ensembles, calibration)
- Export to ONNX and TFLite, a Gradio demo app, tests and CI

![Results](reports/figures/rmse_comparison.png)

- The LSTM worked best on all four subsets (test RMSE about 13-15 cycles).
- With the same architecture and several random seeds, the two frameworks reached the same accuracy.
- Uncalibrated uncertainty intervals were too narrow; calibrating them on validation data fixed this.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
python scripts/download_data.py      # NASA data (~12 MB, not stored in this repo)
python scripts/run_benchmark.py      # train all models
python scripts/make_figures.py
pytest -q
python app/app.py                    # demo at http://127.0.0.1:7860
```

## Data

NASA C-MAPSS turbofan degradation data (public U.S. Government dataset), downloaded from
[data.nasa.gov](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) by the script above.
Citation: A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set",
NASA Ames Prognostics Data Repository.

Code licence: [MIT](LICENSE).
