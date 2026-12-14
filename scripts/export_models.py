"""Export trained models for deployment and check that the exports match the originals.

    python scripts/export_models.py --subset FD001 --model lstm

PyTorch    -> ONNX  (run with onnxruntime)
TensorFlow -> SavedModel (TF Serving) and TFLite (mobile / edge)

Writes to outputs/export/<subset>_<model>/ and reports/export.md.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

from rul.data import SUBSETS, prepare  # noqa: E402
from rul.runner import MODELS, get_backend, load_config, run_dir  # noqa: E402


def median_ms(fn, x, repeats: int = 200) -> float:
    for _ in range(20):
        fn(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e3)


def size_mb(path: Path) -> float:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    return path.stat().st_size / 1e6


def export_torch(model, x: np.ndarray, out: Path) -> tuple[Path, callable]:
    import onnxruntime as ort
    import torch

    path = out / "model.onnx"
    model.eval()
    torch.onnx.export(
        model, (torch.from_numpy(x[:1]),), str(path), input_names=["sensors"], output_names=["rul"],
        dynamic_axes={"sensors": {0: "batch"}, "rul": {0: "batch"}}, dynamo=False,
    )
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return path, lambda inp: sess.run(None, {"sensors": inp})[0].reshape(-1)


def export_tf_savedmodel(model, out: Path) -> tuple[Path, callable]:
    import tensorflow as tf

    path = out / "savedmodel"
    model.export(str(path), verbose=False)
    fn = tf.saved_model.load(str(path)).signatures["serving_default"]
    return path, lambda inp: list(fn(tf.constant(inp)).values())[0].numpy().reshape(-1)


def export_tflite(model, name: str, cfg: dict, x: np.ndarray, out: Path) -> tuple[Path, callable]:
    """Convert with built-in TFLite ops only (no Flex delegate needed on device).

    Keras 3 LSTMs run as a while-loop that the converter cannot freeze, so for the LSTM we
    build an *unrolled* twin (identical layers, loop written out over the 30 steps) and copy
    the trained weights into it. The parity check below proves the outputs are unchanged.
    """
    import tensorflow as tf

    from rul.tf_models import build_model

    window, n_feat = x.shape[1:]
    if name == "lstm":
        twin = build_model(name, n_feat, window, cfg, unroll=True)
        twin.set_weights(model.get_weights())
        model = twin
    path = out / "model.tflite"
    path.write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())

    interp = tf.lite.Interpreter(model_path=str(path))
    i_idx, o_idx = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
    interp.resize_tensor_input(i_idx, [1, window, n_feat])
    interp.allocate_tensors()

    def run(inp: np.ndarray) -> np.ndarray:
        # One engine at a time (batch of 1), the typical on-device usage.
        res = []
        for row in inp:
            interp.set_tensor(i_idx, row[None])
            interp.invoke()
            res.append(interp.get_tensor(o_idx).reshape(-1)[0])
        return np.asarray(res)

    return path, run


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="FD001", choices=SUBSETS)
    p.add_argument("--model", default="lstm", choices=MODELS)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--runs", default="outputs/runs")
    p.add_argument("--out", default="outputs/export")
    p.add_argument("--reports", default="reports")
    a = p.parse_args()

    cfg = load_config(a.config)
    seed, window = cfg["train"]["seed"], cfg["data"]["window"]
    data = prepare(a.subset, cfg)
    X = data.X_test
    out = Path(a.out) / f"{a.subset}_{a.model}"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for fw, exporters in [("pytorch", ["onnx"]), ("tensorflow", ["savedmodel", "tflite"])]:
        be = get_backend(fw)
        src = run_dir(a.runs, a.subset, fw, a.model, seed) / f"model{be.EXT}"
        model = be.load(src, a.model, data.n_features, window, cfg)
        ref = be.predict(model, X)
        rows.append({"framework": fw, "format": f"native ({be.EXT})", "size_mb": size_mb(src),
                     "max_abs_diff": 0.0, "latency_ms": be.single_sample_latency_ms(model, X)})
        for fmt in exporters:
            if fmt == "onnx":
                path, run = export_torch(model, X, out)
            elif fmt == "savedmodel":
                path, run = export_tf_savedmodel(model, out)
            else:
                path, run = export_tflite(model, a.model, cfg, X, out)
            pred = run(X)
            rows.append({"framework": fw, "format": fmt, "size_mb": size_mb(path),
                         "max_abs_diff": float(np.max(np.abs(pred - ref))), "latency_ms": median_ms(run, X[:1])})
            print(f"{fw:10s} {fmt:10s} max|diff| = {rows[-1]['max_abs_diff']:.2e} cycles  -> {path}")

    lines = [f"# Model export ({a.subset}, {a.model})", "",
             "max |diff| = largest disagreement with the original model over all test engines, in cycles of RUL.",
             "Latency = median time for one engine (batch of 1) on CPU.", "",
             "| Framework | Format | Size (MB) | max abs diff (cycles) | Latency (ms) |",
             "|---|---|---:|---:|---:|"]
    lines += [f"| {r['framework']} | {r['format']} | {r['size_mb']:.2f} | {r['max_abs_diff']:.1e} | "
              f"{r['latency_ms']:.3f} |" for r in rows]
    Path(a.reports).mkdir(exist_ok=True)
    (Path(a.reports) / "export.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
