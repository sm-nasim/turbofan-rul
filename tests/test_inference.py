import numpy as np
import pytest

from rul.data import Preprocessor
from rul.inference import RULPredictor
from rul.runner import get_backend, run_dir


@pytest.mark.parametrize("framework", ["pytorch", "tensorflow"])
def test_predictor_end_to_end(cfg, fake_fleet, framework, tmp_path):
    """Raw engine rows -> preprocessor -> saved model -> trajectory with uncertainty."""
    sensors, window = cfg["data"]["sensors"], cfg["data"]["window"]
    (tmp_path / "FD001").mkdir()
    Preprocessor(sensors=sensors, n_conditions=1).fit(fake_fleet).save(tmp_path / "FD001" / "preprocessor.json")

    be = get_backend(framework)
    mod = __import__("rul.torch_models" if framework == "pytorch" else "rul.tf_models", fromlist=["build_model"])
    d = run_dir(tmp_path, "FD001", framework, "cnn", 42)
    d.mkdir(parents=True)
    be.save(mod.build_model("cnn", len(sensors), window, cfg), d / f"model{be.EXT}")

    p = RULPredictor(tmp_path, "FD001", "cnn", framework, config="configs/default.yaml")
    engine = fake_fleet[fake_fleet.unit == 2]  # 55 cycles -> 26 windows
    out = p.predict(engine, mc_samples=5)
    assert len(out["mean"]) == len(out["cycle"]) == 55 - window + 1
    assert out["cycle"][-1] == 55
    assert np.all(out["lower"] <= out["mean"] + 1e-6) and np.all(out["upper"] >= out["mean"])

    last = p.predict(engine, mc_samples=5, every_cycle=False)
    assert len(last["mean"]) == 1

    with pytest.raises(ValueError):
        p.predict(fake_fleet)  # several engines at once
