"""Optional XGBoost (GPU-capable) Stage-1 booster: trains, falls back to CPU, never mixes with the default model."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("xgboost")
sys.path.insert(0, str(Path(__file__).parent))
import test_learned as tl  # noqa: E402


def _cfg(cfg, gbm, device="cpu"):
    import copy

    c = copy.deepcopy(cfg)
    c["stage1"] = {"gbm": gbm, "device": device}
    return c


def test_default_booster_is_unchanged(cfg):
    from sklearn.ensemble import HistGradientBoostingClassifier

    from sotif_miner.mining.learned import _new_model

    assert cfg["stage1"]["gbm"] == "hgb" and isinstance(_new_model(0, cfg), HistGradientBoostingClassifier)


def test_xgboost_cross_validation_learns_the_signal(cfg):
    from sotif_miner.eval.autoresearch import step_auc
    from sotif_miner.mining.learned import cross_validate

    recs = tl._recs(10, 10)
    oof = cross_validate(recs, _cfg(cfg, "xgboost"), folds=4)
    assert set(oof) == {r["clip_id"] for r in recs} and step_auc(recs, oof) > 0.8


def test_gpu_request_falls_back_to_cpu_when_cuda_is_unusable(cfg):
    """This test machine has no usable GPU: asking for cuda must still train (on the CPU), not crash."""
    from sotif_miner.mining.learned import _balanced_fit, _new_model

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(400, 5)), (rng.random(400) < 0.2).astype(int)
    m = _balanced_fit(_new_model(0, _cfg(cfg, "xgboost", "cuda")), X, y)
    assert m.predict_proba(X).shape == (400, 2)


def test_cli_xgboost_model_is_separate_and_reapplies(tmp_path):
    from typer.testing import CliRunner

    from sotif_miner.cli import app

    root, run = tl._fake_nexar(tmp_path, tl._recs(8, 8))
    r = CliRunner().invoke(app, ["train-stage1", "--run", str(run), "--root", str(root), "--folds", "4",
                                 "--gbm", "xgboost", "--device", "cpu"])
    assert r.exit_code == 0, r.output
    assert (run / "stage1_model_xgb.joblib").exists() and not (run / "stage1_model.joblib").exists()
    assert json.loads((run / "stage1_cv_metrics_xgb.json").read_text())["_meta"]["gbm"] == "xgboost"
    r = CliRunner().invoke(app, ["rescore", "--run", str(run), "--model", str(run / "stage1_model_xgb.joblib"),
                                 "--out", str(tmp_path / "applied")])
    assert r.exit_code == 0 and "Re-scored 16 clips" in r.output, r.output
