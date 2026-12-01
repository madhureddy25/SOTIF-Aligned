"""The faster Stage-1 code must give exactly the same numbers as the original step-by-step code."""

import copy

import numpy as np
import pytest

from sotif_miner.mining.learned import (
    NAMES,
    _balanced_fit,
    _new_model,
    build_dataset,
    cross_validate,
    design_matrix,
    offsets_for,
    zscores,
)
from sotif_miner.mining.scorer import FEATURES


def _zscores_reference(feats, cfg, names):
    """The original per-step loop, kept verbatim as the oracle."""
    m = cfg["mining"]
    step_s = m["step_s"]
    base_n = max(2, int(round(m.get("baseline_s", 10.0) / step_s)))
    warm_n = int(round(m.get("warmup_s", 2.0) / step_s))
    gap = max(0, int(round(m.get("baseline_gap_s", 0.5) / step_s)))
    X = np.array([[f.get(n, 0.0) for n in names] for f in feats], dtype=float)
    Z = np.full_like(X, np.nan)
    for k in range(len(X)):
        ref = X[max(0, k - gap - base_n):max(0, k - gap)]
        if k < warm_n or len(ref) < 2:
            continue
        med = np.median(ref, axis=0)
        mad = np.median(np.abs(ref - med), axis=0) * 1.4826
        floors = np.array([FEATURES[n][2] for n in names])
        dirs = np.array([FEATURES[n][1] for n in names])
        Z[k] = dirs * (X[k] - med) / np.maximum(mad, floors)
    return np.clip(Z, -20, 20)


def _feats(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.3, 0.1, (n, len(NAMES)))
    X[::7, 3] = 0.3                                     # ties, as real features have
    return [{"t": k * 0.5, **dict(zip(NAMES, map(float, X[k]), strict=True))} for k in range(n)]


@pytest.mark.parametrize("n", [1, 3, 4, 5, 20, 21, 22, 23, 40, 81])
@pytest.mark.parametrize("gap_s", [0.0, 0.5, 1.5])
def test_vectorised_zscores_match_the_loop(cfg, n, gap_s):
    c = copy.deepcopy(cfg)
    c["mining"]["baseline_gap_s"] = gap_s
    f = _feats(n, seed=n)
    new, ref = zscores(f, c, NAMES), _zscores_reference(f, c, NAMES)
    assert new.shape == ref.shape
    np.testing.assert_allclose(new, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_empty_clip_never_reaches_zscores(cfg):
    assert design_matrix([], cfg, offsets_for(False), NAMES).shape == (0, 0)


def test_cross_validate_matches_per_fold_rebuild(cfg):
    """Building each clip's design matrix once must equal rebuilding it in every fold (the old code path)."""
    recs = [{"clip_id": f"c{i}", "positive": i % 2 == 0, "event_s": 21.0 if i % 2 == 0 else None,
             "alert_s": 20.0 if i % 2 == 0 else None, "features": _feats(60, seed=100 + i)} for i in range(10)]
    names = NAMES[:12]
    new = cross_validate(recs, cfg, False, 5, seed=3, names=names)
    offsets = offsets_for(False)
    strata = np.array([1 if r["positive"] else 0 for r in recs])
    idx = np.arange(len(recs))
    rng = np.random.default_rng(3)
    order = np.concatenate([rng.permutation(idx[strata == 1]), rng.permutation(idx[strata == 0])])
    fold_of = np.empty(len(recs), dtype=int)
    fold_of[order] = np.arange(len(order)) % 5
    for f in range(5):
        X, y, _ = build_dataset([recs[i] for i in idx if fold_of[i] != f], cfg, offsets, names)
        m = _balanced_fit(_new_model(3), X, y)
        for i in idx[fold_of == f]:
            old = m.predict_proba(design_matrix(recs[i]["features"], cfg, offsets, names))[:, 1]
            np.testing.assert_allclose(new[recs[i]["clip_id"]], old, rtol=0, atol=0)


def test_parallel_refeature_writes_identical_clips(tmp_path, cfg):
    from typer.testing import CliRunner

    from sotif_miner.cli import app
    from sotif_miner.io.video import ArraySource
    from sotif_miner.mining.runner import run_perception, save_log
    from sotif_miner.perception.detector import ScriptedDetector
    from sotif_miner.perception.embed import TinyEmbedder
    from sotif_miner.perception.tracking import CMCSort
    from sotif_miner.synth.clips import render, scenarios

    run = tmp_path / "run"
    t = cfg["tracker"]
    for name in ("occlusion_emergence", "looming_vehicle", "steady_negative"):
        frames, dets = render(scenarios()[name])
        log = run_perception(ArraySource(frames, 10.0, name), ScriptedDetector(dets),
                             CMCSort(t["high_thresh"], t["low_thresh"], t["match_iou"], t["lost_buffer"], t["min_hits"],
                                     True), TinyEmbedder(), cfg["mining"]["step_s"])
        save_log(log, run / "perception" / f"{name}.json.gz")
    for workers, out in (("1", "seq"), ("2", "par")):
        r = CliRunner().invoke(app, ["refeature", "--run", str(run), "--out", str(tmp_path / out), "--workers", workers])
        assert r.exit_code == 0 and "Re-featured 3 clips" in r.output, r.output
    for f in sorted((tmp_path / "seq" / "clips").glob("*.json")):
        assert f.read_text() == (tmp_path / "par" / "clips" / f.name).read_text(), f.name
