"""The autoresearch referee: experimental-cue hook, keep/discard rules, guardrails, logging."""

import json

import numpy as np
import pytest

from sotif_miner.eval.autoresearch import add_experimental_features, decide, record, within_clip_auc

BASE = {"auc_mean": 0.917, "auc_std": 0.001, "fw_per_min": 1.83, "within_clip_auc": 0.94, "target_met": True}


def test_baseline_is_kept_then_only_real_gains():
    assert decide(None, BASE)[0] == "KEEP"
    assert decide(BASE, {**BASE, "auc_mean": 0.918})[0] == "DISCARD"            # +0.001: noise
    assert decide(BASE, {**BASE, "auc_mean": 0.920, "auc_std": 0.004})[0] == "DISCARD"  # within 2 x std
    assert decide(BASE, {**BASE, "auc_mean": 0.925})[0] == "KEEP"


def test_guardrails_reject_shortcut_and_false_alarm_regressions():
    v, why = decide(BASE, {**BASE, "auc_mean": 0.930, "within_clip_auc": 0.90})
    assert v == "DISCARD" and "within-clip" in why                               # gain from clip-level shortcuts
    v, why = decide(BASE, {**BASE, "auc_mean": 0.930, "fw_per_min": 2.3})
    assert v == "DISCARD" and "false windows" in why
    assert decide(BASE, {**BASE, "auc_mean": 0.95, "target_met": False})[0] == "DISCARD"


def test_record_survives_and_tracks_best(tmp_path):
    state = tmp_path / "state"
    record(state, "abc1234", BASE, "KEEP", "baseline", "baseline")
    record(state, "def5678", {**BASE, "auc_mean": 0.90}, "DISCARD", "noise", "try\tsomething")
    rows = (state / "results.tsv").read_text().splitlines()
    assert len(rows) == 3 and rows[2].endswith("try something")
    assert json.loads((state / "best.json").read_text())["commit"] == "abc1234"


def test_within_clip_auc_separates_event_from_quiet():
    feats = [{"t": k * 0.5} for k in range(60)]
    p = np.array([0.9 if 18.5 <= f["t"] <= 21.5 else 0.1 for f in feats])  # band: alert-1.5 .. event+0.5
    recs = [{"clip_id": "a", "positive": True, "event_s": 21.0, "alert_s": 20.0, "features": feats}]
    assert within_clip_auc(recs, {"a": p}) == 1.0


def test_experimental_cues_flow_into_stored_features(tmp_path, monkeypatch, cfg):
    """A cue defined in experimental.py is computed from the perception cache and merged per step."""
    from sotif_miner.mining import experimental, scorer
    from sotif_miner.mining.runner import PerceptionLog, save_log
    from sotif_miner.schemas import FrameRecord

    frames = [FrameRecord(frame=i, t=i / 10, detections=[]) for i in range(40)]
    save_log(PerceptionLog("c", 10.0, 640, 360, frames), tmp_path / "c.json.gz")
    spec = {"z.n_frames": ("continuity", +1, 0.5)}
    monkeypatch.setattr(experimental, "EXP_FEATURES", spec)
    monkeypatch.setattr(scorer, "EXP_FEATURES", spec)
    monkeypatch.setattr(experimental, "extra_features", lambda fr, prev, fps, w, h: {"z.n_frames": len(fr)})
    recs = [{"clip_id": "c", "features": [{"t": k * 0.5} for k in range(8)]}]
    assert add_experimental_features(recs, tmp_path, cfg, workers=1) == 1
    assert [f["z.n_frames"] for f in recs[0]["features"]] == [5.0] * 8
    recs = [{"clip_id": "c", "features": [{"t": 0.0}]}]                           # step count mismatch
    with pytest.raises(ValueError):
        add_experimental_features(recs, tmp_path, cfg, workers=1)


def test_referee_refuses_held_out_clips(tmp_path):
    """If any held-out clip appears in the training run, the experiment is a CRASH, logged, never scored."""
    import shutil
    import sys
    from pathlib import Path

    from typer.testing import CliRunner

    from sotif_miner.cli import app

    sys.path.insert(0, str(Path(__file__).parent))
    import test_learned as tl

    root, run = tl._fake_nexar(tmp_path, tl._recs(4, 4))
    held = tmp_path / "heldout" / "clips"
    held.mkdir(parents=True)
    shutil.copy(next((run / "clips").glob("*.json")), held)
    r = CliRunner().invoke(app, ["autoresearch-eval", "--run", str(run), "--perception", str(run), "--root", str(root),
                                 "--heldout", str(tmp_path / "heldout"), "--state", str(tmp_path / "state"),
                                 "--seeds", "2", "--no-tests", "--desc", "leak"])
    assert r.exit_code == 1 and "VERDICT: CRASH" in r.output and "held-out" in r.output
    assert "\tcrash\t" in (tmp_path / "state" / "results.tsv").read_text()
    assert not (tmp_path / "state" / "best.json").exists()


def test_experimental_names_are_isolated():
    from sotif_miner.mining.learned import LEGACY_NAMES
    from sotif_miner.mining.scorer import FEATURES, LEARNED_ONLY

    assert all(n in LEARNED_ONLY for n in FEATURES if n.startswith("z."))
    assert not any(n.startswith("z.") for n in LEGACY_NAMES)


def test_sweep_end_to_end(tmp_path):
    """Baseline + one round per catalog cue, every round logged, survivors written to KEPT (in a copy)."""
    import shutil
    import sys
    from pathlib import Path

    from sotif_miner.config import load_config
    from sotif_miner.eval.autoresearch import sweep, write_kept
    from sotif_miner.mining import experimental
    from sotif_miner.mining.runner import PerceptionLog, save_log
    from sotif_miner.schemas import FrameRecord

    sys.path.insert(0, str(Path(__file__).parent))
    import test_learned as tl

    root, run = tl._fake_nexar(tmp_path, tl._recs(6, 6))
    for f in (run / "clips").glob("*.json"):           # 80 steps x 5 frames at 10 fps, like the stored features
        frames = [FrameRecord(frame=i, t=i / 10, detections=[]) for i in range(400)]
        save_log(PerceptionLog(f.stem, 10.0, 640, 360, frames), run / "perception" / f"{f.stem}.json.gz")
    state = tmp_path / "state"
    r = sweep(run, run, root, load_config(None), state, ["z.ego_stopped", "z.any_closing"],   # run folder, as documented
              seeds=(0, 1), workers=1, log=lambda *a: None)
    assert [x["cue"] for x in r["rounds"]] == ["z.any_closing", "z.ego_stopped"]   # catalog order
    assert len((state / "results.tsv").read_text().splitlines()) == 4   # header + baseline + 2 rounds
    assert set(r["kept"]) <= {"z.ego_stopped", "z.any_closing"} and (state / "sweep_result.json").exists()
    cached = list(state.glob("cue_cache_*.pkl"))
    assert len(cached) == 1                                               # one pass, cached for the next sweep
    copy = tmp_path / "experimental.py"
    shutil.copy(experimental.__file__, copy)
    write_kept(["z.ego_stopped"], copy)
    assert "KEPT: list[str] = ['z.ego_stopped']" in copy.read_text()


# ------------------------------------------------------------------ paired clip bootstrap (keep rule)
def _clips(n_pos=40, n_neg=40, seed=0, sep=1.0, clip_sd=0.0):
    """Synthetic clips: event-band steps score `sep` higher than normal steps; clip_sd adds a per-clip offset."""
    rng = np.random.default_rng(seed)
    recs, oof = [], {}
    feats = [{"t": k * 0.5} for k in range(60)]
    for i in range(n_pos + n_neg):
        pos = i < n_pos
        r = {"clip_id": f"c{i}", "positive": pos, "event_s": 21.0 if pos else None, "alert_s": 20.0 if pos else None,
             "features": feats}
        from sotif_miner.mining.learned import step_labels

        y = step_labels(feats, pos, r["event_s"], r["alert_s"])
        oof[r["clip_id"]] = rng.normal(0, 1, 60) + sep * (y == 1) + rng.normal(0, clip_sd)
        recs.append(r)
    return recs, oof


def test_paired_auc_matches_step_auc_and_is_zero_for_identical_models():
    from sotif_miner.eval.autoresearch import paired_auc_gain, step_auc

    recs, a = _clips()
    b = {k: v * 2 + 1 for k, v in a.items()}                 # same ranking -> same AUC
    p = paired_auc_gain(recs, a, b, n_boot=200)
    assert p["gain"] == pytest.approx(0.0, abs=1e-12) and p["ci95"] == pytest.approx([0.0, 0.0], abs=1e-12)
    c = {k: v + np.random.default_rng(1).normal(0, 0.5, len(v)) for k, v in a.items()}
    p = paired_auc_gain(recs, a, c, n_boot=50)
    assert p["gain"] == pytest.approx(step_auc(recs, c) - step_auc(recs, a), abs=1e-9)   # same AUC definition
    assert p["n_clips"] == 80 and p["n_missing"] == 0


def test_keep_rule_needs_the_paired_interval_above_zero():
    from sotif_miner.eval.autoresearch import paired_auc_gain

    recs, a = _clips(seed=2)
    rng = np.random.default_rng(3)
    _, better = _clips(seed=2, sep=1.6)                      # truly better separation on the same clips
    p_real = paired_auc_gain(recs, a, better, n_boot=300)
    assert p_real["ci95"][0] > 0
    noisy = {k: v + rng.normal(0, 0.05, len(v)) for k, v in a.items()}   # a tiny random perturbation
    p_noise = paired_auc_gain(recs, a, noisy, n_boot=300)
    assert p_noise["ci95"][0] <= 0 <= p_noise["ci95"][1]
    new = {**BASE, "auc_mean": BASE["auc_mean"] + 0.005}     # beats the fold-noise bar ...
    v, why = decide(BASE, new, paired=p_noise)               # ... but not clip resampling
    assert v == "DISCARD" and "clip resampling" in why
    v, why = decide(BASE, new, paired=p_real)
    assert v == "KEEP" and "paired 95% CI" in why


def test_record_stores_best_predictions_for_the_next_paired_check(tmp_path):
    from sotif_miner.eval.autoresearch import load_oof

    state = tmp_path / "state"
    oof = {"c0": np.array([0.1, 0.9]), "c1": np.array([0.4])}
    record(state, "abc", {**BASE, "_oof": oof}, "KEEP", "baseline", "baseline")
    best = json.loads((state / "best.json").read_text())
    assert "_oof" not in best and best["commit"] == "abc"
    back = load_oof(state / "best_oof.npz")
    assert set(back) == {"c0", "c1"} and np.allclose(back["c0"], oof["c0"])
    record(state, "def", {**BASE, "_oof": {"c0": np.array([0.0])}}, "DISCARD", "noise", "x")
    assert np.allclose(load_oof(state / "best_oof.npz")["c0"], oof["c0"])   # a discard leaves the best untouched
