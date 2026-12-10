"""Cutting cached clips to a shorter length (journal #26)."""

import json
import sys
from pathlib import Path

import numpy as np

from sotif_miner.datasets.crop import CroppedClip, choose_window, crop_log
from sotif_miner.mining.runner import PerceptionLog, save_log
from sotif_miner.schemas import FrameRecord, TrackState


def _log(n=400, fps=10.0):
    frames = []
    for i in range(n):
        tracks = [TrackState(track_id=1, frame=i, box=(100.0, 100.0, 140.0, 130.0), score=0.9, cls="car",
                             is_new=i == 0)]
        term = [9] if i == 150 else []                      # a track that ended before the cut
        frames.append(FrameRecord(frame=i, t=i / fps, detections=[], tracks=tracks, terminated_ids=term))
    keys = list(range(0, n, 5))
    emb = np.arange(len(keys) * 2, dtype=np.float32).reshape(len(keys), 2)
    return PerceptionLog("c", fps, 640, 360, frames, keys, emb)


def test_crop_restarts_time_tracks_and_keeps_embeddings_aligned():
    cut, start = crop_log(_log(), 12.3, 17.3, step_s=0.5)
    assert start == 12.5                                   # snapped to the step grid (frame 125)
    assert cut.frames[0].frame == 0 and cut.frames[0].t == 0.0 and len(cut.frames) == 50
    assert cut.frames[0].tracks[0].is_new and not cut.frames[1].tracks[0].is_new   # a fresh tracker starts it here
    assert all(not f.terminated_ids for f in cut.frames)  # track 9 was never seen in the cut
    assert cut.step_frames[:2] == [0, 5] and len(cut.step_frames) == 10
    assert cut.step_embeddings[0].tolist() == [50.0, 51.0]  # keyframe 125 = row 25


def test_choose_window():
    rng = np.random.default_rng(0)
    for _ in range(50):
        t0, t1 = choose_window(40.0, 5.0, 20.0, rng)
        assert t1 - t0 == 5.0 and 0.4 <= t1 - 20.0 <= 2.0
        t0, t1 = choose_window(40.0, 5.0, None, rng)
        assert 0.0 <= t0 <= 35.0
    assert choose_window(40.0, 5.0, 1.0, rng)[0] == 0.0   # event near the start: the cut stays inside the clip
    assert choose_window(40.0, 0.0, 20.0, rng) == (0.0, 40.0)


def test_cropped_clip_shifts_labels_and_keeps_conditions():
    class Base:
        positive, clip_id, weather, light, scene = True, "nexar_train_00001", "Rain", "Night", "Urban"

    c = CroppedClip(Base(), 16.5, 5.0, 3.5, 2.5)
    assert c.event_in_clip_s() == 3.5 and c.alert_in_clip_s() == 2.5 and c.duration_s == 5.0
    assert c.weather == "Rain" and c.clip_id == "nexar_train_00001"


def test_crop_command_end_to_end_with_held_out_guard(tmp_path):
    from typer.testing import CliRunner

    from sotif_miner.cli import app

    sys.path.insert(0, str(Path(__file__).parent))
    import test_learned as tl

    root, run = tl._fake_nexar(tmp_path, tl._recs(4, 4))
    for f in (run / "clips").glob("*.json"):
        save_log(PerceptionLog(f.stem, 10.0, 640, 360, _log().frames, _log().step_frames),
                 run / "perception" / f"{f.stem}.json.gz")
    held = tmp_path / "held"
    (held / "clips").mkdir(parents=True)
    (held / "clips" / "nexar_train_00000.json").write_text("{}")   # pretend clip 0 is held out
    out = tmp_path / "cut"
    res = CliRunner().invoke(app, ["crop", "--perception", str(run), "--root", str(root), "--out", str(out),
                                   "--length", "5", "--no-alert", "--exclude", str(held), "--workers", "1"])
    assert res.exit_code == 0, res.output
    recs = {f.stem: json.loads(f.read_text()) for f in (out / "clips").glob("*.json")}
    assert "nexar_train_00000" not in recs and len(recs) == 7 and "1 excluded" in res.output
    for r in recs.values():
        assert abs(r["duration_s"] - 5.0) < 0.11 and "crop_t0" in r
        if r["positive"]:
            assert 0.4 - 0.5 <= 5.0 - r["event_s"] <= 2.0 + 0.5 and r["alert_s"] is None
    res = CliRunner().invoke(app, ["nexar-eval", "--run", str(out), "--root", str(root)])
    assert res.exit_code == 0, res.output
    m = json.loads((out / "metrics.json").read_text())
    assert m["n_positive"] == 3 and m["n_negative"] == 4
    res = CliRunner().invoke(app, ["metrics-table", f"cut={out}"])
    assert res.exit_code == 0 and "cut" in res.output


def test_full_length_cut_reproduces_the_original_features():
    """Sanity check behind the context sweep: a 'cut' that keeps the whole clip changes nothing."""
    from sotif_miner.config import load_config
    from sotif_miner.mining.scorer import compute_features

    cfg = load_config(None)
    log = _log()
    cut, start = crop_log(log, *choose_window(40.0, 0.0, None, np.random.default_rng(0)), cfg["mining"]["step_s"])
    assert start == 0.0
    a, _ = compute_features(log, cfg)
    b, _ = compute_features(cut, cfg)
    assert a == b


def test_learned_scores_are_zero_inside_the_warm_up():
    """The model is never trained on warm-up steps; it must not open windows there (journal #26)."""
    from sotif_miner.config import load_config
    from sotif_miner.mining.learned import learned_samples
    from sotif_miner.mining.scorer import compute_features

    cfg = load_config(None)
    feats, _ = compute_features(_log(100), cfg)
    s = learned_samples(feats, np.ones(len(feats)), cfg)
    assert all(x.combined == 0.0 for x in s if x.t < 2.0) and all(x.combined == 1.0 for x in s if x.t >= 2.0)


def test_onset_profile_counts_false_windows_per_bin():
    from sotif_miner.eval.nexar_eval import ClipResult, onset_profile
    from sotif_miner.schemas import CandidateWindow

    class Neg:
        positive = False

    def win(t):
        return CandidateWindow(clip_id="c", source="c", start_frame=int(t * 10), onset_frame=int(t * 10),
                               peak_frame=int(t * 10), end_frame=int(t * 10) + 40, fps=10.0, peak_score=0.9,
                               dominant_signal="continuity", signal_peaks={})

    rs = [ClipResult(Neg(), [], [win(0.5), win(30.0)], 40.0), ClipResult(Neg(), [], [win(5.0)], 40.0)]
    p = onset_profile(rs, (2.0, 10.0))
    assert [b["windows"] for b in p] == [1, 1, 1]
    assert abs(p[0]["minutes"] - 4 / 60) < 1e-9 and abs(p[2]["minutes"] - 60 / 60) < 1e-9
    assert p[0]["clips_with_window"] == 1 and p[2]["to_s"] is None


def test_warm_up_wins_over_the_event_band():
    """On a 5 s clip with the event at 3 s the band starts at 1.5 s; those warm-up steps are not positives."""
    from sotif_miner.mining.learned import step_labels

    t = np.arange(0, 5.0, 0.5)
    y = step_labels([{"t": x} for x in t], True, 3.0, None)
    assert (y[t < 2.0] == -1).all() and (y[(t >= 2.0) & (t <= 3.5)] == 1).all()


def test_auc_against_negative_clips_only_ignores_pre_event_steps():
    from sotif_miner.eval.nexar_eval import ClipResult, step_auc
    from sotif_miner.schemas import SignalSample

    class C:
        def __init__(self, pos):
            self.positive = pos

        def event_in_clip_s(self):
            return 18.0 if self.positive else None

        def alert_in_clip_s(self):
            return None

    def samples(score_of):
        return [SignalSample(t=t, frame=int(t * 10), combined=score_of(t), uncertainty=0, continuity=0,
                             optical_density=0, rarity=0) for t in np.arange(0, 20, 0.5)]

    pos = ClipResult(C(True), samples(lambda t: 0.9 if t >= 8 else 0.1), [], 20.0)   # hazard builds from 8 s
    neg = ClipResult(C(False), samples(lambda t: 0.1), [], 20.0)
    assert step_auc([pos, neg]) <= 0.9 and step_auc([pos, neg], negative_clips_only=True) == 1.0
