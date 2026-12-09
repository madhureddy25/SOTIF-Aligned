"""Car Crash Dataset loader (second mining dataset), its scoring path and the step-level AUC."""

import cv2
import numpy as np
import pytest

from sotif_miner.datasets.ccd import load_ccd, parse_line, read_annotations
from sotif_miner.eval.nexar_eval import ClipResult, _auc, evaluate_train, fast_auc
from sotif_miner.schemas import CandidateWindow, SignalSample


def test_parse_line_formats():
    labs = [0] * 35 + [1] * 15
    a = parse_line("000007,[" + ",".join(map(str, labs)) + "],001410,123,Day,Snowy,1")
    assert a["vid"] == "000007" and a["labels"] == labs and a["timing"] == "Day" and a["weather"] == "Snowy"
    assert a["ego"] is True
    b = parse_line("7 [" + ", ".join(map(str, labs)) + "] 001410 123 Night Normal False")
    assert b["labels"].index(1) == 35 and b["ego"] is False and b["timing"] == "Night"
    c = parse_line("000008 " + "".join(map(str, labs)) + " 1 2 Day Rainy 0")
    assert c["labels"] == labs and c["weather"] == "Rainy"
    assert parse_line("") is None and parse_line("garbage") is None


def _vid(path, n=50, fps=10):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 96))
    for k in range(n):
        vw.write(np.full((96, 160, 3), k * 4, np.uint8))
    vw.release()


def _ccd(tmp_path):
    v = tmp_path / "CarCrash" / "videos"
    (v / "Crash-1500").mkdir(parents=True)
    (v / "Normal").mkdir()
    lines = []
    for i, onset in enumerate([30, 40, None], 1):
        labs = [0] * 50 if onset is None else [0] * onset + [1] * (50 - onset)
        lines.append(f"{i:06d},[{','.join(map(str, labs))}],000100,{i},{'Day' if i % 2 else 'Night'},Normal,{i % 2}")
        _vid(v / "Crash-1500" / f"{i:06d}.mp4")
    (v / "Crash-1500.txt").write_text("\n".join(lines) + "\n")
    for i in range(1, 3):
        _vid(v / "Normal" / f"{i:06d}.mp4")
    return tmp_path


def test_load_ccd_maps_onto_the_clip_interface(tmp_path):
    root = _ccd(tmp_path)
    assert len(read_annotations(next(root.rglob("Crash-1500.txt")))) == 3
    clips = load_ccd(root)
    pos = [c for c in clips if c.positive]
    neg = [c for c in clips if not c.positive]
    assert len(pos) == 2 and len(neg) == 2                     # the clip without an accident frame is left out
    assert pos[0].clip_id == "ccd_crash_000001" and neg[0].clip_id == "ccd_normal_000001"
    assert pos[0].event_in_clip_s() == pytest.approx(3.0) and pos[0].alert_in_clip_s() is None
    assert pos[0].scene == "ego_involved" and pos[1].scene == "other_vehicles" and pos[1].light == "night"
    assert pos[0].duration_s == pytest.approx(5.0) and not pos[0].truncated
    assert [c.clip_id for c in load_ccd(root, labels=("negative",), limit=1)] == ["ccd_normal_000001"]


def _samples(scores, step=0.5):
    return [SignalSample(t=k * step, frame=k * 5, combined=s, uncertainty=0, continuity=0, optical_density=0,
                         rarity=0) for k, s in enumerate(scores)]


def test_ccd_scoring_and_step_auc(tmp_path):
    clips = load_ccd(_ccd(tmp_path))
    pos, neg = [c for c in clips if c.positive], [c for c in clips if not c.positive]
    hit = CandidateWindow(clip_id=pos[0].clip_id, source="", start_frame=25, onset_frame=26, peak_frame=30,
                          end_frame=35, fps=10.0, peak_score=0.9, dominant_signal="continuity",
                          signal_peaks={})
    res = [ClipResult(pos[0], _samples([.1, .1, .1, .9, .9, .9, .9, .8, .9, .2]), [hit], 5.0),
           ClipResult(pos[1], _samples([.1] * 5 + [.9] * 5), [], 5.0),
           ClipResult(neg[0], _samples([.1, .2, .1, .3, .1, .2, .1, .2, .1, .2]), [], 5.0),
           ClipResult(neg[1], _samples([.1] * 10), [], 5.0)]
    m = evaluate_train(res)
    assert m["recall"] == 0.5 and m["negative_windows_per_minute"] == 0.0
    assert m["step_auc"] == 1.0                                 # event-band steps all score above normal steps
    assert "scene=ego_involved" in m["by_group"]


def test_fast_auc_matches_rank_auc_with_ties():
    rng = np.random.default_rng(0)
    pos, neg = rng.integers(0, 5, 60).astype(float), rng.integers(0, 4, 90).astype(float)
    assert fast_auc(pos, neg) == pytest.approx(_auc(pos, neg))
    assert np.isnan(fast_auc(np.array([]), neg))
