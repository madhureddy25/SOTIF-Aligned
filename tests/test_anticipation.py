"""Nexar-challenge anticipation metrics, anticipation cuts, and the scene-condition check (journal #30)."""

import json
import sys
from pathlib import Path

import numpy as np

from sotif_miner.eval.anticipation import anticipation_metrics, assign_negative_groups, clip_score, tte_group
from sotif_miner.eval.conditions import condition_agreement


def test_clip_score_and_tte_group():
    t = np.arange(0, 10, 0.5)
    s = np.zeros_like(t)
    s[5], s[-3] = 0.9, 0.4
    assert clip_score(t, s, "last") == 0.0
    assert clip_score(t, s, "max_last2") == 0.4
    assert clip_score(t, s, "max") == 0.9
    assert clip_score(np.array([]), np.array([]), "max") == 0.0
    assert tte_group(500) == 0.5 and tte_group(1.0) == 1.0 and tte_group(1.49) == 1.5 and tte_group(None) is None


def test_negatives_each_count_in_one_group():
    g = assign_negative_groups([f"n{i}" for i in range(300)], [0.5, 1.0, 1.5])
    assert set(g.values()) == {0.5, 1.0, 1.5} and all(70 < list(g.values()).count(x) < 130 for x in (0.5, 1.0, 1.5))


def test_anticipation_metrics_perfect_and_random():
    items = [{"clip_id": f"p{i}", "positive": True, "tte": 0.5 + 0.5 * (i % 3), "score": 0.9} for i in range(30)] + \
            [{"clip_id": f"n{i}", "positive": False, "tte": 0.5 + 0.5 * (i % 3), "score": 0.1} for i in range(30)]
    m = anticipation_metrics(items, n_boot=50)
    assert m["map"]["value"] == 1.0 and m["auc_pooled"]["value"] == 1.0 and m["ap_1500"]["value"] == 1.0
    assert m["n_positive"] == 30 and m["map"]["ci95"] == [1.0, 1.0]
    rng = np.random.default_rng(0)
    for it in items:
        it["score"] = float(rng.random())
    m = anticipation_metrics(items, n_boot=50)
    assert 0.2 < m["auc_pooled"]["value"] < 0.8 and m["auc_pooled"]["ci95"][0] < 0.5 < m["auc_pooled"]["ci95"][1]


def test_condition_agreement_against_dataset_labels():
    # cards carry their window id (<clip>_w000), the dataset labels are per clip
    meta = {f"c{i}": ("Dark" if i % 2 else "Normal", "Rain" if i % 4 == 1 else "Clear") for i in range(40)}
    cards = [{"clip_id": f"c{i}_w{i % 3:03d}", "scene": {"illumination": "night" if i % 2 else "day",
                                                          "weather": "rain" if i % 4 == 1 else "clear"}}
             for i in range(40)]
    cards[0]["scene"]["illumination"] = "tunnel"           # not comparable: left out
    cards[2]["scene"]["illumination"] = "night"            # one disagreement
    r = condition_agreement(cards, meta, n_boot=100)
    assert r["light"]["n"] == 39 and r["light"]["agreement"] == 38 / 39 and r["light"]["kappa"] > 0.9
    assert r["weather"]["kappa"] == 1.0 and r["light"]["confusion"]["dark|day"] == 1
    assert r["dataset_values"]["dataset_light"] == {"Dark": 20, "Normal": 20}


def test_before_event_cuts_and_anticipation_eval_end_to_end(tmp_path):
    from typer.testing import CliRunner

    from sotif_miner.cli import app
    from sotif_miner.mining.runner import PerceptionLog, save_log

    sys.path.insert(0, str(Path(__file__).parent))
    import test_crop as tc
    import test_learned as tl

    root, run = tl._fake_nexar(tmp_path, tl._recs(4, 4))
    for f in (run / "clips").glob("*.json"):
        save_log(PerceptionLog(f.stem, 10.0, 640, 360, tc._log().frames, tc._log().step_frames),
                 run / "perception" / f"{f.stem}.json.gz")
    outs = []
    for tte in ("0.5", "1.0", "1.5"):
        out = tmp_path / f"ant_{tte}"
        res = CliRunner().invoke(app, ["crop", "--perception", str(run), "--root", str(root), "--out", str(out),
                                       "--length", "10", "--before-event", tte, "--no-alert", "--workers", "1"])
        assert res.exit_code == 0, res.output
        assert f"ending {float(tte):g} s before the event" in res.output
        for f in (out / "clips").glob("*.json"):
            r = json.loads(f.read_text())
            assert r["tte"] == float(tte) and 10.0 - 0.11 < r["duration_s"] < 10.0 + 0.61
            ev = r["event_s"] if r["positive"] else r["fake_event_s"]
            assert abs(ev - r["duration_s"] - float(tte)) < 0.11      # the cut ends TTE before the (fake) event
        outs += ["--run", str(out)]
    res = CliRunner().invoke(app, ["anticipation-eval", *outs, "--root", str(root), "--bootstrap", "20",
                                   "--published", "--out-json", str(tmp_path / "a.json")])
    assert res.exit_code == 0, res.output
    assert "16 clips: 12 positive, 4 negative" in res.output and "BADAS-Open" in res.output
    j = json.loads((tmp_path / "a.json").read_text())
    assert j["n_negative"] == 4 and set(j) >= {"last", "max_last2", "max"}
    res = CliRunner().invoke(app, ["crop", "--perception", str(run), "--root", str(root), "--out",
                                   str(tmp_path / "bad"), "--length", "0", "--before-event", "1"])
    assert res.exit_code != 0


def test_condition_check_cli(tmp_path):
    from typer.testing import CliRunner

    from sotif_miner.cli import app

    sys.path.insert(0, str(Path(__file__).parent))
    import test_learned as tl

    root, run = tl._fake_nexar(tmp_path, tl._recs(3, 3))
    for f in sorted((run / "clips").glob("*.json")):
        d = run / "evidence" / f"{f.stem}_w0"
        d.mkdir(parents=True)
        (d / "card.json").write_text(json.dumps({"clip_id": f"{f.stem}_w000", "scene": {"illumination": "day",
                                                                               "weather": "clear"}}))
    res = CliRunner().invoke(app, ["condition-check", "--run", str(run), "--root", str(root), "--bootstrap", "10"])
    assert res.exit_code == 0, res.output
    assert "6 cards" in res.output and "light: n=6" in res.output and "agreement 1.000" in res.output
