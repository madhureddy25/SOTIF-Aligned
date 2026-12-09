"""Expert check of the SOTIF tags (blind page, scoring) and the second-reviewer pack."""

import csv
import json
import zipfile

import cv2
import numpy as np
import pytest

from sotif_miner.eval.expert import build_expert_sheet, review_pack, sample_cards, score_expert

pytest.importorskip("imageio_ffmpeg")


def _card(cid, src, cond="glare", haz="cut_in", ncap=("AEB_car_to_car",), actor="car", attribution="AGENT_BEHAVIOR"):
    return {"clip_id": cid, "source": str(src), "attribution": attribution,
            "window": {"start_frame": 20, "end_frame": 40, "fps": 10.0},
            "draft": {"triggering_condition": cond, "kinematic_hazard": haz, "euro_ncap_2026_tags": list(ncap),
                      "primary_actor_class": actor}}


def _setup(tmp_path, n=6):
    src = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for k in range(80):
        vw.write(np.full((240, 320, 3), k * 3, np.uint8))
    vw.release()
    cards = [_card(f"nexar_train_{i:05d}_w000", src) for i in range(n)]
    cards.append(_card("nexar_train_99999_w000", src, attribution="INCONCLUSIVE"))
    p = tmp_path / "cards.jsonl"
    p.write_text("\n".join(json.dumps(c) for c in cards))
    return p


def test_sheet_is_blind_and_scores_agreement(tmp_path):
    cards = _setup(tmp_path)
    assert all(c["attribution"] != "INCONCLUSIVE" for c in sample_cards(cards, 50))
    page, key = build_expert_sheet(cards, tmp_path / "out", n=4)
    text = page.read_text()
    assert "nexar_train" not in text and "AGENT_BEHAVIOR" not in text
    k = json.loads(key.read_text())
    assert len(k) == 4 and all((tmp_path / "out" / "expert_clips" / f"{int(i):03d}.mp4").exists() for i in k)

    rows = [["item", "hazard", "triggering_condition", "kinematic_hazard", "euro_ncap", "actor", "note", "reviewer"]]
    for i in k:   # agrees on everything except the triggering condition of items 1-2; one can't-tell
        cond = "glare" if int(i) > 2 else "low_light"
        rows.append([i, "yes", cond, "cut_in", "AEB_car_to_car", "cant_tell" if i == "4" else "car", "", "eve"])
    with (tmp_path / "eve.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    s = score_expert([tmp_path / "eve.csv"], key)["raters"]["eve"]
    assert s["hazard_visible"]["share"] == 1.0
    f = s["fields"]
    assert f["triggering_condition"]["share"] == 0.5 and not f["triggering_condition"]["supported"]
    assert f["triggering_condition"]["top_disagreements"][0] == {"pipeline": "glare", "expert": "low_light", "n": 2}
    assert f["euro_ncap"]["share"] == 1.0 and f["actor"]["n"] == 3


def test_review_pack_leaves_out_the_key(tmp_path):
    run = tmp_path / "run"
    (run / "review_clips").mkdir(parents=True)
    (run / "review.html").write_text("<html></html>")
    (run / "review_clips" / "001.mp4").write_bytes(b"x")
    (run / "review_key.json").write_text("{}")
    names = zipfile.ZipFile(review_pack(run)).namelist()
    assert "review/review.html" in names and "review/review_clips/001.mp4" in names
    assert "review/HOW_TO_REVIEW.txt" in names and not any("key" in n for n in names)
