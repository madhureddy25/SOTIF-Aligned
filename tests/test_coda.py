"""Phase 4: CODA2022 -> fine-tuning data, class mapping, and the base-vs-fine-tuned scoring."""

import json

import cv2
import numpy as np
import pytest

from sotif_miner.config import unify_class
from sotif_miner.eval.coda_eval import compare, gt_table, hits_at, match_gt, score
from sotif_miner.perception.detector import to_detections
from sotif_miner.remediation.coda import ReplayFrame, load_coda, plan_replay, prepare_coda
from sotif_miner.remediation.manifest import CAT_ID

VAL_CATS = ["pedestrian", "cyclist", "car", "traffic_cone", "dustbin"]
TEST_CATS = VAL_CATS + ["stroller", "wheelchair"]                       # two categories val never shows


def _coda(root, cats, n_images=10, nested=True, seed=0):
    """CODA-like folder: annotations.json + images/ (W=160, H=96), 3 boxes per image."""
    rng = np.random.default_rng(seed)
    img_dir = root / "images" if nested else root
    img_dir.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for i in range(1, n_images + 1):
        fn = f"{i:04d}.jpg"
        cv2.imwrite(str(img_dir / fn), np.full((96, 160, 3), 40 * (i % 5), np.uint8))
        images.append({"id": i, "file_name": fn, "width": 160, "height": 96,
                       "period": "night" if i % 2 else "daytime", "weather": "clear"})
        for k in range(3):
            c = int(rng.integers(1, len(cats) + 1))
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "bbox": [10 + 45 * k, 20, 30, 40],
                         "area": 1200, "iscrowd": 0, "corner_case": k == 2})
    coco = {"images": images, "annotations": anns,
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(cats)]}
    (root / "annotations.json").write_text(json.dumps(coco))
    return coco


def test_unify_class_covers_coco_coda_and_unknowns():
    assert unify_class("person") == ("pedestrian", True)          # COCO
    assert unify_class("traffic light") == ("traffic_light", True)
    assert unify_class("cyclist") == ("rider", True)              # CODA
    assert unify_class("traffic_cone") == ("debris", True)
    assert unify_class("car") == ("car", True)
    assert unify_class("phone_booth") == ("other", False)         # unknown obstacle
    assert unify_class("other") == ("other", True)


def test_label_rules_keep_base_behaviour_and_fine_tuned_unknowns():
    box = [(0, 0, 10, 10)]
    # base COCO model: classes outside the ontology are dropped, as before (also "train" -> other)
    assert to_detections(box, [0.9], [0], ["chair"]) == []
    assert to_detections(box, [0.9], [0], ["train"]) == []
    assert [d.cls for d in to_detections(box, [0.9], [0], ["person"])] == ["pedestrian"]
    # class-agnostic evaluation keeps them, as "other"
    assert [d.cls for d in to_detections(box, [0.9], [0], ["chair"], keep_other=True)] == ["other"]
    # a fine-tuned "other" (unknown obstacle) class is always kept
    assert [d.cls for d in to_detections(box, [0.9], [0], ["other"])] == ["other"]


def test_prepare_coda_writes_rfdetr_dataset_with_replay(tmp_path):
    _coda(tmp_path / "val", VAL_CATS, n_images=20)
    replay = [ReplayFrame("clipA", f, [_det((10, 10, 50, 40), "car")], 320, 192) for f in range(6)]
    imgs = {("clipA", f): np.zeros((96, 160, 3), np.uint8) for f in range(6)}   # half the logged size
    s = prepare_coda(tmp_path / "val", tmp_path / "ds", replay, imgs, val_frac=0.25, seed=0)
    tr, va = s["splits"]["train"], s["splits"]["valid"]
    assert tr["coda_images"] + va["coda_images"] == 20 and tr["replay_images"] + va["replay_images"] == 6
    from pycocotools.coco import COCO

    names = set()
    for split in ("train", "valid", "test"):
        ann = tmp_path / "ds" / split / "_annotations.coco.json"
        c = COCO(str(ann))
        cats = {k["id"]: k for k in c.loadCats(c.getCatIds())}
        assert cats[0]["supercategory"] == "none" and not c.getAnnIds(catIds=[0])
        for img in c.loadImgs(c.getImgIds()):
            assert (ann.parent / img["file_name"]).exists()
            if split != "test":
                assert img["file_name"] not in names                  # train / valid disjoint
                names.add(img["file_name"])
            if img["source"] == "nexar_replay":
                (a,) = c.loadAnns(c.getAnnIds(imgIds=img["id"]))
                assert a["bbox"] == [5.0, 5.0, 20.0, 15.0] and a["category_id"] == CAT_ID["car"]   # rescaled
    cmap = {r["coda"]: r["unified"] for r in json.loads((tmp_path / "ds" / "class_map.json").read_text())}
    assert cmap["cyclist"] == "rider" and cmap["traffic_cone"] == "debris" and cmap["dustbin"] == "other"
    assert s["coda_categories_to_other"] == ["dustbin"]


def test_images_found_by_name_anywhere(tmp_path):
    _coda(tmp_path / "v", VAL_CATS, n_images=3, nested=True)
    coco = json.loads((tmp_path / "v" / "annotations.json").read_text())   # file_name has no images/ prefix
    _, index = load_coda(tmp_path / "v")
    assert len(index) == len(coco["images"])


def _det(box, cls, score=0.9):
    from sotif_miner.schemas import Detection

    return Detection(box=box, score=score, cls=cls)


def test_replay_never_uses_held_out_clips(tmp_path):
    from sotif_miner.mining.runner import PerceptionLog, save_log
    from sotif_miner.schemas import FrameRecord

    for cid in ("train1", "train2", "held1"):
        frames = [FrameRecord(frame=i, t=i / 10, detections=[_det((0, 0, 20, 20), "car"), _det((0, 0, 9, 9), "car", 0.3)])
                  for i in range(30)]
        save_log(PerceptionLog(cid, 10.0, 160, 96, frames), tmp_path / "perception" / f"{cid}.json.gz")
    plan = plan_replay(tmp_path, 10, 0.5, exclude={"held1"})
    assert len(plan) == 10 and {r.clip_id for r in plan} == {"train1", "train2"}
    assert all(len(r.boxes) == 1 for r in plan)                       # low-score box filtered


def test_greedy_matching_uses_each_object_once():
    gt = np.array([[0, 0, 10, 10], [100, 100, 10, 10]], float)
    dets = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 5, 5]], float)
    assert match_gt(gt, dets, np.array([0.9, 0.8, 0.7])).tolist() == [True, False]


def _preds_file(path, coco, keep, jitter=0.0, detector="d"):
    preds = [{"image_id": a["image_id"], "bbox": [a["bbox"][0] + jitter, *a["bbox"][1:]], "score": 0.9, "cls": "car"}
             for a in coco["annotations"] if keep(a)]
    path.write_text(json.dumps({"detector": detector, "images": [i["id"] for i in coco["images"]],
                                "predictions": preds}))
    return path


def test_score_subsets_and_unseen_categories(tmp_path):
    coco = _coda(tmp_path / "test", TEST_CATS, n_images=30, seed=3)
    seen = set(VAL_CATS)
    p = _preds_file(tmp_path / "p.json", coco, lambda a: not a["corner_case"])
    r = score(tmp_path / "test", p, seen, 0.25)
    assert r["recall@op"]["all"]["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["recall@op"]["corner_case"]["recall"] == 0.0 and r["recall@op"]["ordinary"]["recall"] == 1.0
    n_unseen = sum(coco["categories"][a["category_id"] - 1]["name"] not in seen for a in coco["annotations"])
    assert r["recall@op"]["unseen_categories"]["n"] == n_unseen > 0
    assert r["coco"]["corner_case"]["AR100"] == 0.0 and r["coco"]["all"]["AR100"] == pytest.approx(2 / 3, abs=0.01)
    p2 = _preds_file(tmp_path / "p2.json", coco, lambda a: True)
    r2 = score(tmp_path / "test", p2, seen, 0.25)
    assert r2["recall@op"]["all"]["recall"] == 1.0 and r2["coco"]["corner_case"]["AR100"] == 1.0
    # low-score boxes do not count at the operating point
    gt = gt_table(coco, seen)
    low = [dict(x, score=0.1) for x in json.loads(p2.read_text())["predictions"]]
    assert not hits_at(gt, low, 0.25).any()


def test_compare_calls_a_gain_only_when_the_ci_excludes_zero(tmp_path):
    coco = _coda(tmp_path / "test", TEST_CATS, n_images=60, seed=5)
    a = _preds_file(tmp_path / "a.json", coco, lambda a: not a["corner_case"], detector="base")
    b = _preds_file(tmp_path / "b.json", coco, lambda a: True, detector="tuned")
    r = compare(tmp_path / "test", a, b, set(VAL_CATS), n_boot=300)
    assert r["subsets"]["corner_case"]["verdict"] == "better" and r["subsets"]["corner_case"]["diff"] == 1.0
    assert r["subsets"]["ordinary"]["verdict"] == "no clear change"
    r = compare(tmp_path / "test", b, a, set(VAL_CATS), n_boot=300)
    assert r["subsets"]["corner_case"]["verdict"] == "worse"


def test_cli_rescore_and_compare_without_gpu(tmp_path):
    from typer.testing import CliRunner

    from sotif_miner.cli import app

    coco = _coda(tmp_path / "test", TEST_CATS, n_images=20, seed=1)
    _coda(tmp_path / "val", VAL_CATS, n_images=2)
    for tag, keep in (("base", lambda a: not a["corner_case"]), ("ft", lambda a: True)):
        _preds_file(tmp_path / f"{tag}_predictions.json", coco, keep, detector=tag)
        r = CliRunner().invoke(app, ["coda-eval", "--coda-test", str(tmp_path / "test"), "--out", str(tmp_path / f"{tag}.json"),
                                     "--seen-from", str(tmp_path / "val"), "--rescore"])
        assert r.exit_code == 0, r.output
    r = CliRunner().invoke(app, ["coda-compare", "--coda-test", str(tmp_path / "test"), "--base", str(tmp_path / "base.json"),
                                 "--tuned", str(tmp_path / "ft.json"), "--seen-from", str(tmp_path / "val"),
                                 "--bootstrap", "200", "--out", str(tmp_path / "cmp.json")])
    assert r.exit_code == 0, r.output
    assert "corner_case" in r.output and "better" in r.output
    assert json.loads((tmp_path / "cmp.json").read_text())["subsets"]["unseen_categories"]["n"] > 0


def test_finetune_picks_best_total_checkpoint(tmp_path):
    from sotif_miner.remediation.finetune import pick_checkpoint

    for n in ("checkpoint0009.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "checkpoint_best_total.pth"):
        (tmp_path / n).write_bytes(b"")
    assert pick_checkpoint(tmp_path).name == "checkpoint_best_total.pth"
    assert pick_checkpoint(tmp_path / "none") is None


def test_detector_size_override_alone_keeps_base_weights():
    # phase4_control.ps1 mines with `--detector-size small` and no weights: the un-tuned COCO model of that size
    from sotif_miner.config import load_config

    cfg = load_config(None, {"detector": {"size": "small"}})
    assert cfg["detector"]["size"] == "small"
    assert cfg["detector"]["backend"] == "rfdetr"
    assert not cfg["detector"].get("weights")
