"""Phase 4: does fine-tuning on CODA2022 val make the detector find more corner-case objects?

Scored on the untouched CODA2022 *test* set (its 43 categories include 14 that the 29-category val set - the
fine-tuning data - never shows). Three questions, each answered for the base and the fine-tuned detector on the
same images:

* class-agnostic recall: did *a* box land on the object (IoU >= 0.5), whatever class it was given? Reported for all
  objects, corner-case objects, the categories training never saw ("unseen"), and night images; at the pipeline's
  operating threshold (`recall@op`) and as COCO AR@100 / AP over all scores;
* shared-class mAP: COCO mAP on the everyday classes both detectors name the same way (pedestrian, bicycle,
  motorcycle, car, truck, bus) - a forgetting check inside CODA;
* `compare`: paired bootstrap over images for every recall difference, so a gain is only claimed when its 95% CI
  excludes zero.

Predictions are cached as JSON, so re-scoring never re-runs the GPU.
"""

from __future__ import annotations

import contextlib
import io
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..config import unify_class
from ..remediation.coda import find_annotations, load_coda

SHARED = ["pedestrian", "bicycle", "motorcycle", "car", "truck", "bus"]
MAX_DETS = 100


def predict(detector, test_root: Path, out_json: Path, max_images: int | None = None,
            log: Callable[[str], None] = print) -> list[dict]:
    """Run `detector` over the CODA test images; cache [{image_id, bbox (xywh), score, cls}] to `out_json`."""
    import cv2

    coco, index = load_coda(test_root)
    imgs = [i for i in coco["images"] if i["file_name"] in index][: max_images or None]
    preds: list[dict] = []
    for k, img in enumerate(imgs, 1):
        bgr = cv2.imread(str(index[img["file_name"]]))
        if bgr is None:
            continue
        dets = sorted(detector.detect(bgr), key=lambda d: -d.score)[:MAX_DETS]
        for d in dets:
            x1, y1, x2, y2 = d.box
            preds.append({"image_id": img["id"], "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1),
                                                           round(y2 - y1, 1)], "score": round(d.score, 4), "cls": d.cls})
        if k % 250 == 0 or k == len(imgs):
            log(f"  {k}/{len(imgs)} images, {len(preds)} boxes")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"detector": getattr(detector, "name", "?"), "images": [i["id"] for i in imgs],
                                    "predictions": preds}))
    return preds


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between xywh boxes a (n,4) and b (m,4)."""
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def match_gt(gt_boxes: np.ndarray, det_boxes: np.ndarray, det_scores: np.ndarray, iou_thr: float = 0.5
             ) -> np.ndarray:
    """Class-agnostic greedy matching (highest score first, each GT used once). Returns a bool per GT."""
    hit = np.zeros(len(gt_boxes), bool)
    if not len(gt_boxes) or not len(det_boxes):
        return hit
    iou = _iou(det_boxes[np.argsort(-det_scores)], gt_boxes)
    for row in iou:
        row = np.where(hit, -1.0, row)
        j = int(np.argmax(row))
        if row[j] >= iou_thr:
            hit[j] = True
    return hit


def seen_names(train_annotations: Path | None) -> set[str] | None:
    if train_annotations is None:
        return None
    coco = json.loads(find_annotations(train_annotations).read_text(encoding="utf-8"))
    return {c["name"] for c in coco["categories"]}


def gt_table(coco: dict, seen: set[str] | None, image_ids: list[int] | None = None) -> dict:
    """Per-GT arrays: image id, box, subset masks."""
    keep = set(image_ids) if image_ids is not None else None
    names = {c["id"]: c["name"] for c in coco["categories"]}
    night = {i["id"] for i in coco["images"] if str(i.get("period", "")).lower() == "night"}
    anns = [a for a in coco["annotations"] if (keep is None or a["image_id"] in keep) and not a.get("iscrowd")]
    t = {"image_id": np.array([a["image_id"] for a in anns], int),
         "box": np.array([a["bbox"] for a in anns], float).reshape(-1, 4),
         "category": [names[a["category_id"]] for a in anns]}
    subsets = {"all": np.ones(len(anns), bool),
               "corner_case": np.array([bool(a.get("corner_case")) for a in anns], bool),
               "ordinary": np.array([not a.get("corner_case") for a in anns], bool),
               "night": np.array([a["image_id"] in night for a in anns], bool)}
    if seen is not None:
        unseen = np.array([c not in seen for c in t["category"]], bool)
        subsets["unseen_categories"] = unseen
        subsets["seen_categories"] = ~unseen
    t["subsets"] = subsets
    return t


def hits_at(gt: dict, preds: list[dict], score_thr: float, iou_thr: float = 0.5) -> np.ndarray:
    """One bool per GT: matched by a prediction with score >= score_thr (class-agnostic)."""
    by_img: dict[int, list[dict]] = {}
    for p in preds:
        if p["score"] >= score_thr:
            by_img.setdefault(p["image_id"], []).append(p)
    hit = np.zeros(len(gt["image_id"]), bool)
    for img in np.unique(gt["image_id"]):
        gi = np.where(gt["image_id"] == img)[0]
        ps = by_img.get(int(img), [])
        if not ps:
            continue
        hit[gi] = match_gt(gt["box"][gi], np.array([p["bbox"] for p in ps], float),
                           np.array([p["score"] for p in ps], float), iou_thr)
    return hit


def _cocoeval(coco: dict, preds: list[dict], image_ids: list[int], subset: np.ndarray | None, gt: dict,
              cat_agnostic: bool = True, classes: list[str] | None = None) -> dict:
    """pycocotools AP / AP50 / AR@100. Class-agnostic: one category; GT outside `subset` becomes an ignore region,
    so detections on them are neither credit nor false positives."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return {"note": "pycocotools not installed (pip install -e .[eval])"}
    names = {c["id"]: c["name"] for c in coco["categories"]}
    keep = set(image_ids)
    anns, k = [], 0
    if cat_agnostic:
        cats = [{"id": 1, "name": "object"}]
        for a in coco["annotations"]:
            if a["image_id"] not in keep or a.get("iscrowd"):
                continue
            ign = subset is not None and not subset[k]
            k += 1
            x, y, w, h = a["bbox"]
            anns.append({"id": len(anns) + 1, "image_id": a["image_id"], "category_id": 1, "bbox": [x, y, w, h],
                         "area": float(w * h), "iscrowd": int(ign)})
        dets = [{"image_id": p["image_id"], "category_id": 1, "bbox": p["bbox"], "score": p["score"]} for p in preds]
    else:
        classes = classes or SHARED
        cid = {c: i + 1 for i, c in enumerate(classes)}
        cats = [{"id": i, "name": c} for c, i in cid.items()]
        for a in coco["annotations"]:
            u = unify_class(names[a["category_id"]])[0]
            if a["image_id"] in keep and not a.get("iscrowd") and u in cid:
                x, y, w, h = a["bbox"]
                anns.append({"id": len(anns) + 1, "image_id": a["image_id"], "category_id": cid[u],
                             "bbox": [x, y, w, h], "area": float(w * h), "iscrowd": 0})
        dets = [{"image_id": p["image_id"], "category_id": cid[p["cls"]], "bbox": p["bbox"], "score": p["score"]}
                for p in preds if p["cls"] in cid]
    if not anns or not dets:
        return {"AP": 0.0, "AP50": 0.0, "AR100": 0.0, "n_gt": len(anns)}
    images = [{"id": i["id"], "width": i.get("width", 0), "height": i.get("height", 0)}
              for i in coco["images"] if i["id"] in keep]
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = {"images": images, "annotations": anns, "categories": cats}
        g.createIndex()
        d = g.loadRes(dets)
        ev = COCOeval(g, d, "bbox")
        ev.params.imgIds = sorted(keep)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    return {"AP": round(float(s[0]), 4), "AP50": round(float(s[1]), 4), "AR100": round(float(s[8]), 4),
            "n_gt": sum(1 for a in anns if not a["iscrowd"])}


def score(test_root: Path, preds_json: Path, seen: set[str] | None, op_thr: float = 0.25,
          cocoeval: bool = True) -> dict:
    coco, _ = load_coda(test_root)
    run = json.loads(Path(preds_json).read_text())
    preds, image_ids = run["predictions"], run["images"]
    gt = gt_table(coco, seen, image_ids)
    hit = hits_at(gt, preds, op_thr)
    res: dict = {"detector": run.get("detector"), "images": len(image_ids), "op_threshold": op_thr,
                 "recall@op": {}, "coco": {}}
    for name, m in gt["subsets"].items():
        n = int(m.sum())
        res["recall@op"][name] = {"recall": round(float(hit[m].mean()), 4) if n else None, "n": n}
    if cocoeval:
        for name in ("all", "corner_case", "unseen_categories"):
            if name in gt["subsets"]:
                res["coco"][name] = _cocoeval(coco, preds, image_ids, None if name == "all" else gt["subsets"][name],
                                              gt)
        res["coco"]["shared_classes_mAP"] = _cocoeval(coco, preds, image_ids, None, gt, cat_agnostic=False)
    per_cat: dict[str, list[int]] = {}
    for c, h in zip(gt["category"], hit, strict=True):
        per_cat.setdefault(c, [0, 0])
        per_cat[c][0] += int(h)
        per_cat[c][1] += 1
    res["per_category_recall@op"] = {c: {"recall": round(v[0] / v[1], 4), "n": v[1],
                                         "unseen": None if seen is None else c not in seen}
                                     for c, v in sorted(per_cat.items(), key=lambda kv: -kv[1][1])}
    res["predicted_classes"] = dict(sorted(
        {c: sum(1 for p in preds if p["cls"] == c and p["score"] >= op_thr) for c in {p["cls"] for p in preds}}.items(),
        key=lambda kv: -kv[1]))
    return res


def compare(test_root: Path, preds_a: Path, preds_b: Path, seen: set[str] | None, op_thr: float = 0.25,
            n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over images: recall(b) - recall(a) per subset, on the images both runs scored."""
    coco, _ = load_coda(test_root)
    ra, rb = json.loads(Path(preds_a).read_text()), json.loads(Path(preds_b).read_text())
    common = sorted(set(ra["images"]) & set(rb["images"]))
    gt = gt_table(coco, seen, common)
    ha, hb = hits_at(gt, ra["predictions"], op_thr), hits_at(gt, rb["predictions"], op_thr)
    imgs = np.array(common)
    pos = np.searchsorted(imgs, gt["image_id"])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(imgs), size=(n_boot, len(imgs)))
    weights = np.stack([np.bincount(d, minlength=len(imgs)) for d in draws])   # (n_boot, n_images)
    out: dict = {"a": ra.get("detector"), "b": rb.get("detector"), "images": len(common), "op_threshold": op_thr,
                 "subsets": {}}
    for name, m in gt["subsets"].items():
        if not m.any():
            continue
        n = np.bincount(pos[m], minlength=len(imgs)).astype(float)
        ka = np.bincount(pos[m], weights=ha[m], minlength=len(imgs))
        kb = np.bincount(pos[m], weights=hb[m], minlength=len(imgs))
        wn = weights @ n
        diff = (weights @ kb - weights @ ka) / np.maximum(wn, 1)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        d = (kb.sum() - ka.sum()) / n.sum()
        out["subsets"][name] = {"n": int(n.sum()), "recall_a": round(ka.sum() / n.sum(), 4),
                                "recall_b": round(kb.sum() / n.sum(), 4), "diff": round(float(d), 4),
                                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                                "verdict": "better" if lo > 0 else "worse" if hi < 0 else "no clear change"}
    return out
