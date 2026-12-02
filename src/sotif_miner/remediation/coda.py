"""Phase 4: CODA2022 corner-case labels -> an RF-DETR fine-tuning dataset (plus Nexar replay frames).

CODA2022 ships COCO-style `annotations.json` + `images/`. Every box carries a `corner_case` flag, so ordinary road
users are labelled too. Its categories are mapped onto the pipeline's unified ontology (`ontology.yaml`, maps.coda)
so the fine-tuned detector drops straight into Stage 1; CODA names outside the map become "other" (an unknown
obstacle class the base COCO detector cannot output at all).

Anti-forgetting: Nexar *replay* frames, labelled by the current pipeline detector's cached confident detections
(pseudo-labels, no new labels needed), are mixed in. They are the target domain, so they also keep the fine-tuned
model calibrated on the dashcam footage Stage 1 actually mines. Held-out Nexar clips are never used.

The CODA2022 *test* set is never read here; it is only used by `eval.coda_eval`.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import unify_class
from ..schemas import Detection
from .manifest import CAT_ID, COCO_CATEGORIES


def find_annotations(root: Path) -> Path:
    """`root` may be the annotations file itself, or a folder holding `annotations.json` (any depth)."""
    root = Path(root)
    if root.is_file():
        return root
    direct = root / "annotations.json"
    if direct.exists():
        return direct
    found = sorted(root.rglob("annotations.json")) or sorted(root.rglob("*.json"))
    if not found:
        raise FileNotFoundError(f"no annotations.json under {root}")
    return found[0]


def load_coda(root: Path) -> tuple[dict, dict[str, Path]]:
    """(COCO dict, file_name -> image path). Images are found by file name anywhere under the annotation's folder."""
    ann = find_annotations(root)
    coco = json.loads(ann.read_text(encoding="utf-8"))
    base = ann.parent
    index: dict[str, Path] = {}
    for img in coco["images"]:
        p = base / img["file_name"]
        if p.exists():
            index[img["file_name"]] = p
    if len(index) < len(coco["images"]):
        by_name = {p.name: p for ext in ("*.jpg", "*.jpeg", "*.png") for p in base.rglob(ext)}
        for img in coco["images"]:
            if img["file_name"] not in index and Path(img["file_name"]).name in by_name:
                index[img["file_name"]] = by_name[Path(img["file_name"]).name]
    return coco, index


def class_map(coco: dict) -> dict[int, str]:
    """CODA category id -> unified class name."""
    return {c["id"]: unify_class(c["name"])[0] for c in coco["categories"]}


def _place(src: Path, dst: Path) -> None:
    """Hard-link when possible (same drive: no extra disk), else copy."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


@dataclass
class ReplayFrame:
    clip_id: str
    frame: int
    boxes: list[Detection]
    width: int
    height: int


def plan_replay(run: Path, n_frames: int, thresh: float, exclude: set[str] | None = None, seed: int = 0
                ) -> list[ReplayFrame]:
    """Pick `n_frames` frames spread over the run's cached clips (round-robin, random positions), labelled with the
    cached detector boxes scoring >= thresh. Clips in `exclude` (held-out) are skipped."""
    from ..mining.runner import load_log

    rng = random.Random(seed)
    exclude = exclude or set()
    caches = sorted(p for p in (Path(run) / "perception").glob("*.json.gz")
                    if p.name[: -len(".json.gz")] not in exclude)
    rng.shuffle(caches)
    if not caches or n_frames <= 0:
        return []
    per_clip = max(1, -(-n_frames // len(caches)))
    out: list[ReplayFrame] = []
    for cache in caches:
        if len(out) >= n_frames:
            break
        log = load_log(cache)
        if not log.frames:
            continue
        picks = rng.sample(range(len(log.frames)), min(per_clip, len(log.frames)))
        for k in sorted(picks)[: n_frames - len(out)]:
            fr = log.frames[k]
            boxes = [d for d in fr.detections if d.score >= thresh and d.cls in CAT_ID and d.cls != "other"]
            out.append(ReplayFrame(cache.name[: -len(".json.gz")], fr.frame, boxes, log.width, log.height))
    return out


def _ann(ann_id: int, image_id: int, cls: str, x: float, y: float, w: float, h: float, **extra) -> dict:
    return {"id": ann_id, "image_id": image_id, "category_id": CAT_ID[cls], "bbox": [x, y, w, h],
            "area": float(w * h), "iscrowd": 0, **extra}


def prepare_coda(coda_val: Path, out_dir: Path, replay: list[ReplayFrame] | None = None,
                 replay_images: dict[tuple[str, int], np.ndarray] | None = None, val_frac: float = 0.15,
                 min_box: float = 2.0, seed: int = 0) -> dict:
    """Write train/ valid/ test/ (test = copy of valid; RF-DETR wants the folder) with `_annotations.coco.json`.

    Splits are by image; replay frames are split the same way. Returns the summary (also saved as
    `coda_prepare.json`, with the category mapping in `class_map.json`)."""
    coco, index = load_coda(coda_val)
    cmap = class_map(coco)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_img: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    items: list[tuple[str, object]] = [("coda", img) for img in coco["images"] if img["file_name"] in index]
    missing = len(coco["images"]) - len(items)
    replay_images = replay_images or {}
    items += [("replay", r) for r in (replay or []) if (r.clip_id, r.frame) in replay_images]
    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = int(round(len(items) * val_frac))
    splits = {"valid": items[:n_val], "train": items[n_val:]}

    out_dir = Path(out_dir)
    summary: dict = {"source": str(find_annotations(coda_val)), "missing_images": missing,
                     "categories": [c["name"] for c in COCO_CATEGORIES], "splits": {}}
    mapped = Counter()
    for split, rows in splits.items():
        sd = out_dir / split
        sd.mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        ann_id = 1
        counts = Counter()
        for img_id, (kind, it) in enumerate(rows, start=1):
            if kind == "coda":
                fn = "coda_" + Path(it["file_name"]).name
                _place(index[it["file_name"]], sd / fn)
                w, h = it["width"], it["height"]
                for a in by_img.get(it["id"], []):
                    x, y, bw, bh = a["bbox"]
                    x, y = max(0.0, x), max(0.0, y)
                    bw, bh = min(bw, w - x), min(bh, h - y)
                    if bw < min_box or bh < min_box:
                        continue
                    cls = cmap[a["category_id"]]
                    mapped[(names[a["category_id"]], cls)] += 1
                    anns.append(_ann(ann_id, img_id, cls, x, y, bw, bh, corner_case=bool(a.get("corner_case"))))
                    ann_id += 1
                images.append({"id": img_id, "file_name": fn, "width": w, "height": h, "source": "coda",
                               "period": it.get("period"), "weather": it.get("weather")})
                counts["coda"] += 1
            else:
                r: ReplayFrame = it  # type: ignore[assignment]
                img = replay_images[(r.clip_id, r.frame)]
                h, w = img.shape[:2]
                sx, sy = w / max(r.width, 1), h / max(r.height, 1)
                fn = f"nexar_{r.clip_id}_{r.frame:06d}.jpg"
                if not (sd / fn).exists():
                    cv2.imwrite(str(sd / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                for d in r.boxes:
                    x1, y1, x2, y2 = d.box
                    x1, x2 = max(0.0, x1 * sx), min(float(w), x2 * sx)
                    y1, y2 = max(0.0, y1 * sy), min(float(h), y2 * sy)
                    if x2 - x1 < min_box or y2 - y1 < min_box:
                        continue
                    anns.append(_ann(ann_id, img_id, d.cls, x1, y1, x2 - x1, y2 - y1, corner_case=False))
                    ann_id += 1
                images.append({"id": img_id, "file_name": fn, "width": w, "height": h, "source": "nexar_replay"})
                counts["replay"] += 1
        (sd / "_annotations.coco.json").write_text(json.dumps(
            {"images": images, "annotations": anns, "categories": COCO_CATEGORIES}))
        summary["splits"][split] = {"images": len(images), "coda_images": counts["coda"],
                                    "replay_images": counts["replay"], "boxes": len(anns)}
    test = out_dir / "test"
    test.mkdir(parents=True, exist_ok=True)
    (test / "_annotations.coco.json").write_text((out_dir / "valid" / "_annotations.coco.json").read_text())
    for f in (out_dir / "valid").glob("*.jpg"):
        _place(f, test / f.name)

    table = [{"coda": k[0], "unified": k[1], "boxes": n} for k, n in sorted(mapped.items(), key=lambda kv: -kv[1])]
    (out_dir / "class_map.json").write_text(json.dumps(table, indent=2))
    per_unified = Counter()
    for row in table:
        per_unified[row["unified"]] += row["boxes"]
    summary["coda_boxes_per_class"] = dict(per_unified.most_common())
    summary["coda_categories_to_other"] = sorted(r["coda"] for r in table if r["unified"] == "other")
    (out_dir / "coda_prepare.json").write_text(json.dumps(summary, indent=2))
    return summary
