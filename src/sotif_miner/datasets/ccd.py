"""Car Crash Dataset (CCD; Bao, Yu & Kong, ACM MM 2020) loader - a second mining dataset.

Source: https://github.com/Cogito2012/CarCrashDataset (Google Drive). Expected layout after download, anywhere
under `root`:

    .../videos/Crash-1500/000001.mp4 ... 001500.mp4     crash clips (YouTube dashcams, many countries)
    .../videos/Normal/000001.mp4 ... 003000.mp4         normal driving (sampled from BDD100K)
    .../videos/Crash-1500.txt                           one line per crash clip

Every clip is 50 frames at 10 fps (5 s). An annotation line is
`vid,[l1,...,l50],startframe,youtubeID,timing,weather,egoinvolve`: per-frame 0/1 accident labels (the first 1 is the
accident onset), Day/Night, Normal/Snowy/Rainy and whether the camera car is involved. The parser also accepts the
labels separated by spaces or written as one 50-character 0/1 string.

Clips map onto the Nexar clip interface, so mining and `nexar-eval --dataset ccd` work unchanged: there is no alert
time (the onset is used), light = day/night, weather = clear/snow/rain, scene = ego_involved / other_vehicles
(crashes) or normal (BDD100K clips).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2

from .nexar import NexarClip

ANNOTATION = "Crash-1500.txt"
_LINE = re.compile(r"^\s*([^,\s\[]+)\s*[,\s]\s*\[([^\]]*)\]\s*,?\s*(.*)$")


def _yes(x: str) -> bool | None:
    x = x.strip().lower()
    if x in ("1", "true", "yes", "y"):
        return True
    if x in ("0", "false", "no", "n"):
        return False
    return None


def parse_line(line: str) -> dict | None:
    """One annotation line -> {vid, labels, startframe, youtube_id, timing, weather, ego}; None if unreadable."""
    line = line.strip()
    if not line:
        return None
    m = _LINE.match(line)
    if m:
        vid, lab, rest = m.groups()
        labels = [int(x) for x in re.split(r"[,\s]+", lab.strip()) if x]
        others = [x.strip() for x in re.split(r"[,\s]+", rest.strip()) if x.strip()]
    else:  # whitespace / comma separated, labels as one 0/1 string
        tok = [x for x in re.split(r"[,\s]+", line) if x]
        if len(tok) < 2 or not set(tok[1]) <= {"0", "1"}:
            return None
        vid, labels, others = tok[0], [int(c) for c in tok[1]], tok[2:]
    others += [""] * (5 - len(others))
    return {"vid": vid.zfill(6), "labels": labels, "startframe": others[0], "youtube_id": others[1],
            "timing": others[2], "weather": others[3], "ego": _yes(others[4])}


def read_annotations(path: Path) -> dict[str, dict]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        a = parse_line(line)
        if a is not None:
            out[a["vid"]] = a
    return out


@dataclass
class CCDClip(NexarClip):
    onset_frame: int | None = None
    ego_involved: bool | None = None

    @property
    def clip_id(self) -> str:
        return f"ccd_{'crash' if self.positive else 'normal'}_{self.path.stem}"

    @property
    def truncated(self) -> bool:
        return False

    @cached_property
    def fps(self) -> float:
        cap = cv2.VideoCapture(str(self.path))
        try:
            return float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
        finally:
            cap.release()

    def event_in_clip_s(self) -> float | None:
        if not self.positive or self.onset_frame is None:
            return None
        return self.onset_frame / (self.fps if self.path.exists() else 10.0)

    def alert_in_clip_s(self) -> float | None:
        return None


def find_layout(root: str | Path) -> tuple[Path, Path, Path]:
    """(annotation file, crash folder, normal folder) found anywhere under root."""
    root = Path(root)
    hits = sorted(root.rglob(ANNOTATION))
    if not hits:
        raise FileNotFoundError(f"{ANNOTATION} not found under {root} (download the CCD 'videos' folder)")
    base = hits[0].parent
    crash, normal = base / "Crash-1500", base / "Normal"
    if not crash.is_dir():
        crash = next((p for p in root.rglob("Crash-1500") if p.is_dir()), crash)
    if not normal.is_dir():
        normal = next((p for p in root.rglob("Normal") if p.is_dir()), normal)
    return hits[0], crash, normal


def _cond(timing: str, weather: str) -> tuple[str, str]:
    light = {"day": "day", "night": "night"}.get(timing.strip().lower(), "unknown")
    w = {"normal": "clear", "snowy": "snow", "rainy": "rain"}.get(weather.strip().lower(), "unknown")
    return light, w


def load_ccd(root: str | Path, labels: tuple[str, ...] = ("positive", "negative"), limit: int | None = None,
             skip: int = 0, require_video: bool = True) -> list[CCDClip]:
    """Crash clips with an accident frame (positives) and BDD100K normal clips (negatives), sorted by name.
    `limit`/`skip` apply per label, as for Nexar."""
    ann_file, crash_dir, normal_dir = find_layout(root)
    clips: list[CCDClip] = []
    if "positive" in labels:
        ann = read_annotations(ann_file)
        pos = []
        for vid, a in sorted(ann.items()):
            p = crash_dir / f"{vid}.mp4"
            if (require_video and not p.exists()) or 1 not in a["labels"]:
                continue
            light, weather = _cond(a["timing"], a["weather"])
            scene = {True: "ego_involved", False: "other_vehicles"}.get(a["ego"], "unknown")
            pos.append(CCDClip(path=p, split="ccd", positive=True, time_of_event=None, time_of_alert=None,
                               light=light, weather=weather, scene=scene, time_to_accident=None,
                               onset_frame=a["labels"].index(1), ego_involved=a["ego"]))
        pos = pos[skip:]
        clips += pos[:limit] if limit else pos
    if "negative" in labels:
        neg = [CCDClip(path=p, split="ccd", positive=False, time_of_event=None, time_of_alert=None, light="unknown",
                       weather="unknown", scene="normal", time_to_accident=None)
               for p in sorted(normal_dir.glob("*.mp4"))]
        neg = neg[skip:]
        clips += neg[:limit] if limit else neg
    return clips
