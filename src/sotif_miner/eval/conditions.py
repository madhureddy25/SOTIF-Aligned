"""Independent check of the scene-condition tags on diagnosis cards against the dataset's own annotations.

The diagnosis VLM tags each event's illumination and weather from full frames (the card's `scene` audit). Nexar's
annotators labelled every clip's light conditions and weather without seeing our pipeline, so agreement between
the two is an independent check of the environmental part of the SOTIF triggering-condition tags. It says nothing
about the kinematic or causal tags (those need the expert check).
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .review import cohen_kappa, wilson


def card_light(v: str | None) -> str | None:
    v = (v or "").lower()
    if v in ("day", "glare"):
        return "day"
    if v in ("night", "dusk_dawn"):
        return "dark"
    return None  # tunnel / unknown: no comparable label


def nexar_light(v: str | None) -> str | None:
    v = (v or "").strip().lower()
    if not v:
        return None
    if any(k in v for k in ("dark", "night", "low", "dusk", "dawn")):
        return "dark"
    if any(k in v for k in ("normal", "day", "light", "bright")):
        return "day"
    return None


def card_weather(v: str | None) -> str | None:
    v = (v or "").lower()
    return v if v in ("clear", "rain", "snow", "fog") else None


def nexar_weather(v: str | None) -> str | None:
    v = (v or "").strip().lower()
    if not v:
        return None
    for k, out in (("rain", "rain"), ("snow", "snow"), ("fog", "fog"), ("mist", "fog"), ("haz", "fog"),
                   ("clear", "clear"), ("sun", "clear"), ("cloud", "clear"), ("normal", "clear")):
        if k in v:
            return out
    return None


def _axis(pairs: list[tuple[str, str, str]], n_boot: int, seed: int) -> dict:
    """pairs: (clip_id, card value, dataset value). Kappa with a clip-bootstrap CI (several cards per clip)."""
    if not pairs:
        return {"n": 0}
    a = [p[1] for p in pairs]
    b = [p[2] for p in pairs]
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    acc, lo, hi = wilson(agree, len(pairs))
    out = {"n": len(pairs), "n_clips": len({p[0] for p in pairs}), "agreement": acc, "agreement_ci95": [lo, hi],
           "kappa": cohen_kappa(a, b),
           "confusion": {f"{x}|{y}": n for (x, y), n in sorted(Counter(zip(a, b, strict=True)).items())}}
    if n_boot:
        by_clip: dict[str, list[tuple[str, str]]] = {}
        for c, x, y in pairs:
            by_clip.setdefault(c, []).append((x, y))
        ids = list(by_clip)
        rng = np.random.default_rng(seed)
        ks = []
        for _ in range(n_boot):
            draw = [p for i in rng.integers(0, len(ids), len(ids)) for p in by_clip[ids[i]]]
            k = cohen_kappa([p[0] for p in draw], [p[1] for p in draw])
            if np.isfinite(k):
                ks.append(k)
        if ks:
            out["kappa_ci95"] = [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))]
    return out


def clip_of(window_id: str) -> str:
    """Cards carry their window's id (`<clip>_w000`, mining/scorer.py); the dataset labels are per clip."""
    return re.sub(r"_w\d+$", "", window_id)


def condition_agreement(cards: list[dict], meta: dict[str, tuple[str, str]], n_boot: int = 1000,
                        seed: int = 0) -> dict:
    """cards: diagnosis cards (clip_id, scene.illumination, scene.weather). meta: clip_id -> (light, weather) as
    annotated in the dataset. Returns agreement and kappa per axis, plus the raw dataset values seen."""
    light, weather = [], []
    raw = {"dataset_light": Counter(), "dataset_weather": Counter()}
    for c in cards:
        cid = clip_of(c.get("clip_id", ""))
        m = meta.get(cid)
        if m is None:
            continue
        sc = c.get("scene") or {}
        raw["dataset_light"][m[0]] += 1
        raw["dataset_weather"][m[1]] += 1
        x, y = card_light(sc.get("illumination")), nexar_light(m[0])
        if x and y:
            light.append((cid, x, y))
        x, y = card_weather(sc.get("weather")), nexar_weather(m[1])
        if x and y:
            weather.append((cid, x, y))
    return {"light": _axis(light, n_boot, seed), "weather": _axis(weather, n_boot, seed + 1),
            "dataset_values": {k: dict(v) for k, v in raw.items()}}
