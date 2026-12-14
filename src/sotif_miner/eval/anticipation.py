"""Clip-level anticipation metrics, as used by the Nexar collision-prediction challenge and the BADAS paper.

Each test clip ends a time-to-event (TTE: 0.5, 1.0 or 1.5 s) before a collision or near-miss (positives) or before a
fake event time (negatives), and gets one score. The challenge metric is the mean over the three TTE groups of the
average precision within each group (mAP); BADAS (Table 3) reports AP and ROC AUC pooled over all clips. The miner
gives one score per 0.5 s step, so a clip score is an aggregate of the steps near the clip's end.
"""
from __future__ import annotations

import zlib

import numpy as np

AGGREGATIONS = ("last", "max_last2", "max")


def clip_score(t: np.ndarray, s: np.ndarray, how: str) -> float:
    """One score per clip from per-step scores `s` at times `t`: the last step, the max over the last 2 s, or the
    max over the whole clip. A clip without scored steps gets 0."""
    if len(s) == 0:
        return 0.0
    if how == "last":
        return float(s[np.argmax(t)])
    if how == "max_last2":
        return float(s[t >= t.max() - 2.0 + 1e-9].max())
    if how == "max":
        return float(s.max())
    raise ValueError(f"unknown aggregation {how!r}; use one of {AGGREGATIONS}")


def tte_group(x: float | None) -> float | None:
    """TTE in seconds rounded to the 0.5 s grid (accepts milliseconds too)."""
    if x is None or not np.isfinite(x):
        return None
    if x > 10:  # milliseconds
        x = x / 1000.0
    return round(x * 2) / 2


def assign_negative_groups(neg_ids: list[str], groups: list[float]) -> dict[str, float]:
    """Each negative clip counts in exactly one TTE group (as in the challenge, where every negative has one fake
    TTE). Used when negatives have no TTE of their own, or appear in several groups' cut folders."""
    g = sorted(groups)
    return {c: g[zlib.crc32(c.encode()) % len(g)] for c in neg_ids}


def _ap(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def _point(items: list[dict]) -> dict:
    y = np.array([1 if it["positive"] else 0 for it in items])
    s = np.array([it["score"] for it in items], dtype=float)
    g = np.array([it["tte"] for it in items], dtype=float)
    out = {"ap_pooled": _ap(y, s), "auc_pooled": _auc(y, s)}
    aps = []
    for grp in sorted(set(g.tolist())):
        m = g == grp
        a = _ap(y[m], s[m])
        out[f"ap_{int(round(grp * 1000))}"] = a
        aps.append(a)
    out["map"] = float(np.nanmean(aps)) if aps and not all(np.isnan(aps)) else float("nan")
    return out


def anticipation_metrics(items: list[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    """items: {"clip_id", "positive", "tte" (s), "score"}. Returns point values and clip-bootstrap 95% CIs
    (positives and negatives resampled separately, so every draw keeps both classes)."""
    items = [it for it in items if it.get("tte") is not None]
    point = _point(items)
    out = {k: {"value": v} for k, v in point.items()}
    out["n_positive"] = sum(bool(it["positive"]) for it in items)
    out["n_negative"] = sum(not it["positive"] for it in items)
    if n_boot:
        rng = np.random.default_rng(seed)
        pos = [it for it in items if it["positive"]]
        neg = [it for it in items if not it["positive"]]
        draws = {k: [] for k in point}
        for _ in range(n_boot):
            b = [pos[i] for i in rng.integers(0, len(pos), len(pos))] + \
                [neg[i] for i in rng.integers(0, len(neg), len(neg))]
            p = _point(b)
            for k in draws:
                draws[k].append(p.get(k, float("nan")))
        for k, v in draws.items():
            v = np.array(v, dtype=float)
            v = v[np.isfinite(v)]
            if len(v):
                out[k]["ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


# Published results on the same 1,344 Nexar test clips (BADAS paper, arXiv 2510.14876, Table 3; models trained on
# Nexar's 1,500 public training clips except BADAS 1.0). Pooled AP and ROC AUC over all test clips.
PUBLISHED_NEXAR_TEST = [
    ("UString (RNN, frame + object features)", 0.48, 0.48),
    ("DSTA (spatio-temporal attention)", 0.53, 0.54),
    ("FCW ADAS (YOLOv11 + lane rules)", 0.58, 0.64),
    ("BADAS-Open (V-JEPA2 ViT-L, end to end)", 0.86, 0.88),
    ("BADAS 1.0 (same, 40k proprietary clips)", 0.91, 0.91),
]
