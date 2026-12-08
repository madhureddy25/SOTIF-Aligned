"""Candidate Stage-1 cues for the autoresearch sweep (`sotif-miner autoresearch-sweep`).

Each cue maps one 0.5 s step (its frames plus the ~2 s before) to a float, computed from cached tracks and the
tracker's camera-motion estimate only (no pixels, no labels, no clip identity). The sweep tries them one at a time on
top of the cues already kept, and the fixed referee decides; `experimental.KEPT` lists the survivors.

Motivation per cue is in its docstring. Image coordinates: boxes (x1, y1, x2, y2) in a w x h frame, y grows down; the
horizon is taken at 0.45 h, as in `signals.in_ego_corridor`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..schemas import FrameRecord
from .signals import ROAD_USERS, VRU, _lead_series, in_ego_corridor

Frames = list[FrameRecord]


@dataclass(frozen=True)
class Cue:
    spec: tuple[str, int, float]  # (signal, direction, MAD floor) as in scorer.FEATURES
    fn: Callable[[Frames, Frames, float, int, int], float]


def _hist(frames: Frames, prev: Frames, fps: float, seconds: float = 1.5) -> Frames:
    return prev[-int(round(seconds * fps)):] + frames


def _slope(ts, ys) -> float:
    ts, ys = np.asarray(ts, float), np.asarray(ys, float)
    if len(ts) < 3 or np.ptp(ts) < 0.3:
        return 0.0
    return float(np.polyfit(ts, ys, 1)[0])


def _tracks(hist: Frames, keep=lambda t: True) -> dict[int, list[tuple[float, tuple]]]:
    out: dict[int, list[tuple[float, tuple]]] = {}
    for f in hist:
        for t in f.tracks:
            if t.cls in ROAD_USERS and keep(t):
                out.setdefault(t.track_id, []).append((f.t, t.box))
    return out


def _log_width_rate(series: list[tuple[float, tuple]], last_s: float = 1.0) -> float:
    if not series:
        return 0.0
    t_end = series[-1][0]
    pts = [(t, np.log(max(b[2] - b[0], 1.0))) for t, b in series if t >= t_end - last_s]
    return _slope([p[0] for p in pts], [p[1] for p in pts])


def _in_corridor_at(box, w: int, h: int, cx0: float) -> bool:
    """`in_ego_corridor` with the corridor centre moved to cx0 (for a curving path)."""
    cx, by = (box[0] + box[2]) / 2, box[3]
    if by < 0.45 * h or (box[2] - box[0]) < 0.03 * w:
        return False
    u = min(1.0, max(0.0, (by - 0.45 * h) / (0.55 * h)))
    return abs(cx - cx0) <= (0.15 + 0.20 * u) * w


def _curve_centre(hist: Frames, w: int, lookahead_frames: float = 8.0) -> float:
    """Where the ego path heads: the camera's yaw shifts image content by ego_dx per frame, so the path ahead lies
    lookahead_frames x (-ego_dx) from the image centre (clamped to the middle half of the image)."""
    dx = float(np.mean([f.ego_dx for f in hist])) if hist else 0.0
    return float(np.clip(w / 2 - lookahead_frames * dx, 0.25 * w, 0.75 * w))


def _curve_lead(frames, prev, fps, w, h):
    hist = _hist(frames, prev, fps)
    cx0 = _curve_centre(hist, w)
    for f in reversed(hist):
        cand = [t for t in f.tracks if t.cls in ROAD_USERS and _in_corridor_at(t.box, w, h, cx0)]
        if cand:
            lead = max(cand, key=lambda t: t.box[3]).track_id
            return [(g.t, t.box) for g in hist for t in g.tracks if t.track_id == lead]
    return []


def curve_lead_size(frames, prev, fps, w, h) -> float:
    """Lead vehicle in a corridor that follows the ego car's turn (camera yaw), not a fixed straight trapezoid:
    on curves the straight corridor picks cars in the neighbouring lane (cheap Step-2 lane proxy)."""
    s = _curve_lead(frames, prev, fps, w, h)
    return (s[-1][1][2] - s[-1][1][0]) / w if s else 0.0


def curve_lead_inv_ttc(frames, prev, fps, w, h) -> float:
    """Closing rate (d ln width / dt, ~1/TTC) of the curve-corridor lead."""
    return _log_width_rate(_curve_lead(frames, prev, fps, w, h))


def adjacent_closing(frames, prev, fps, w, h) -> float:
    """Fastest closing of a road user in the lower image *outside* the ego corridor: lets the model discount looming
    traffic in neighbouring lanes (the most-tagged false-alarm cause)."""
    hist = _hist(frames, prev, fps)
    tr = _tracks(hist, lambda t: t.box[3] >= 0.45 * h and (t.box[2] - t.box[0]) >= 0.03 * w
                 and not in_ego_corridor(t.box, w, h))
    return max((_log_width_rate(s) for s in tr.values()), default=0.0)


def any_closing(frames, prev, fps, w, h) -> float:
    """Fastest closing of any road user in the lower image, corridor or not (a superset of ego-path looming)."""
    hist = _hist(frames, prev, fps)
    tr = _tracks(hist, lambda t: t.box[3] >= 0.45 * h and (t.box[2] - t.box[0]) >= 0.03 * w)
    return max((_log_width_rate(s) for s in tr.values()), default=0.0)


def n_closing_corridor(frames, prev, fps, w, h) -> float:
    """How many road users in the ego corridor close faster than TTC ~3 s (one closing car vs. a converging scene)."""
    hist = _hist(frames, prev, fps)
    tr = _tracks(hist, lambda t: in_ego_corridor(t.box, w, h))
    return float(sum(_log_width_rate(s) > 0.33 for s in tr.values()))


def lead_ground_approach(frames, prev, fps, w, h) -> float:
    """Rate at which the lead's box bottom moves down the image (toward the camera on a flat road): a distance
    cue independent of box width, which jitters with partial occlusion."""
    _, sr = _lead_series(_hist(frames, prev, fps), w, h)
    if not sr:
        return 0.0
    t_end = sr[-1][0]
    pts = [(t, b / h) for t, _, b in sr if t >= t_end - 1.0]
    return _slope([p[0] for p in pts], [p[1] for p in pts])


def log_headway(frames, prev, fps, w, h) -> float:
    """Time-headway proxy: ground-plane distance to the lead (1 / (bottom - horizon)) over ego speed (expansion
    rate). Low = following too close for the speed; stopped or lead-less scenes saturate high."""
    hist = _hist(frames, prev, fps)
    _, sr = _lead_series(hist, w, h)
    if not sr:
        return 5.0
    dist = 1.0 / max(sr[-1][2] / h - 0.45, 0.02)
    speed = max(float(np.mean([f.ego_scale - 1.0 for f in hist])), 1e-4)
    return float(min(5.0, np.log(dist / 50.0) - np.log(speed)))


def ego_stopped(frames, prev, fps, w, h) -> float:
    """Share of the last ~2 s in which the camera barely moves (stopped or creeping traffic): a context in which
    looming boxes mean little."""
    hist = _hist(frames, prev, fps, 2.0)
    if not hist:
        return 0.0
    return float(np.mean([abs(f.ego_scale - 1.0) < 0.0015 and abs(f.ego_dx) < 0.5 and abs(f.ego_dy) < 0.5
                          for f in hist]))


def lead_offset(frames, prev, fps, w, h) -> float:
    """Lateral offset of the lead from the image centre (0 = straight ahead): lane-relative position proxy."""
    hist = _hist(frames, prev, fps)
    lead, sr = _lead_series(hist, w, h)
    if lead is None:
        return 0.5
    box = next((t.box for f in reversed(hist) for t in f.tracks if t.track_id == lead), None)
    return abs((box[0] + box[2]) / 2 - w / 2) / w if box else 0.5


def edge_close_vehicles(frames, prev, fps, w, h) -> float:
    """Large road users touching the left/right image edge (passing or parked right next to the car)."""
    last = frames[-1]
    return float(sum(t.cls in ROAD_USERS and (t.box[3] - t.box[1]) > 0.2 * h and (t.box[0] < 0.1 * w or t.box[2] > 0.9 * w)
                     for t in last.tracks))


def vru_closing(frames, prev, fps, w, h) -> float:
    """Fastest growth (d ln height / dt) of a pedestrian/cyclist/motorcyclist in the lower image."""
    hist = _hist(frames, prev, fps)
    best = 0.0
    series: dict[int, list[tuple[float, float]]] = {}
    for f in hist:
        for t in f.tracks:
            if t.cls in VRU and t.box[3] >= 0.45 * h:
                series.setdefault(t.track_id, []).append((f.t, np.log(max(t.box[3] - t.box[1], 1.0))))
    for s in series.values():
        best = max(best, _slope([p[0] for p in s], [p[1] for p in s]))
    return best


def lead_accel_quad(frames, prev, fps, w, h) -> float:
    """Curvature of the lead's log width over ~2 s (quadratic fit): closing that speeds up = the lead brakes hard."""
    _, sr = _lead_series(_hist(frames, prev, fps, 2.0), w, h)
    if len(sr) < 6:
        return 0.0
    ts, ws, _ = np.array(sr).T
    if np.ptp(ts) < 1.2:
        return 0.0
    return float(2 * np.polyfit(ts - ts[-1], np.log(ws), 2)[0])


def lead_switch_close(frames, prev, fps, w, h) -> float:
    """A different road user became the (close) lead within the last ~1 s: a cut-in or a car pulling in ahead."""
    hist = _hist(frames, prev, fps, 1.0)
    leads = []
    for f in hist:
        cand = [t for t in f.tracks if t.cls in ROAD_USERS and in_ego_corridor(t.box, w, h)]
        if cand:
            leads.append(max(cand, key=lambda t: t.box[3]))
    if len(leads) < 2 or leads[-1].track_id == leads[0].track_id:
        return 0.0
    return float((leads[-1].box[2] - leads[-1].box[0]) / w)


def brake_no_conflict(frames, prev, fps, w, h) -> float:
    """The car's own braking with no road user closing in (journal #20: 13% of false alarms are hard braking with
    no conflict, vs 4% of random normal driving). Braking = drop of the camera's expansion rate vs. the previous
    ~1 s (as e.decel); damped by the fastest closing road user in the lower image, so braking *for* someone scores
    low. High = "the car slowed, nothing was coming": evidence against a near-miss."""
    ref = prev[-int(round(fps)):]
    cur = np.mean([f.ego_scale - 1.0 for f in frames]) if frames else 0.0
    base = np.mean([f.ego_scale - 1.0 for f in ref]) if ref else cur
    decel = max(float(base - cur), 0.0)
    closing = max(any_closing(frames, prev, fps, w, h), 0.0)
    return decel * float(np.exp(-closing / 0.3))


CUES: dict[str, Cue] = {
    "z.curve_lead_size": Cue(("continuity", +1, 0.02), curve_lead_size),
    "z.curve_lead_inv_ttc": Cue(("continuity", +1, 0.1), curve_lead_inv_ttc),
    "z.adjacent_closing": Cue(("continuity", +1, 0.1), adjacent_closing),
    "z.any_closing": Cue(("continuity", +1, 0.1), any_closing),
    "z.n_closing_corridor": Cue(("continuity", +1, 0.5), n_closing_corridor),
    "z.lead_ground_approach": Cue(("continuity", +1, 0.01), lead_ground_approach),
    "z.log_headway": Cue(("continuity", -1, 0.2), log_headway),
    "z.ego_stopped": Cue(("continuity", +1, 0.1), ego_stopped),
    "z.lead_offset": Cue(("continuity", -1, 0.02), lead_offset),
    "z.edge_close_vehicles": Cue(("continuity", +1, 0.5), edge_close_vehicles),
    "z.vru_closing": Cue(("continuity", +1, 0.1), vru_closing),
    "z.lead_accel_quad": Cue(("continuity", +1, 0.15), lead_accel_quad),
    "z.lead_switch_close": Cue(("continuity", +1, 0.02), lead_switch_close),
    "z.brake_no_conflict": Cue(("continuity", -1, 0.001), brake_no_conflict),
}
