"""Catalog cues for the autoresearch sweep: well-defined everywhere, and each measures what it claims."""

import math

import numpy as np

from sotif_miner.mining.cue_catalog import CUES
from sotif_miner.schemas import FrameRecord, TrackState

W, H, FPS = 640, 360, 10.0


def _frames(box_fn=None, n=25, cls="car", **ego):
    out = []
    for i in range(n):
        b = box_fn(i) if box_fn else None
        tracks = [] if b is None else [TrackState(track_id=1, frame=i, box=b, score=0.9, cls=cls)]
        out.append(FrameRecord(frame=i, t=i / FPS, detections=[], tracks=tracks, **ego))
    return out


def _cue(name, fr):
    return CUES[name].fn(fr[-5:], fr[:-5], FPS, W, H)


def _grow(cx, w0=60, rate=0.3):
    def box(i):
        w = w0 * math.exp(rate * i / FPS)
        return (cx - w / 2, 300 - 0.6 * w, cx + w / 2, 300.0)
    return box


def test_every_cue_is_finite_on_empty_and_busy_scenes():
    scenes = [_frames(), _frames(_grow(320)), _frames(_grow(560), ego_dx=-20.0),
              _frames(lambda i: (300.0, 150.0, 340.0, 330.0), cls="person"), _frames(ego_scale=1.03)]
    for name, cue in CUES.items():
        assert name.startswith("z.") and len(cue.spec) == 3
        for fr in scenes:
            assert np.isfinite(_cue(name, fr)), name


def test_curve_corridor_follows_the_turn():
    """Turning right (image content moves left, ego_dx < 0): a car right of the straight corridor is the lead."""
    fr = _frames(_grow(560), ego_dx=-20.0)
    assert _cue("z.curve_lead_size", fr) > 0 and _cue("z.curve_lead_inv_ttc", fr) > 0.2
    straight = _frames(_grow(560))                            # no turn: the same car is not in the corridor
    assert _cue("z.curve_lead_size", straight) == 0.0


def test_adjacent_and_any_closing():
    side = _frames(_grow(560))
    assert _cue("z.adjacent_closing", side) > 0.2 and _cue("z.any_closing", side) >= _cue("z.adjacent_closing", side)
    ahead = _frames(_grow(320, rate=0.5))                    # TTC ~2 s: faster than the 0.33/s threshold
    assert _cue("z.adjacent_closing", ahead) == 0.0 and _cue("z.n_closing_corridor", ahead) == 1.0


def test_stopped_and_moving_ego():
    assert _cue("z.ego_stopped", _frames(ego_scale=1.0)) == 1.0
    assert _cue("z.ego_stopped", _frames(ego_scale=1.03)) == 0.0
    near = _frames(lambda i: (260.0, 200.0, 380.0, 340.0), ego_scale=1.03)
    far = _frames(lambda i: (300.0, 170.0, 340.0, 190.0), ego_scale=1.03)
    assert _cue("z.log_headway", near) < _cue("z.log_headway", far)


def test_braking_lead_and_vru():
    braking = _frames(lambda i: _grow(320, rate=0.0)(i) if i < 10 else _grow(320, rate=0.05 * (i - 10))(i), n=30)
    assert _cue("z.lead_accel_quad", braking) > 0
    ped = _frames(lambda i: (300.0, 300.0 - 4 * i, 330.0, 330.0), cls="person")
    assert _cue("z.vru_closing", ped) > 0.1


def _braking(box_fn=None, n=25):
    """Expansion 1.02 per frame, dropping to 1.005 in the last 5 frames (the step): the car brakes."""
    fr = _frames(box_fn, n, ego_scale=1.02)
    for f in fr[-5:]:
        f.ego_scale = 1.005
    return fr


def test_brake_no_conflict_is_braking_with_nothing_coming():
    alone = _cue("z.brake_no_conflict", _braking())
    assert alone > 0.01                                        # braked by ~0.015 expansion, nothing closing
    assert _cue("z.brake_no_conflict", _frames(ego_scale=1.02)) == 0.0     # cruising: no braking
    for_a_car = _cue("z.brake_no_conflict", _braking(_grow(320, rate=0.8)))
    assert for_a_car < 0.2 * alone                             # braking for a closing car scores low
