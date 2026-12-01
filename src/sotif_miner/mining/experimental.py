"""THE file the autoresearch loop edits (autoresearch/program.md). Nothing else is changed by the loop.

Two ways to add Stage-1 cues:
* KEPT: names from `cue_catalog.CUES` - set by `sotif-miner autoresearch-sweep` (the PowerShell loop), which tries
  every catalog cue against the fixed referee and writes the survivors here;
* CUSTOM / custom_features: hand- or agent-written cues (the Claude Code loop edits these).

The fixed referee (`sotif-miner autoresearch-eval`) computes them from the cached perception logs, trains the learned
Stage 1 with them (5-fold CV over the 1,300 training clips, several seeds), and decides keep or discard. The 200
held-out clips are never touched by the loop.

Contract for custom cues:
* CUSTOM: name -> (signal, direction, MAD floor), exactly like `scorer.FEATURES`. Names must start with "z.".
  The learned model reads them; the hand-weighted rule scorer ignores them.
* custom_features(frames, prev_frames, fps, w, h) -> {name: float} for one 0.5 s step. `frames` are the step's
  FrameRecords, `prev_frames` the preceding ~2 s; boxes are (x1, y1, x2, y2) pixels in a w x h image. Return every
  name in CUSTOM (use 0.0 when undefined). Must be deterministic and fast (pure Python/numpy, no I/O).
Helpers worth reusing: `signals.in_ego_corridor`, `signals._lead_series`, `signals._approach_rates`, `cue_catalog`.
"""

from __future__ import annotations

from ..schemas import FrameRecord
from .cue_catalog import CUES

KEPT: list[str] = ['z.edge_close_vehicles']

CUSTOM: dict[str, tuple[str, int, float]] = {}


def custom_features(frames: list[FrameRecord], prev_frames: list[FrameRecord], fps: float, w: int, h: int
                    ) -> dict[str, float]:
    return {}


EXP_FEATURES: dict[str, tuple[str, int, float]] = {**{n: CUES[n].spec for n in KEPT}, **CUSTOM}


def extra_features(frames: list[FrameRecord], prev_frames: list[FrameRecord], fps: float, w: int, h: int
                   ) -> dict[str, float]:
    out = {n: CUES[n].fn(frames, prev_frames, fps, w, h) for n in KEPT}
    out.update(custom_features(frames, prev_frames, fps, w, h))
    return out
