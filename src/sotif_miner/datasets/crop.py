"""Cut a cached perception log to a shorter clip (journal #26: how much context does the miner need?).

The Car Crash Dataset clips are 5 s long; Nexar clips are ~40 s. To separate "short clip" from "new footage",
Nexar clips are cut to the same length from their cached perception (no detector re-run) and scored exactly as a
5 s clip would be: frames and time restart at 0, a track seen for the first time in the cut counts as new (a fresh
tracker would start it there), and track terminations of tracks never seen in the cut are dropped.

Positive cuts end a random 0.4-2.0 s after the event (the 10-90% range of the Car Crash Dataset, whose accidents
start 3.0-4.6 s into 5 s clips); negative cuts start at a random time. Cut starts sit on the step grid so the
per-step keyframe embeddings stay aligned.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..mining.runner import PerceptionLog


@dataclass
class CroppedClip:
    """A labelled clip seen through a cut: same labels and conditions, times shifted to the cut."""

    base: object
    t0: float
    length: float
    event_s: float | None
    alert_s: float | None

    def __getattr__(self, name):  # light, weather, scene, path, split, time_to_accident, ...
        return getattr(self.base, name)

    @property
    def positive(self) -> bool:
        return self.base.positive

    @property
    def clip_id(self) -> str:
        return self.base.clip_id

    @property
    def duration_s(self) -> float:
        return self.length

    @property
    def truncated(self) -> bool:
        return False

    def event_in_clip_s(self) -> float | None:
        return self.event_s if self.positive else None

    def alert_in_clip_s(self) -> float | None:
        return self.alert_s if self.positive else None


def choose_window(duration: float, length: float, event: float | None, rng: np.random.Generator,
                  post: tuple[float, float] = (0.4, 2.0)) -> tuple[float, float]:
    """(t0, t1) of the cut. length <= 0 or >= duration keeps the whole clip."""
    if length <= 0 or length >= duration:
        return 0.0, duration
    if event is not None:
        t0 = event + rng.uniform(*post) - length
    else:
        t0 = rng.uniform(0.0, duration - length)
    t0 = float(min(max(t0, 0.0), duration - length))
    return t0, t0 + length


def crop_log(log: PerceptionLog, t0: float, t1: float, step_s: float) -> tuple[PerceptionLog, float]:
    """Cut `log` to [t0, t1); returns the cut log (time and frames from 0) and the actual start time used."""
    step = max(1, int(round(step_s * log.fps)))
    frames = log.frames
    i0 = next((i for i, f in enumerate(frames) if f.t >= t0 - 1e-6 and f.frame % step == 0), None)
    if i0 is None:
        i0 = next(i for i, f in enumerate(frames) if f.frame % step == 0)
    start_t, f0 = frames[i0].t, frames[i0].frame
    end_t = start_t + (t1 - t0)
    seen: set[int] = set()
    out = []
    for f in frames[i0:]:
        if f.t >= end_t - 1e-6:
            break
        term = [i for i in f.terminated_ids if i in seen]
        tracks = []
        for tr in f.tracks:
            tracks.append(replace_track(tr, f.frame - f0, tr.is_new or tr.track_id not in seen))
            seen.add(tr.track_id)
        out.append(f.model_copy(update={"frame": f.frame - f0, "t": round(f.t - start_t, 4), "tracks": tracks,
                                        "terminated_ids": term}))
    last = out[-1].frame + f0 if out else f0
    keep = [k for k, sf in enumerate(log.step_frames) if f0 <= sf <= last]
    emb = None
    if log.step_embeddings is not None and keep:
        emb = log.step_embeddings[keep[0]: keep[-1] + 1]
    cut = replace(log, frames=out, step_frames=[log.step_frames[k] - f0 for k in keep], step_embeddings=emb)
    return cut, float(start_t)


def replace_track(tr, frame: int, is_new: bool):
    return tr.model_copy(update={"frame": frame, "is_new": bool(is_new)})
