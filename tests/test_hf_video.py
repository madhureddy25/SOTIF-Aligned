"""Native-video judge: frame sampling (no model download) and the validate-and-retry loop with a fake model."""

import json

import cv2
import numpy as np
import pytest
from pydantic import BaseModel

from sotif_miner.vlm.base import VLMError
from sotif_miner.vlm.hf_video import HFVideoBackend, read_video


def _clip(path, seconds=5, fps=30, size=(1280, 720)):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for k in range(seconds * fps):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        img[:, :, 2] = k % 256                                     # red channel encodes the frame index (BGR)
        vw.write(img)
    vw.release()
    return path


def test_read_video_samples_at_fps_even_and_small(tmp_path):
    frames, used = read_video(_clip(tmp_path / "a.mp4"), fps=4, max_frames=32, max_side=448)
    t, h, w, c = frames.shape
    assert t == 20 and t % 2 == 0 and c == 3                     # 5 s x 4/s
    assert max(h, w) <= 448 and h % 32 == 0 and w % 32 == 0
    assert 3.5 < used < 4.5
    assert frames[0, ..., 0].mean() < frames[-1, ..., 0].mean()  # RGB order, first -> last in time


def test_read_video_caps_frames(tmp_path):
    frames, used = read_video(_clip(tmp_path / "b.mp4", seconds=10), fps=4, max_frames=15)
    assert len(frames) == 14 and used < 4                        # capped, even, rate lowered to match


class Verdict(BaseModel):
    verdict: str
    confidence: float


def test_retry_once_then_count(tmp_path):
    clip = _clip(tmp_path / "c.mp4", seconds=2, size=(320, 240))
    b = HFVideoBackend(model=object(), processor=object())
    answers = iter(["not json", json.dumps({"verdict": "normal", "confidence": 0.9})])
    b._run = lambda frames, fps, prompt, system: next(answers)
    out = b.generate_video(clip, "what happens?", Verdict, system="judge")
    assert out.verdict == "normal" and b.stats.calls == 1 and b.stats.invalid_json == 1
    b._run = lambda *a: "still not json"
    with pytest.raises(VLMError):
        b.generate_video(clip, "what happens?", Verdict)
    assert b.stats.failures == 1
