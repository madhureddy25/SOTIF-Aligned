"""Native-video VLM backend (Hugging Face transformers, Qwen3-VL family).

The Ollama/vLLM judges get a handful of still frames. This backend gives the model the clip itself as a video:
frames sampled at `fps` (default 4/s, up to `max_frames`), with real timestamps, so motion - braking, closing,
swerving - is in the input rather than inferred from gaps between stills. Small models fit a 6 GB laptop GPU
(Qwen3-VL-2B in bf16; 4B with `load_4bit`).

No server-side constrained decoding here: the schema is described in the prompt, the answer is validated with
pydantic and retried once with a correction, exactly like the other backends (VLMStats counts invalid JSON).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .base import VLMError, VLMStats, inline_schema, parse_or_none


def read_video(path: str | Path, fps: float = 4.0, max_frames: int = 32, max_side: int = 448
               ) -> tuple[np.ndarray, float]:
    """RGB frames (T, H, W, 3) sampled at ~`fps` (spread evenly if the clip needs more than `max_frames`), long side
    <= max_side, T even (Qwen-VL groups frames in pairs). Returns the frames and the sampling rate actually used."""
    cap = cv2.VideoCapture(str(path))
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames = []
        ok, img = cap.read()
        while ok:
            frames.append(img)
            ok, img = cap.read()
    finally:
        cap.release()
    total = len(frames) or total
    if not frames:
        raise VLMError(f"no frames decoded from {path}")
    dur = total / src_fps
    n = int(min(max_frames, max(2, round(dur * fps))))
    n -= n % 2
    idx = np.linspace(0, total - 1, n).round().astype(int)
    out = []
    for k in idx:
        img = frames[k]
        h, w = img.shape[:2]
        s = min(1.0, max_side / max(h, w))
        if s < 1:
            img = cv2.resize(img, (int(w * s) // 32 * 32 or 32, int(h * s) // 32 * 32 or 32),
                             interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    used = (n - 1) / dur if dur > 0 and n > 1 else fps
    return np.stack(out), float(used)


def schema_hint(schema) -> str:
    return ("Reply with ONE JSON object and nothing else. It must match this JSON schema exactly:\n"
            + json.dumps(inline_schema(schema), separators=(",", ":")))


class HFVideoBackend:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", fps: float = 4.0, max_frames: int = 32,
                 max_side: int = 448, load_4bit: bool = False, max_new_tokens: int = 400, device: str | None = None,
                 model=None, processor=None):
        self.model_id, self.fps, self.max_frames, self.max_side = model_id, fps, max_frames, max_side
        self.load_4bit, self.max_new_tokens = load_4bit, max_new_tokens
        self.name = f"hf-video:{model_id.split('/')[-1]}@{fps:g}fps"
        self.stats = VLMStats()
        self.model, self.processor, self.device = model, processor, device

    def _load(self) -> None:
        if self.model is not None and self.processor is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError('the video judge needs transformers: pip install -e ".[video]"') from e
        cuda = torch.cuda.is_available()
        self.device = self.device or ("cuda" if cuda else "cpu")
        kw: dict = {"dtype": torch.bfloat16 if cuda else torch.float32}
        if self.load_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
            kw["device_map"] = self.device
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kw)
        if not self.load_4bit:
            self.model.to(self.device)
        self.model.eval()

    def _run(self, frames: np.ndarray, fps: float, prompt: str, system: str) -> str:
        import torch

        self._load()
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
        msgs.append({"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]})
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        meta = {"fps": fps, "total_num_frames": len(frames), "frames_indices": list(range(len(frames))),
                "duration": len(frames) / fps}
        inputs = self.processor(text=[text], videos=[frames], video_metadata=[meta], do_sample_frames=False,
                                return_tensors="pt")
        inputs = inputs.to(self.device or "cpu")
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def _validated(self, frames: np.ndarray, fps: float, prompt: str, schema, system: str):
        t0 = time.time()
        self.stats.calls += 1
        full = prompt + "\n\n" + schema_hint(schema)
        try:
            out = parse_or_none(schema, self._run(frames, fps, full, system))
            if out is None:
                self.stats.invalid_json += 1
                fix = full + "\n\nYour previous answer was not valid JSON for the schema. Return ONLY the JSON object."
                out = parse_or_none(schema, self._run(frames, fps, fix, system))
            if out is None:
                self.stats.failures += 1
                raise VLMError(f"{self.name}: invalid JSON after retry for {schema.__name__}")
            return out
        finally:
            dt = time.time() - t0
            self.stats.seconds += dt
            self.stats.per_call.append(dt)

    def generate_video(self, clip: str | Path, prompt: str, schema, system: str = ""):
        frames, fps = read_video(clip, self.fps, self.max_frames, self.max_side)
        return self._validated(frames, fps, prompt, schema, system)

    def generate(self, images: list, prompt: str, schema, system: str = ""):
        """Still images (e.g. key frames) treated as a 1 fps clip, so the backend also fits the stage-3 interface."""
        frames = []
        for img in images:
            arr = cv2.imread(str(img)) if isinstance(img, (str, Path)) else img
            h, w = arr.shape[:2]
            s = min(1.0, self.max_side / max(h, w))
            arr = cv2.resize(arr, (int(w * s) // 32 * 32 or 32, int(h * s) // 32 * 32 or 32)) if s < 1 else arr
            frames.append(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
        if len(frames) % 2:
            frames.append(frames[-1])
        shape = frames[0].shape
        frames = [f if f.shape == shape else cv2.resize(f, (shape[1], shape[0])) for f in frames]
        return self._validated(np.stack(frames), 1.0, prompt, schema, system)
