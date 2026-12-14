"""sotif-miner command line.

Stage 1 commands available now:
  sotif-miner demo                         # synthetic clips, CPU only, no weights
  sotif-miner mine  --input <video|folder> # mine any dashcam videos
  sotif-miner nexar --root D:\\data\\nexar   # mine + score against Nexar near-miss ground truth
  sotif-miner nexar-eval --run <dir>       # re-score a finished Nexar run without recomputing
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

from .config import load_config

app = typer.Typer(add_completion=False, no_args_is_help=True, help="ADAS dashcam edge-case miner")

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def _tracker(cfg):
    from .perception.tracking import build_tracker

    return build_tracker(cfg)


def _write_clip(out_dir: Path, clip_id: str, samples, windows, duration_s: float, fps: float, extra=None,
                feats=None, implicated=None, last_frame: int = 0):
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "clip_id": clip_id, "duration_s": duration_s, "fps": fps, "last_frame": last_frame,
        "features": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in f.items()} for f in (feats or [])],
        "implicated": [sorted(i) for i in (implicated or [])],
        "windows": [w.model_dump() for w in windows],
        "samples": [{"t": round(s.t, 3), "frame": s.frame, "combined": round(s.combined, 4),
                     "u": round(s.uncertainty, 3), "c": round(s.continuity, 3),
                     "o": round(s.optical_density, 3), "r": round(s.rarity, 3)} for s in samples],
        **(extra or {}),
    }
    (out_dir / f"{clip_id}.json").write_text(json.dumps(rec))


def _load_clip(path: Path):
    from .schemas import CandidateWindow, SignalSample

    rec = json.loads(path.read_text())
    samples = [SignalSample(t=s["t"], frame=s["frame"], combined=s["combined"], uncertainty=s["u"],
                            continuity=s["c"], optical_density=s["o"], rarity=s["r"]) for s in rec["samples"]]
    windows = [CandidateWindow(**w) for w in rec["windows"]]
    return rec, samples, windows


def _mine_video(path: Path, cfg, detector, stride: int, cache: Path | None = None):
    from .io.video import VideoFile
    from .mining.runner import run_perception, save_log
    from .mining.scorer import compute_features, rescore
    from .perception.embed import TinyEmbedder

    src = VideoFile(path, stride=stride)
    log = run_perception(src, detector, _tracker(cfg), TinyEmbedder(), cfg["mining"]["step_s"])
    if cache is not None:
        save_log(log, cache)
    feats, implicated = compute_features(log, cfg)
    last = log.frames[-1].frame if log.frames else 0
    samples, windows = rescore(feats, implicated, cfg, log.fps, last, src.source_id, str(path))
    duration = (log.frames[-1].t + 1 / log.fps) if log.frames else 0.0
    return samples, windows, duration, log.fps, feats, implicated, last


@app.command()
def demo(out: Path = typer.Option(Path("runs/demo"), help="Output folder"),
         config: Path | None = typer.Option(None, help="Override YAML")):
    """Run Stage 1 on the built-in synthetic scenarios (CPU, no weights, no data)."""
    from .io.video import ArraySource
    from .mining.runner import run_perception
    from .mining.scorer import mine_log
    from .perception.detector import ScriptedDetector
    from .perception.embed import TinyEmbedder
    from .synth.clips import render, scenarios

    cfg = load_config(config)
    for name, sc in scenarios().items():
        frames, dets = render(sc)
        log = run_perception(ArraySource(frames, 10.0, name), ScriptedDetector(dets), _tracker(cfg),
                             TinyEmbedder(), cfg["mining"]["step_s"])
        samples, windows = mine_log(log, cfg)
        _write_clip(out / "clips", name, samples, windows, len(frames) / 10.0, 10.0,
                    {"ground_truth_event_s": sc.event})
        spans = ", ".join(f"{w.start_frame / w.fps:.1f}-{w.end_frame / w.fps:.1f}s [{w.dominant_signal}]"
                          for w in windows) or "none"
        typer.echo(f"{name:22s} event={sc.event!s:12s} windows: {spans}")
    typer.echo(f"\nWritten to {out.resolve()}")


@app.command()
def mine(input: Path = typer.Option(..., "--input", help="Video file or folder of videos"),
         out: Path = typer.Option(Path("runs/mine"), help="Output folder"),
         config: Path | None = typer.Option(None, help="Override YAML"),
         stride: int = typer.Option(3, help="Process every Nth frame (3 = 10 fps from 30 fps)"),
         limit: int = typer.Option(0, help="Max videos (0 = all)")):
    """Mine candidate edge-case windows from dashcam videos."""
    from .perception.detector import build_detector

    cfg = load_config(config)
    vids = [input] if input.is_file() else sorted(p for p in input.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    vids = vids[:limit] if limit else vids
    detector = build_detector(cfg)
    n_win = 0
    out.mkdir(parents=True, exist_ok=True)
    with (out / "windows.jsonl").open("a") as wf:
        for i, v in enumerate(vids, 1):
            if (out / "clips" / f"{v.stem}.json").exists():
                continue
            t0 = time.time()
            samples, windows, dur, fps, feats, impl, last = _mine_video(
                v, cfg, detector, stride, out / "perception" / f"{v.stem}.json.gz")
            _write_clip(out / "clips", v.stem, samples, windows, dur, fps, {"source": str(v)}, feats, impl, last)
            for w in windows:
                wf.write(w.model_dump_json() + "\n")
            n_win += len(windows)
            typer.echo(f"[{i}/{len(vids)}] {v.name}: {len(windows)} windows ({time.time() - t0:.1f}s)")
    typer.echo(f"Done: {n_win} new windows -> {out.resolve()}")


@app.command()
def nexar(root: Path = typer.Option(..., help="Nexar dataset root, e.g. D:\\data\\nexar"),
          split: str = typer.Option("train", help="train | test-public | test-private"),
          out: Path = typer.Option(None, help="Output folder (default runs/nexar_<split>)"),
          config: Path | None = typer.Option(None, help="Override YAML"),
          stride: int = typer.Option(3, help="Process every Nth frame"),
          limit: int = typer.Option(0, help="Clips per label (0 = all)"),
          skip: int = typer.Option(0, help="Skip the first N clips per label (mine a disjoint held-out slice)"),
          detector_weights: str | None = typer.Option(None, help="Fine-tuned RF-DETR checkpoint (.pth)"),
          detector_size: str | None = typer.Option(None, help="RF-DETR size matching the weights (nano|small|...)")):
    """Mine Nexar clips and score against near-miss ground truth (resumable)."""
    from .datasets.nexar import load_nexar
    from .perception.detector import build_detector

    det_over = {k: v for k, v in (("weights", detector_weights), ("size", detector_size)) if v}
    cfg = load_config(config, {"detector": det_over} if det_over else None)
    out = out or Path(f"runs/nexar_{split}")
    clips = []
    for lab in ("positive", "negative"):
        clips += load_nexar(root, split, labels=(lab,), limit=limit or None, skip=skip)
    _mine_clips(clips, out, cfg, build_detector(cfg), stride)
    nexar_eval(run=out, root=root, split=split, bootstrap=0, out_metrics=None, metrics_kind="", dataset="nexar")


def _mine_clips(clips, out: Path, cfg, detector, stride: int) -> None:
    for i, c in enumerate(clips, 1):
        if (out / "clips" / f"{c.clip_id}.json").exists():
            continue
        t0 = time.time()
        samples, windows, dur, fps, feats, impl, last = _mine_video(
            c.path, cfg, detector, stride, out / "perception" / f"{c.clip_id}.json.gz")
        _write_clip(out / "clips", c.clip_id, samples, windows, dur, fps,
                    {"source": str(c.path), "positive": c.positive, "event_s": c.event_in_clip_s(),
                     "alert_s": c.alert_in_clip_s()}, feats, impl, last)
        typer.echo(f"[{i}/{len(clips)}] {c.path.name} {'POS' if c.positive else 'neg'}: "
                   f"{len(windows)} windows ({time.time() - t0:.1f}s)")


@app.command("ccd-check")
def ccd_check(root: Path = typer.Option(..., help="Car Crash Dataset root, e.g. D:\\data\\ccd")):
    """Check a CCD download before mining: counts, parsed labels, accident onset times, video fps/length."""
    from collections import Counter

    import numpy as np

    from .datasets.ccd import find_layout, load_ccd, read_annotations

    ann_file, crash, normal = find_layout(root)
    ann = read_annotations(ann_file)
    clips = load_ccd(root)
    pos = [c for c in clips if c.positive]
    neg = [c for c in clips if not c.positive]
    typer.echo(f"annotations: {ann_file} ({len(ann)} lines parsed)")
    typer.echo(f"crash clips with an accident frame and a video: {len(pos)}; normal clips: {len(neg)}")
    if not pos or not neg:
        raise typer.BadParameter(f"expected videos in {crash} and {normal}")
    lens = Counter(len(a["labels"]) for a in ann.values())
    typer.echo(f"labels per line: {dict(lens)}")
    sample = pos[:: max(1, len(pos) // 20)] + neg[:: max(1, len(neg) // 20)]
    typer.echo("sampled videos: fps " + ", ".join(sorted({f"{c.fps:g}" for c in sample}))
               + f"; length {min(c.duration_s for c in sample):.1f}-{max(c.duration_s for c in sample):.1f} s")
    on = np.array([c.event_in_clip_s() for c in pos])
    typer.echo(f"accident onset (s): median {np.median(on):.1f}, 10-90% {np.percentile(on, 10):.1f}-"
               f"{np.percentile(on, 90):.1f}; share >= 2.0 s (after the miner's warm-up): {np.mean(on >= 2.0):.2f}")
    for k in ("light", "weather", "scene"):
        typer.echo(f"{k}: {dict(Counter(getattr(c, k) for c in pos))}")


@app.command()
def ccd(root: Path = typer.Option(..., help="Car Crash Dataset root, e.g. D:\\data\\ccd"),
        out: Path = typer.Option(Path("runs/ccd"), help="Output folder"),
        config: Path | None = typer.Option(None, help="Override YAML (use the Nexar preset, as for training)"),
        stride: int = typer.Option(1, help="Process every Nth frame (CCD is 10 fps; Nexar used 3 of ~30 fps)"),
        limit: int = typer.Option(0, help="Clips per label (0 = all)")):
    """Mine the Car Crash Dataset with the same perception and features as Nexar (resumable). Score the windows
    of a Nexar-trained model with `rescore --model` and `nexar-eval --dataset ccd`."""
    from .datasets.ccd import load_ccd
    from .perception.detector import build_detector

    cfg = load_config(config)
    clips = load_ccd(root, limit=limit or None)
    _mine_clips(clips, out, cfg, build_detector(cfg), stride)
    nexar_eval(run=out, root=root, split="train", bootstrap=0, out_metrics=None, metrics_kind="", dataset="ccd")


@app.command()
def diagnose(run: Path = typer.Option(..., help="Run folder from `nexar` or `mine` (needs perception cache)"),
             config: Path | None = typer.Option(None, help="Override YAML"),
             only: str = typer.Option("all", help="all | positive | negative (Nexar runs)"),
             limit: int = typer.Option(0, help="Max clips to diagnose (0 = all)"),
             skip_vlm: bool = typer.Option(False, help="Only build evidence (pass A)"),
             skip_evidence: bool = typer.Option(False, help="Only run the VLM on existing evidence (pass B)"),
             rebuild: bool = typer.Option(False, help="Delete existing evidence + cards first (after code changes)"),
             perception: Path | None = typer.Option(None, help="Run folder holding perception/*.json.gz, if not "
                                                    "--run (e.g. a refeature/rescore output reusing nexar_v4's)")):
    """Stage 2+3: build evidence bundles (pass A, RF-DETR on crops) then diagnose with the VLM (pass B).

    The two passes run one after the other so RF-DETR and the VLM never share GPU memory."""
    cfg = load_config(config)
    ev_root = run / "evidence"
    if rebuild and ev_root.exists():
        import shutil

        shutil.rmtree(ev_root)
        (run / "cards.jsonl").unlink(missing_ok=True)
        typer.echo("Removed previous evidence and cards.")
    if not skip_evidence:
        _evidence_pass(run, ev_root, cfg, only, limit, perception or run)
    if not skip_vlm:
        _vlm_pass(run, ev_root, cfg)


def _evidence_pass(run: Path, ev_root: Path, cfg: dict, only: str, limit: int, perception_run: Path | None = None):
    from .evidence.bundle import build_bundle, select_keyframes
    from .io.video import native_fps, read_frames
    from .mining.runner import load_log
    from .perception.detector import build_detector
    from .schemas import CandidateWindow

    todo, missing = [], 0
    for f in sorted((run / "clips").glob("*.json")):
        rec = json.loads(f.read_text())
        if only == "positive" and not rec.get("positive"):
            continue
        if only == "negative" and rec.get("positive", True):
            continue
        wins = sorted((CandidateWindow(**w) for w in rec["windows"]), key=lambda w: -w.peak_score)
        wins = wins[: cfg["diagnosis"]["max_windows_per_clip"]]
        cache = (perception_run or run) / "perception" / f"{rec['clip_id']}.json.gz"
        if wins and not cache.exists():
            missing += 1
        if wins and cache.exists() and rec.get("source"):
            todo.append((rec, wins, cache))
    if missing:
        typer.echo(f"Pass A: {missing} clips with windows have no perception cache under "
                   f"{(perception_run or run) / 'perception'} and are skipped (use --perception <run>).")
    todo = todo[:limit] if limit else todo
    pending = [(r, w, c) for r, ws, c in todo for w in ws if not (ev_root / w.clip_id / "evidence.json").exists()]
    if not pending:
        typer.echo("Pass A: evidence already built (or no windows).")
        return
    typer.echo(f"Pass A: building evidence for {len(pending)} windows (RF-DETR on zoomed crops)...")
    detector = build_detector(cfg)
    logs: dict[str, object] = {}
    for i, (rec, w, cache) in enumerate(pending, 1):
        log = logs.get(rec["clip_id"]) or load_log(cache)
        logs = {rec["clip_id"]: log}  # keep one clip in memory
        src = Path(rec["source"])
        stride = max(1, round(native_fps(src) / rec["fps"]))
        keys = select_keyframes(w, cfg["evidence"]["max_frames"], cfg["evidence"]["keyframe_fps_dense"],
                                cfg["evidence"]["keyframe_fps_sparse"])
        near = range(max(w.start_frame, w.peak_frame - int(w.fps)), min(w.end_frame, w.peak_frame + int(w.fps)) + 1)
        images = read_frames(src, sorted(set(keys) | set(near)), stride)
        out = ev_root / w.clip_id
        gated = build_bundle(w, log, images, out, cfg, "evidence_gated")
        plain = build_bundle(w, log, images, out, cfg, "video_only")
        crop_dets, n_all = [], 0
        for j, r in enumerate(gated.rois):
            import cv2

            from .evidence.bundle import actor_box_in_crop
            from .perception.tracking import box_iou

            crop = cv2.imread(r.path)
            if crop is None:
                continue
            dets = detector.detect(crop, None)
            n_all += len(dets)
            if j == 0:  # only the primary actor decides "recovered on the crop"
                ab = actor_box_in_crop(r)
                thr = cfg["diagnosis"].get("crop_match_iou", 0.3)
                crop_dets += [d.model_dump() for d in dets if ab is None or box_iou(d.box, ab) >= thr]
        seen = sorted({d.cls for fr in log.frames if w.start_frame <= fr.frame <= w.end_frame for d in fr.detections})
        (out / "evidence.json").write_text(json.dumps({
            "bundle": gated.model_dump(mode="json"), "unmarked": plain.frame_paths, "crop_dets": crop_dets,
            "seen_classes": seen, "source": rec["source"], "positive": rec.get("positive"),
            "event_s": rec.get("event_s"), "alert_s": rec.get("alert_s")}))
        typer.echo(f"  [{i}/{len(pending)}] {w.clip_id}: {len(gated.frame_paths)} frames, {len(gated.rois)} crops, "
                   f"detections on crops {n_all} (on the primary actor: {len(crop_dets)})")
    del detector
    try:  # free GPU memory before the VLM pass
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _vlm_pass(run: Path, ev_root: Path, cfg: dict, backend=None):
    from collections import Counter

    from .diagnosis.agent import Diagnoser
    from .schemas import Detection, EvidenceBundle
    from .vlm.base import VLMError
    from .vlm.factory import build_backend

    evs = sorted(ev_root.glob("*/evidence.json"))
    pending = [e for e in evs if not (e.parent / "card.json").exists()]
    typer.echo(f"Pass B: {len(pending)} windows to diagnose ({len(evs) - len(pending)} already done)")
    vlm = backend or build_backend(cfg)
    agent = Diagnoser(vlm, cfg)
    for i, e in enumerate(pending, 1):
        d = json.loads(e.read_text())
        bundle = EvidenceBundle(**d["bundle"])
        try:
            card = agent.diagnose(bundle, d["unmarked"], [Detection(**x) for x in d["crop_dets"]],
                                  set(d["seen_classes"]), d["source"])
        except VLMError as err:
            (e.parent / "error.txt").write_text(str(err))
            typer.echo(f"  [{i}/{len(pending)}] {bundle.clip_id}: FAILED ({err})")
            continue
        (e.parent / "card.json").write_text(card.model_dump_json(indent=2))
        with (run / "cards.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(card.model_dump_json() + "\n")
        typer.echo(f"  [{i}/{len(pending)}] {bundle.clip_id}: {card.attribution.value} / {card.status}"
                   f"{' (repaired)' if card.repaired else ''} - {card.draft.summary[:90]}")
    cards = [json.loads((c.parent / "card.json").read_text()) for c in evs if (c.parent / "card.json").exists()]
    summary = {"cards": len(cards), "attribution": dict(Counter(c["attribution"] for c in cards)),
               "status": dict(Counter(c["status"] for c in cards)),
               "iso_area": dict(Counter(c["iso_21448_area"] for c in cards)),
               "repaired": sum(c["repaired"] for c in cards),
               "coerced": sum(bool(c.get("coerced")) for c in cards),
               "first_draft_critic_rules": dict(Counter(f["rule"] for c in cards for f in c.get("initial_findings", []))),
               "vlm": vlm.stats.as_dict()}
    (run / "diagnosis_summary.json").write_text(json.dumps(summary, indent=2))
    typer.echo(json.dumps(summary, indent=2))


@app.command()
def taxonomy(runs: str = typer.Option(..., help="Comma-separated run folders (each with evidence/*/card.json)"),
             out: Path = typer.Option(Path("runs/taxonomy"), help="Output folder"),
             config: Path | None = typer.Option(None, help="Override YAML"),
             include_inconclusive: bool = typer.Option(False, help="Include INCONCLUSIVE cards (Stage-1 false positives)")):
    """Stage 4: cluster trigger cards into ranked, SOTIF-tagged fleet failure modes (offline, CPU)."""
    from .taxonomy.cluster import build_taxonomy, render_markdown

    cfg = load_config(config)
    cards = []
    for rd in [Path(r.strip()) for r in runs.split(",") if r.strip()]:
        for cj in sorted((rd / "evidence").glob("*/card.json")):
            c = json.loads(cj.read_text())
            if include_inconclusive or c.get("attribution") != "INCONCLUSIVE":
                cards.append(c)
    if not cards:
        raise typer.BadParameter("no cards found in the given runs")
    tx = cfg["taxonomy"]
    result = build_taxonomy(cards, tx["min_cluster_size"], tx["umap_components"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "clusters.json").write_text(json.dumps(result.clusters, indent=2))
    (out / "assignments.json").write_text(json.dumps(result.assignments, indent=2))
    (out / "clusters.md").write_text(render_markdown(result))
    area2 = sum(c["size"] for c in result.clusters if c["iso_21448_area"].startswith("AREA_2"))
    total = sum(c["size"] for c in result.clusters)
    typer.echo(f"{len(cards)} cards -> {len(result.clusters)} clusters "
               f"({sum(not c['noise'] for c in result.clusters)} recurring, {sum(c['noise'] for c in result.clusters)} novel singletons)")
    typer.echo(f"ISO 21448: {area2}/{total} events in Area 2 (known), {total - area2} in Area 3 (unknown)")
    typer.echo("\nTop failure modes:")
    for i, c in enumerate(result.clusters[:10], 1):
        typer.echo(f"  {i}. [{c['size']:2d}] sev {c['severity']:.2f}  {c['name']}")
    typer.echo(f"\nReport: {(out / 'clusters.md').resolve()}")


@app.command()
def report(run: Path = typer.Option(..., help="Run folder (diagnosis_summary.json etc.)"),
           taxonomy: Path | None = typer.Option(None, help="Taxonomy folder (clusters.json)"),
           out: Path | None = typer.Option(None, help="Output HTML (default <run>/report.html)"),
           data_root: Path | None = typer.Option(None, help="Nexar root, to record dataset counts"),
           test_metrics: Path | None = typer.Option(None, help="Anticipation AP JSON from `nexar-eval` on a test split"),
           train_metrics: Path | None = typer.Option(None, help="Out-of-fold CV metrics (stage1_cv_metrics.json)"),
           heldout_metrics: Path | None = typer.Option(None, help="Mining metrics on unseen full-length clips (nexar-eval --split train --metrics-kind held_out)")):
    """Build the consolidated, self-contained HTML report (the stakeholder-facing deliverable)."""
    from .report import build_report

    counts = None
    if data_root is not None:
        from .datasets.nexar import SPLITS, load_nexar

        counts = {}
        for sp in SPLITS:
            try:
                cl = load_nexar(data_root, sp, require_video=False)
                counts[sp] = f"{sum(c.positive for c in cl)} pos / {sum(not c.positive for c in cl)} neg"
            except (FileNotFoundError, ValueError):
                pass
    tm = json.loads(test_metrics.read_text()) if test_metrics else None
    trm = json.loads(train_metrics.read_text()) if train_metrics else None
    hom = json.loads(heldout_metrics.read_text()) if heldout_metrics else None
    html_str = build_report(run, taxonomy, counts, tm, trm, hom)
    out = out or run / "report.html"
    out.write_text(html_str, encoding="utf-8")
    typer.echo(f"Report written: {out.resolve()}")
    typer.echo(f"Open it with:  start {out}")


@app.command("export-manifest")
def export_manifest(mine_run: Path = typer.Option(..., help="Mined run (perception cache + clips)"),
                    taxonomy: Path = typer.Option(..., help="Taxonomy folder (clusters.json)"),
                    out: Path = typer.Option(..., help="Output COCO dataset folder"),
                    diagnose_run: Path | None = typer.Option(None, help="Diagnosis run, for crop-recovered boxes"),
                    config: Path | None = typer.Option(None, help="Override YAML"),
                    top_clusters: int = typer.Option(8, help="Top failure clusters to pull corner frames from")):
    """Stage 5a: build a COCO co-training dataset (corner failure frames + core replay frames)."""
    from .io.video import native_fps, read_frames
    from .remediation.manifest import plan_label_free, write_coco

    cfg = load_config(config)
    clusters = json.loads((taxonomy / "clusters.json").read_text())
    plan = plan_label_free(mine_run, clusters, diagnose_run, pseudo_thresh=cfg["detector"]["threshold"] + 0.25,
                           top_clusters=top_clusters, ratio_core=1.0 / cfg["remediation"]["corner_to_core"])
    # map clip_id -> (source video, stride) from the run's clip records
    srcinfo = {}
    for cj in (mine_run / "clips").glob("*.json"):
        rec = json.loads(cj.read_text())
        if rec.get("source"):
            stride = max(1, round(native_fps(rec["source"]) / rec["fps"]))
            srcinfo[rec["clip_id"]] = (rec["source"], stride)
    # read the needed frames, grouped by source clip
    need: dict[str, set] = {}
    for fl in plan.corner + plan.core:
        need.setdefault(fl.source_clip, set()).add(fl.frame)
    images = {}
    for clip_id, frames in need.items():
        if clip_id not in srcinfo:
            continue
        src, stride = srcinfo[clip_id]
        got = read_frames(src, sorted(frames), stride)
        for fr, img in got.items():
            images[(clip_id, fr)] = img
    summary = write_coco(plan, images, out, val_frac=0.15)
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"COCO dataset: {out.resolve()}  (fine-tune with: sotif-miner finetune --dataset {out} ...)")


@app.command()
def finetune(dataset: Path = typer.Option(..., help="COCO dataset folder (export-manifest or coda-prepare)"),
             out: Path = typer.Option(Path("checkpoints/ft"), help="Checkpoint output folder"),
             size: str = typer.Option("nano", help="nano | small | medium | large (nano/small fit ~6 GB)"),
             epochs: int = typer.Option(20), batch_size: int = typer.Option(2),
             grad_accum: int = typer.Option(8), lr: float = typer.Option(1e-4),
             resolution: int | None = typer.Option(None, help="Input size (multiple of 32); lower saves VRAM"),
             device: str = typer.Option("cuda")):
    """Stage 5b: fine-tune RF-DETR on a COCO dataset (GPU)."""
    from .remediation.finetune import finetune as _ft

    best = _ft(dataset, out, size, epochs, batch_size, grad_accum, resolution=resolution, device=device, lr=lr)
    typer.echo(f"Best checkpoint: {best.resolve()}")
    try:
        import rfdetr  # noqa: PLC0415

        m = getattr(rfdetr, "RFDETR" + {"nano": "Nano", "small": "Small", "medium": "Medium", "large": "Large"}[size])(
            pretrain_weights=str(best))
        typer.echo(f"Classes the checkpoint reports: {list(m.class_names)}")
    except Exception as e:  # noqa: BLE001 - informational only
        typer.echo(f"(could not read class names back: {e})")
    typer.echo("Score it on CODA:  sotif-miner coda-eval --weights <checkpoint> --size " + size + " ...")


@app.command("coda-prepare")
def coda_prepare(coda_val: Path = typer.Option(..., help="CODA2022 val folder (annotations.json + images)"),
                 out: Path = typer.Option(..., help="Output dataset folder for `finetune`"),
                 replay_run: Path | None = typer.Option(None, help="Mined Nexar TRAINING run (perception cache) "
                                                                     "for replay frames"),
                 heldout: Path | None = typer.Option(None, help="Held-out run: its clips are never used for replay"),
                 replay_frames: int = typer.Option(2000, help="Nexar replay frames (0 = CODA only)"),
                 replay_thresh: float = typer.Option(0.5, help="Min detector score for a replay pseudo-label"),
                 val_frac: float = typer.Option(0.15), seed: int = typer.Option(0)):
    """Phase 4: CODA2022 val (+ Nexar replay frames) -> RF-DETR fine-tuning dataset. Never reads the CODA test set."""
    from .io.video import native_fps, read_frames
    from .remediation.coda import plan_replay, prepare_coda

    replay, images = [], {}
    if replay_run is not None and replay_frames > 0:
        if not (replay_run / "perception").exists():
            raise typer.BadParameter(f"no perception cache under {replay_run} (run from the folder holding runs\\)")
        exclude = {f.stem for f in (heldout / "clips").glob("*.json")} if heldout and (heldout / "clips").exists() else set()
        replay = plan_replay(replay_run, replay_frames, replay_thresh, exclude, seed)
        need: dict[str, list[int]] = {}
        for r in replay:
            need.setdefault(r.clip_id, []).append(r.frame)
        src = {}
        for cid in need:
            cj = replay_run / "clips" / f"{cid}.json"
            rec = json.loads(cj.read_text()) if cj.exists() else {}
            if rec.get("source") and Path(rec["source"]).exists():
                src[cid] = (rec["source"], max(1, round(native_fps(rec["source"]) / rec["fps"])))
        typer.echo(f"Reading {len(replay)} replay frames from {len(need)} Nexar clips "
                   f"({len(exclude)} held-out clips excluded) ...")
        for k, (cid, frames) in enumerate(need.items(), 1):
            if cid not in src:
                continue
            for fr, img in read_frames(src[cid][0], sorted(frames), src[cid][1]).items():
                images[(cid, fr)] = img
            if k % 200 == 0:
                typer.echo(f"  {k}/{len(need)} clips")
        if not images:
            typer.echo("WARNING: no replay frame could be read (video paths in the run's clip records missing?)")
    summary = prepare_coda(coda_val, out, replay, images, val_frac=val_frac, seed=seed)
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"Category mapping applied: {out / 'class_map.json'}")
    typer.echo(f"Next: sotif-miner finetune --dataset {out} --size small --out checkpoints\\coda_small")


@app.command("coda-eval")
def coda_eval(coda_test: Path = typer.Option(..., help="CODA2022 test folder (annotations.json + images)"),
              out: Path = typer.Option(..., help="Output JSON (metrics); predictions cached next to it"),
              seen_from: Path | None = typer.Option(None, help="CODA2022 val annotations (defines 'unseen' categories)"),
              weights: str | None = typer.Option(None, help="Fine-tuned checkpoint (.pth); omit for the base model"),
              size: str = typer.Option("small", help="nano | small | medium | large"),
              op_threshold: float = typer.Option(0.25, help="Pipeline operating threshold for recall@op"),
              max_images: int | None = typer.Option(None, help="Score only the first N images (quick check)"),
              rescore: bool = typer.Option(False, help="Reuse cached predictions, no GPU")):
    """Phase 4: score a detector on the untouched CODA2022 test set (class-agnostic recall by subset + mAP)."""
    from .eval.coda_eval import predict, score, seen_names

    preds = out.with_name(out.stem + "_predictions.json")
    if not (rescore and preds.exists()):
        from .perception.detector import RFDETRDetector

        det = RFDETRDetector(size, threshold=0.05, weights=weights, keep_other=True)
        typer.echo(f"Detecting with {det.name} on {coda_test} ...")
        t0 = time.time()
        predict(det, coda_test, preds, max_images, log=typer.echo)
        typer.echo(f"  done in {time.time() - t0:.0f}s -> {preds}")
    res = score(coda_test, preds, seen_names(seen_from), op_threshold)
    out.write_text(json.dumps(res, indent=2))
    typer.echo(f"\n{res['detector']} on {res['images']} CODA test images (recall: IoU>=0.5, score>={op_threshold})")
    for k, v in res["recall@op"].items():
        typer.echo(f"  recall {k:<18} {v['recall'] if v['recall'] is not None else '-':>7}   n={v['n']}")
    for k, v in res["coco"].items():
        typer.echo(f"  coco   {k:<18} {v}")
    typer.echo(f"Saved: {out}")


@app.command("coda-compare")
def coda_compare(coda_test: Path = typer.Option(..., help="CODA2022 test folder"),
                 base: Path = typer.Option(..., help="coda-eval output JSON of the base detector"),
                 tuned: Path = typer.Option(..., help="coda-eval output JSON of the fine-tuned detector"),
                 seen_from: Path | None = typer.Option(None, help="CODA2022 val annotations"),
                 op_threshold: float = typer.Option(0.25), bootstrap: int = typer.Option(2000),
                 out: Path | None = typer.Option(None)):
    """Phase 4: paired bootstrap (over images) of the recall change, base -> fine-tuned, per subset."""
    from .eval.coda_eval import compare, seen_names

    def preds(p: Path) -> Path:
        return p.with_name(p.stem + "_predictions.json")

    res = compare(coda_test, preds(base), preds(tuned), seen_names(seen_from), op_threshold, bootstrap)
    for name, path in (("base", base), ("tuned", tuned)):
        if path.exists():
            res[f"coco_{name}"] = json.loads(path.read_text()).get("coco")
    typer.echo(f"{res['a']} -> {res['b']} on {res['images']} images (paired bootstrap, {bootstrap} draws)")
    typer.echo(f"  {'subset':<18} {'n':>6} {'base':>7} {'tuned':>7} {'change':>8}  95% CI            verdict")
    for k, v in res["subsets"].items():
        typer.echo(f"  {k:<18} {v['n']:>6} {v['recall_a']:>7.3f} {v['recall_b']:>7.3f} {v['diff']:>+8.3f}  "
                   f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  {v['verdict']}")
    cb, ct = res.get("coco_base") or {}, res.get("coco_tuned") or {}
    for k in ct:
        a, b = cb.get(k, {}), ct.get(k, {})
        if "AP" in a and "AP" in b:
            typer.echo(f"  coco {k:<20} AP {a['AP']:.3f} -> {b['AP']:.3f}   AR100 {a['AR100']:.3f} -> {b['AR100']:.3f}")
    if out:
        out.write_text(json.dumps(res, indent=2))
        typer.echo(f"Saved: {out}")


@app.command("eval-closed-loop")
def eval_closed_loop(before: Path = typer.Option(..., help="Held-out run mined with the BASE detector"),
                     after: Path = typer.Option(..., help="Same clips mined with the FINE-TUNED detector"),
                     root: Path = typer.Option(..., help="Nexar root"),
                     split: str = typer.Option("train"),
                     bootstrap: int = typer.Option(2000),
                     out_metrics: Path | None = typer.Option(None)):
    """Stage 5 eval: paired before/after mining comparison with CIs + anti-forgetting gate."""
    from .datasets.nexar import load_nexar
    from .eval.closed_loop import compare

    clips = {c.clip_id: c for c in load_nexar(root, split)}

    def results(run: Path):
        out = []
        for f in sorted((run / "clips").glob("*.json")):
            rec, samples, windows = _load_clip(f)
            if rec["clip_id"] in clips:
                out.append(__import__("sotif_miner.eval.closed_loop", fromlist=["ClipResult"]).ClipResult(
                    clips[rec["clip_id"]], samples, windows, rec["duration_s"]))
        return out

    rb, ra = results(before), results(after)
    res = compare(rb, ra, n_boot=bootstrap)
    if out_metrics:
        out_metrics.write_text(json.dumps(res, indent=2))
    v = res["_verdict"]
    typer.echo(f"Paired bootstrap over {v['n_clips']} clips ({bootstrap} draws): {before.name} -> {after.name}")
    typer.echo(f"  {'metric':<30} {'before':>7} {'after':>7} {'change':>8}  95% CI of change    verdict")
    for k, m in res.items():
        if k.startswith("_") or m.get("before") is None or m.get("after") is None:
            continue
        lo, hi = m["delta_ci95"]
        typer.echo(f"  {k:<30} {m['before']:>7.3f} {m['after']:>7.3f} {m['delta']:>+8.3f}  "
                   f"[{lo:+.3f}, {hi:+.3f}]  {m['change']}")
    r = res["recall"]
    recall_word = "lower" if r["delta_ci95"][1] < 0 else "higher" if r["delta_ci95"][0] > 0 else "unchanged"
    typer.echo(f"\nRecall {recall_word} (paired CI {r['delta_ci95'][0]:+.3f}, {r['delta_ci95'][1]:+.3f})   "
               f"False windows within +{v['epsilon_fa']}/min (anti-forgetting): {v['anti_forgetting_ok']}")


@app.command("cards-report")
def cards_report(run: Path = typer.Option(..., help="Run folder with evidence/*/card.json")):
    """One line per card: root cause, the measurements behind it, and the card summary."""
    cards = sorted((run / "evidence").glob("*/card.json"))
    if not cards:
        raise typer.BadParameter(f"no cards under {run / 'evidence'}")
    for c in cards:
        d = json.loads(c.read_text())
        t, r = d["telemetry"], d.get("roi_audit") or {}
        ttc = f"{t['min_ttc_s']:.1f}" if t.get("min_ttc_s") is not None else "-"
        typer.echo(f"{d['clip_id']}  {d['attribution']}  [{d['status']}]")
        typer.echo(f"    actor={t.get('focus_cls')} presence={t.get('focus_presence', 1):.2f} "
                   f"dropouts={t.get('focus_dropouts', 0)} gap={t.get('focus_reacquired_gap', 0)} "
                   f"lowconf={t.get('focus_low_conf_frac', 0):.2f} born_mid={t.get('focus_born_mid')} "
                   f"adjacent={t.get('focus_born_adjacent')}")
        typer.echo(f"    ego_looming={t.get('ego_looming', 0):.2f} ttc={ttc} jerk={t.get('ego_jerk', 0):.4f} "
                   f"lum={t.get('luminance', 0):.2f} sat={t.get('saturation_frac', 0):.3f} "
                   f"sharp={t.get('sharpness', 0):.2f} crop_hit={d['crop_detector_hit']} "
                   f"vis={r.get('visibility')} crop_class={r.get('object_class')}")
        typer.echo(f"    why: {'; '.join(d['attribution_reasons'])}")
        typer.echo(f"    card: {d['draft']['summary'][:160]}")


def _clip_for(rec: dict, clips: dict):
    """The labelled clip for a stored record; a record cut by `crop` gets its times shifted to the cut."""
    c = clips.get(rec["clip_id"])
    if c is None or "crop_t0" not in rec:
        return c
    from .datasets.crop import CroppedClip

    return CroppedClip(c, rec["crop_t0"], rec["duration_s"], rec.get("event_s"), rec.get("alert_s"))


@app.command("crop")
def crop_cmd(perception: Path = typer.Option(..., help="Run folder with perception/*.json.gz (e.g. runs\\nexar_heldout)"),
             root: Path = typer.Option(..., help="Nexar dataset root (labels)"),
             out: Path = typer.Option(..., help="New run folder for the cut clips"),
             length: float = typer.Option(5.0, help="Cut length in seconds; 0 = keep the whole clip"),
             alert: bool = typer.Option(True, "--alert/--no-alert", help="Keep Nexar's alert time (training) or drop "
                                        "it so the event band matches a dataset without one (Car Crash Dataset)"),
             exclude: list[Path] = typer.Option([], help="Run folder(s) whose clips must not be used (held-out guard)"),
             config: Path | None = typer.Option(None, help="Override YAML"),
             seed: int = typer.Option(0, help="Seed for where each cut falls"),
             workers: int = typer.Option(0, help="Parallel processes (0 = all CPU cores, 1 = sequential)"),
             before_event: float | None = typer.Option(None, help="Anticipation cut, as in the Nexar test set: end this "
                                                       "many seconds (TTE) before the event; negatives end TTE before a "
                                                       "fake event near mid-clip. The event is not in the cut.")):
    """Cut cached clips to a shorter length and re-score them: measures how much context the miner needs."""
    from .datasets.nexar import load_nexar

    cfg = load_config(config)
    banned = set()
    for r in exclude:
        banned |= {f.stem for f in (r / "clips").glob("*.json")}
        banned |= {f.name[: -len(".json.gz")] for f in (r / "perception").glob("*.json.gz")}
    labels = {c.clip_id: c for c in load_nexar(root, "train", require_video=False)}
    jobs, skipped, unlabelled = [], 0, 0
    for g in sorted((perception / "perception").glob("*.json.gz")):
        cid = g.name[: -len(".json.gz")]
        if cid in banned:
            skipped += 1
            continue
        c = labels.get(cid)
        if c is None:
            unlabelled += 1
            continue
        jobs.append((str(g), str(out), cfg, length, alert, seed, c.positive, c.event_in_clip_s(),
                     c.alert_in_clip_s() if alert else None, before_event))
    if not jobs:
        raise typer.BadParameter(f"no labelled clips under {perception / 'perception'}")
    if before_event is not None and not length:
        raise typer.BadParameter("--before-event needs a cut --length (the Nexar test clips are ~10 s)")
    typer.echo(f"{len(jobs)} clips to cut to {length or 'full'} s"
               f"{f', ending {before_event:g} s before the event' if before_event is not None else ''}"
               f"{f'; {skipped} excluded (in an --exclude run)' if skipped else ''}"
               f"{f'; {unlabelled} without a Nexar train label skipped' if unlabelled else ''}")
    if workers == 1:
        results = map(_crop_clip, jobs)
    else:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(workers or None)
        results = pool.imap_unordered(_crop_clip, jobs, chunksize=4)
    n = nw = 0
    for k in results:
        n += 1
        nw += k
        if n % 200 == 0 or n == len(jobs):
            typer.echo(f"  {n}/{len(jobs)} clips")
    if workers != 1:
        pool.close()
        pool.join()
    (out / "crop.json").write_text(json.dumps({"perception": str(perception), "length_s": length, "alert": alert,
                                               "seed": seed, "clips": n, "excluded": skipped,
                                               "exclude": [str(e) for e in exclude]}, indent=2))
    typer.echo(f"Cut {n} clips -> {nw} rule-based windows in {out.resolve()}")


def _crop_clip(args) -> int:
    """Worker: cut one cached clip, recompute features and rule windows, store shifted labels."""
    import zlib

    import numpy as np

    from .datasets.crop import choose_window, crop_log
    from .mining.runner import load_log
    from .mining.scorer import compute_features, rescore

    g, out, cfg, length, alert, seed, positive, event, al, *rest = args
    tte = rest[0] if rest else None
    g, out = Path(g), Path(out)
    clip_id = g.name[: -len(".json.gz")]
    log = load_log(g)
    if not log.frames:
        return 0
    dur = log.frames[-1].t + 1 / log.fps
    rng = np.random.default_rng(zlib.crc32(clip_id.encode()) ^ seed)
    fake = None
    if tte is not None and positive and event is None:
        return 0  # a positive without an event time cannot be cut before its event
    if tte is not None:  # anticipation cut: ends TTE before the (fake) event, the event itself is not in the cut
        fake = None if positive else float(np.clip(rng.normal(dur / 2, dur / 10), min(length, dur) + tte, dur))
        t1 = float(np.clip((event if positive else fake) - tte, 0.5, dur))
        step = cfg["mining"]["step_s"]  # start snapped DOWN to the step grid, so the cut still ends exactly at t1
        t0 = max(0.0, float(np.floor((t1 - length) / step + 1e-9) * step))
    else:
        t0, t1 = choose_window(dur, length, event if positive else None, rng)
    cut, start = crop_log(log, t0, t1, cfg["mining"]["step_s"])
    feats, impl = compute_features(cut, cfg)
    last = cut.frames[-1].frame if cut.frames else 0
    samples, windows = rescore(feats, impl, cfg, cut.fps, last, clip_id)
    cdur = (cut.frames[-1].t + 1 / cut.fps) if cut.frames else 0.0

    def shift(x):
        return None if x is None else round(x - start, 4)

    extra = {"positive": positive, "event_s": shift(event) if positive else None,
             "alert_s": shift(al) if positive else None, "crop_t0": round(start, 4), "crop_len": length}
    if tte is not None:
        extra.update(tte=tte, fake_event_s=shift(fake))
    _write_clip(out / "clips", clip_id, samples, windows, cdur, cut.fps, extra, feats, impl, last)
    return len(windows)


@app.command("anticipation-eval")
def anticipation_eval_cmd(run: list[Path] = typer.Option(..., "--run", help="Scored run folder(s): anticipation cuts "
                                                        "(crop --before-event) or mined Nexar test splits"),
                          root: Path = typer.Option(..., help="Nexar dataset root (labels, time-to-accident)"),
                          split: list[str] = typer.Option(["train"], "--split", help="Split(s) the runs' clips come "
                                                          "from: train (for cuts), test-public, test-private"),
                          agg: list[str] = typer.Option([], "--agg", help="Clip score: last | max_last2 | max "
                                                        "(default: all three)"),
                          bootstrap: int = typer.Option(1000, help="Clip-bootstrap draws for 95% CIs (0 = off)"),
                          published: bool = typer.Option(False, help="Also print the published results on the "
                                                         "1,344 Nexar test clips"),
                          out_json: Path | None = typer.Option(None, help="Write all numbers to this JSON")):
    """Nexar challenge metrics: AP per time-to-event group and their mean (mAP), plus pooled AP / ROC AUC."""
    import numpy as np

    from .datasets.nexar import load_nexar
    from .eval.anticipation import (
        AGGREGATIONS,
        PUBLISHED_NEXAR_TEST,
        anticipation_metrics,
        assign_negative_groups,
        clip_score,
        tte_group,
    )

    aggs = agg or list(AGGREGATIONS)
    meta = {}
    for sp in split:
        meta.update({c.clip_id: c for c in load_nexar(root, sp, require_video=False)})
    rows = []  # (clip_id, positive, tte or None, t, s, is_cut)
    for r in run:
        files = sorted((r / "clips").glob("*.json"))
        if not files:
            raise typer.BadParameter(f"no scored clips under {r / 'clips'}")
        for f in files:
            rec = json.loads(f.read_text())
            c = meta.get(rec["clip_id"])
            if c is None:
                continue
            pos = bool(rec.get("positive", c.positive))
            tte = tte_group(rec.get("tte")) if rec.get("tte") is not None else tte_group(c.time_to_accident)
            t = np.array([x["t"] for x in rec.get("samples", [])], dtype=float)
            sc = np.array([x["combined"] for x in rec.get("samples", [])], dtype=float)
            rows.append((rec["clip_id"], pos, tte, t, sc, rec.get("tte") is not None))
    if not rows:
        raise typer.BadParameter("no clips matched the labels of the given --split")
    groups = sorted({x[2] for x in rows if x[1] and x[2] is not None})
    if not groups:
        raise typer.BadParameter("no positive clip has a time-to-event")
    # every negative counts once, in one group: its own TTE if it has one in the groups, else a fixed hash
    neg_ids = sorted({x[0] for x in rows if not x[1]})
    hashed = assign_negative_groups(neg_ids, groups)
    keep, seen = [], set()
    for cid, pos, tte, t, sc, is_cut in rows:
        if pos:
            if tte is not None and (cid, tte) not in seen:
                seen.add((cid, tte))
                keep.append((cid, pos, tte, t, sc))
            continue
        # a cut negative exists once per TTE folder: keep the cut of its assigned group; a test negative keeps its
        # own (fake) TTE from the metadata when it has one
        g = hashed[cid] if is_cut or tte not in groups else tte
        if (cid, "neg") in seen or (is_cut and tte != g):
            continue
        seen.add((cid, "neg"))
        keep.append((cid, pos, g, t, sc))
    n_pos = sum(x[1] for x in keep)
    typer.echo(f"{len(keep)} clips: {n_pos} positive, {len(keep) - n_pos} negative; TTE groups "
               + ", ".join(f"{g:g} s" for g in groups))
    out = {"runs": [str(r) for r in run], "split": split, "n_positive": n_pos, "n_negative": len(keep) - n_pos}
    head = f"{'clip score':<11} {'mAP [95% CI]':<24} " + " ".join(f"AP{int(g * 1000):<5}" for g in groups) + \
        f"  {'pooled AP [95% CI]':<24} {'pooled AUC [95% CI]':<24}"
    typer.echo(head)

    def fmt(m):
        ci = m.get("ci95")
        return f"{m['value']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

    for a in aggs:
        items = [{"clip_id": cid, "positive": pos, "tte": g, "score": clip_score(t, sc, a)}
                 for cid, pos, g, t, sc in keep]
        m = anticipation_metrics(items, n_boot=bootstrap)
        out[a] = m
        per = " ".join(f"{m.get(f'ap_{int(g * 1000)}', {}).get('value', float('nan')):<7.3f}" for g in groups)
        typer.echo(f"{a:<11} {fmt(m['map']):<24} {per}  {fmt(m['ap_pooled']):<24} {fmt(m['auc_pooled']):<24}")
    if published:
        typer.echo("\nPublished, same 1,344 Nexar test clips (BADAS paper, Table 3; pooled AP / AUC):")
        for name, ap, auc in PUBLISHED_NEXAR_TEST:
            typer.echo(f"  {name:<44} AP {ap:.2f}  AUC {auc:.2f}")
    if out_json:  # NaN -> null: PowerShell's ConvertFrom-Json cannot read NaN
        out_json.write_text(json.dumps(_nan_to_none(out), indent=2))


def _nan_to_none(x):
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_nan_to_none(v) for v in x]
    return x


@app.command("condition-check")
def condition_check_cmd(run: list[Path] = typer.Option(..., "--run", help="Run folder(s) with evidence/*/card.json"),
                        root: Path = typer.Option(..., help="Nexar dataset root (the annotators' light / weather)"),
                        bootstrap: int = typer.Option(1000, help="Clip-bootstrap draws for the kappa CI"),
                        out_json: Path | None = typer.Option(None, help="Write the result to this JSON")):
    """Scene-condition tags on diagnosis cards vs the dataset's own light / weather labels (independent check)."""
    from .datasets.nexar import load_nexar
    from .eval.conditions import condition_agreement

    meta = {}
    for sp in ("train", "test-public", "test-private"):
        try:
            meta.update({c.clip_id: (c.light, c.weather) for c in load_nexar(root, sp, require_video=False)})
        except FileNotFoundError:
            continue
    cards = [json.loads(c.read_text()) for r in run for c in sorted((r / "evidence").glob("*/card.json"))]
    if not cards:
        raise typer.BadParameter("no evidence/*/card.json under the given --run folders")
    res = condition_agreement(cards, meta, n_boot=bootstrap)
    typer.echo(f"{len(cards)} cards; dataset labels seen: light {res['dataset_values']['dataset_light']}, "
               f"weather {res['dataset_values']['dataset_weather']}")
    for axis in ("light", "weather"):
        a = res[axis]
        if not a.get("n"):
            typer.echo(f"  {axis}: no comparable labels")
            continue
        ci = a.get("kappa_ci95", [float("nan")] * 2)
        typer.echo(f"  {axis}: n={a['n']} cards ({a['n_clips']} clips), agreement {a['agreement']:.3f} "
                   f"[{a['agreement_ci95'][0]:.3f}, {a['agreement_ci95'][1]:.3f}], kappa {a['kappa']:.2f} "
                   f"[{ci[0]:.2f}, {ci[1]:.2f}]")
        typer.echo("    card|dataset: " + ", ".join(f"{k} {v}" for k, v in a["confusion"].items()))
    if out_json:
        out_json.write_text(json.dumps(_nan_to_none(res), indent=2))


@app.command("refeature")
def refeature_cmd(run: Path = typer.Option(..., help="Run folder with perception/*.json.gz"),
                  config: Path | None = typer.Option(None, help="Override YAML"),
                  out: Path | None = typer.Option(None, help="Write to a new run folder (default: in place)"),
                  workers: int = typer.Option(0, help="Parallel processes (0 = all CPU cores, 1 = sequential)")):
    """Recompute features + scores from cached perception (new feature code, no detection re-run)."""
    import time

    cfg = load_config(config)
    out = out or run
    jobs = [(str(g), str(run), str(out), cfg) for g in sorted((run / "perception").glob("*.json.gz"))]
    t0, n, nw = time.time(), 0, 0
    if workers == 1:
        results = map(_refeature_clip, jobs)
    else:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(workers or None)
        results = pool.imap_unordered(_refeature_clip, jobs, chunksize=4)
    for k in results:
        n += 1
        nw += k
        if n % 100 == 0 or n == len(jobs):
            typer.echo(f"  {n}/{len(jobs)} clips ({time.time() - t0:.0f} s)")
    if workers != 1:
        pool.close()
        pool.join()
    typer.echo(f"Re-featured {n} clips -> {nw} windows in {out.resolve()}")


def _refeature_clip(args: tuple[str, str, str, dict]) -> int:
    """Worker: recompute one clip's features, scores and windows from its perception cache; returns #windows."""
    from .mining.runner import load_log
    from .mining.scorer import compute_features, rescore

    g, run, out, cfg = Path(args[0]), Path(args[1]), Path(args[2]), args[3]
    clip_id = g.name[: -len(".json.gz")]
    old = run / "clips" / f"{clip_id}.json"
    extra = {}
    if old.exists():
        rec = json.loads(old.read_text())
        extra = {k: v for k, v in rec.items() if k not in ("clip_id", "duration_s", "fps", "windows", "samples",
                                                           "features", "implicated", "last_frame")}
    log = load_log(g)
    feats, impl = compute_features(log, cfg)
    last = log.frames[-1].frame if log.frames else 0
    samples, windows = rescore(feats, impl, cfg, log.fps, last, clip_id, extra.get("source", ""))
    dur = (log.frames[-1].t + 1 / log.fps) if log.frames else 0.0
    _write_clip(out / "clips", clip_id, samples, windows, dur, log.fps, extra, feats, impl, last)
    return len(windows)


@app.command("train-stage1")
def train_stage1(run: Path = typer.Option(..., help="Nexar run folder with stored features (train split)"),
                 root: Path = typer.Option(..., help="Nexar dataset root"),
                 causal: bool = typer.Option(False, help="Past-only context (real-time anticipation)"),
                 folds: int = typer.Option(5, help="Cross-validation folds (grouped by clip)"),
                 target_recall: float = typer.Option(0.9, help="Pick the threshold with the best compression "
                                                     "among those reaching this recall"),
                 config: Path | None = typer.Option(None, help="Override YAML"),
                 threshold: float | None = typer.Option(None, help="Use this threshold instead of the automatic choice"),
                 out: Path | None = typer.Option(None, help="Model file (default <run>/stage1_model[_causal].joblib)"),
                 legacy_features: bool = typer.Option(False, help="Train on the pre-interaction feature set "
                                                      "(ablation: compare with/without the l.*/x.* cues)"),
                 drop: str = typer.Option("", help="Comma list of features to leave out; 'x.*' = prefix, "
                                          "'markers' = the clip markers from the confound check"),
                 no_raw: bool = typer.Option(False, help="Z-scores only: no absolute feature levels, so the "
                                             "model sees only change within each clip"),
                 tag: str = typer.Option("", help="Suffix for the output files (default: derived from the options)"),
                 gbm: str | None = typer.Option(None, help="Stage-1 booster: hgb (scikit-learn, CPU) or xgboost (GPU)"),
                 device: str | None = typer.Option(None, help="xgboost device: cuda (GPU, default) or cpu"),
                 hard_negatives: bool = typer.Option(False, help="Retrain with the model's own false alarms on "
                                                     "ordinary driving repeated (hard-negative mining)"),
                 add_run: list[Path] = typer.Option([], "--add-run", help="More run folders to pool with --run (e.g. "
                                                    "cuts of the same training clips at other lengths); CV folds "
                                                    "keep every cut of a clip together"),
                 balance_lengths: bool = typer.Option(False, help="Repeat the rows of shorter cuts so every clip "
                                                      "length contributes about equally (with --add-run)")):
    """Train the learned Stage 1 scorer; report clip-grouped cross-validated metrics per threshold."""
    import copy

    import joblib
    import numpy as np

    from .datasets.nexar import load_nexar
    from .eval.nexar_eval import ClipResult, _auc, evaluate_train
    from .mining.learned import (
        LEGACY_NAMES,
        NAMES,
        cross_validate,
        fit,
        learned_samples,
        length_reps,
        rec_key,
        select_names,
        step_labels,
    )
    from .mining.scorer import slice_windows

    cfg = _apply_gbm(load_config(config), gbm, device)
    if hard_negatives:
        cfg["stage1"]["hard_negatives"] = {"enabled": True}
    booster = cfg['stage1'].get('gbm', 'hgb')
    if not (run / "clips").is_dir():
        raise typer.BadParameter(f"run folder not found: {run.resolve() / 'clips'} - run this from the folder that "
                                 "holds runs\\ (e.g. D:\\work\\sotif-miner) or pass a full path")
    recs = [json.loads(f.read_text()) for f in sorted((run / "clips").glob("*.json"))]
    recs = [r for r in recs if r.get("features") and "positive" in r]
    if not recs:
        raise typer.BadParameter("no clips with stored features + labels (mine with `sotif-miner nexar` v4+)")
    if add_run:
        pooled = [(run, recs)]
        for extra in add_run:
            if not (extra / "clips").is_dir():
                raise typer.BadParameter(f"run folder not found: {extra.resolve() / 'clips'}")
            if any(extra.resolve() == r.resolve() for r, _ in pooled):
                raise typer.BadParameter(f"run given twice: {extra}")
            more = [json.loads(f.read_text()) for f in sorted((extra / "clips").glob("*.json"))]
            pooled.append((extra, [r for r in more if r.get("features") and "positive" in r]))
        recs = []
        for src, rs in pooled:
            for r in rs:
                r["key"], r["group"] = f"{src.name}/{r['clip_id']}", r["clip_id"]
            lens = sorted({float(r.get("crop_len") or 0) for r in rs})
            typer.echo(f"  {src}: {len(rs)} clips, length {', '.join('full' if L == 0 else f'{L:g} s' for L in lens)}")
            recs += rs
        typer.echo(f"  pooled: {len(recs)} records from {len({r['group'] for r in recs})} source clips "
                   "(CV CIs resample records, and cuts of one clip are not independent: read them as a bit narrow)")
    if balance_lengths:
        reps = length_reps(recs)
        typer.echo("  length balancing, rows repeated: " + ", ".join(
            f"{'full' if L == 0 else f'{L:g} s'} x{k}" for L, k in sorted(reps.items())))
    clips = {c.clip_id: c for c in load_nexar(root, "train")}
    typer.echo(f"{len(recs)} clips ({sum(bool(r['positive']) for r in recs)} positive); "
               f"{'causal' if causal else 'offline (+-2 s context)'}; {folds}-fold CV grouped by clip ...")
    names = LEGACY_NAMES if legacy_features else NAMES
    if drop:
        names = [n for n in names if n in set(select_names(drop))]
    raw_levels = not no_raw
    typer.echo(f"{len(names)} features ({'legacy set' if legacy_features else 'full set'}"
               f"{', dropped: ' + drop if drop else ''}{', z-scores only' if no_raw else ''})")
    oof = cross_validate(recs, cfg, causal, folds, names=names, raw_levels=raw_levels)

    pe, pn = [], []
    for r in recs:
        y = step_labels(r["features"], bool(r["positive"]), r.get("event_s"), r.get("alert_s"))
        p = oof[rec_key(r)]
        pe += list(p[y == 1])
        if not r["positive"]:
            pn += list(p[y == 0])
    step_auc = _auc(np.array(pe), np.array(pn))
    typer.echo(f"Step-level AUC (out-of-fold, event band vs. normal clips): {step_auc:.3f}   "
               f"(rule-based combined score was ~0.685)")

    rows = []
    for thr in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        c2 = copy.deepcopy(cfg)
        c2["mining"]["t_on"], c2["mining"]["t_off"] = thr, thr * 0.7
        results = []
        for r in recs:
            samples = learned_samples(r["features"], oof[rec_key(r)], c2)
            wins = slice_windows(samples, [set(i) for i in r.get("implicated", [])], c2, r["fps"],
                                 r.get("last_frame", 0), r["clip_id"])
            if r["clip_id"] in clips:
                results.append(ClipResult(_clip_for(r, clips), samples, wins, r["duration_s"]))
        m = evaluate_train(results)
        rows.append((thr, m))
    typer.echo(f"\n{'thr':>5} {'recall':>7} {'early':>6} {'lead_s':>7} {'neg_FA':>7} {'win/min':>8} {'compress':>9}")
    for thr, m in rows:
        typer.echo(f"{thr:5.2f} {m['recall']:7.2f} {m['early_recall_before_alert']:6.2f} "
                   f"{(m['median_lead_time_s'] or 0):7.2f} {m['negative_clip_false_alarm_rate']:7.2f} "
                   f"{(m['negative_windows_per_minute'] or 0):8.2f} {(m['compression'] or 0):9.2f}")
    ok = [(thr, m) for thr, m in rows if m["recall"] >= target_recall]
    if ok:
        best_thr, best = max(ok, key=lambda x: x[1]["compression"] or 0)
        typer.echo(f"\nChosen threshold {best_thr}: recall {best['recall']:.2f} >= target {target_recall}, "
                   f"with the most video discarded.")
    else:
        best_thr, best = max(rows, key=lambda x: (x[1]["recall"], x[1]["compression"] or 0))
        typer.echo(f"\nTarget recall {target_recall} NOT reached at any threshold. Using {best_thr}, the highest "
                   f"recall ({best['recall']:.2f}). Choose another with --threshold if you prefer.")

    if threshold is not None:
        best_thr = threshold
        best = next((m for t, m in rows if abs(t - threshold) < 1e-9), best)
        typer.echo(f"Using the threshold you set: {threshold}")
    if threshold is not None:
        best_thr = threshold
    # Out-of-fold operating-point metrics WITH bootstrap CIs at the chosen threshold. These are the
    # honest train numbers: every clip is scored by a model that did not see it. (Applying the final
    # model to the same train clips via `rescore` + `nexar-eval` is in-sample and reads ~1.0 recall;
    # do NOT report that.)
    from .eval.bootstrap import bootstrap_train

    c2 = copy.deepcopy(cfg)
    c2["mining"]["t_on"], c2["mining"]["t_off"] = best_thr, best_thr * 0.7
    oof_results = []
    for r in recs:
        samples = learned_samples(r["features"], oof[rec_key(r)], c2)
        wins = slice_windows(samples, [set(i) for i in r.get("implicated", [])], c2, r["fps"],
                             r.get("last_frame", 0), r["clip_id"])
        if r["clip_id"] in clips:
            oof_results.append(ClipResult(_clip_for(r, clips), samples, wins, r["duration_s"]))
    cv_ci = bootstrap_train(oof_results, ("recall", "early_recall_before_alert", "median_lead_time_s",
                                          "negative_windows_per_minute", "compression"), n=1000)
    cv_ci["_meta"] = {"kind": "cross_validated_out_of_fold", "threshold": best_thr, "folds": folds,
                      "n_clips": len(recs), "step_auc": step_auc, "causal": causal, "n_features": len(names),
                      "dropped": drop, "raw_levels": raw_levels, "gbm": booster, "hard_negatives": hard_negatives,
                      "runs": [str(run)] + [str(r) for r in add_run], "balance_lengths": balance_lengths}
    if not tag:
        tag = "_".join(x for x in ("legacy" if legacy_features else "", "drop" if drop else "",
                                   "zonly" if no_raw else "", "xgb" if booster == "xgboost" else "",
                                   "hn" if hard_negatives else "") if x)
    tag = ("_causal" if causal else "") + (f"_{tag.lstrip('_')}" if tag else "")
    cv_path = run / f"stage1_cv_metrics{tag}.json"
    cv_path.write_text(json.dumps(cv_ci, indent=2))

    model = fit(recs, cfg, causal, best_thr, names=names, raw_levels=raw_levels)
    model.cv_report = {"step_auc": step_auc, "threshold": best_thr, "metrics_at_threshold": best,
                       "n_clips": len(recs), "folds": folds, "causal": causal}
    out = out or run / f"stage1_model{tag}.joblib"
    joblib.dump(model, out)
    typer.echo(f"\nSaved model: {out.resolve()}")
    typer.echo(f"Saved cross-validated metrics (use for the report): {cv_path.resolve()}")
    typer.echo("Apply the model to a run with: sotif-miner rescore --run <run> --model " + str(out))


@app.command("rescore")
def rescore_cmd(run: Path = typer.Option(..., help="Run folder with clips/*.json"),
                config: Path | None = typer.Option(None, help="Override YAML with new thresholds"),
                out: Path | None = typer.Option(None, help="Write to a new run folder (default: in place)"),
                model: Path | None = typer.Option(None, help="Learned Stage 1 model (from train-stage1)")):
    """Re-score stored features with new settings or a learned model (seconds; no detection re-run)."""
    from .mining.scorer import rescore, slice_windows

    cfg = load_config(config)
    learned = None
    if model is not None:
        import joblib

        from .mining.learned import learned_samples

        learned = joblib.load(model)
        cfg["mining"]["t_on"], cfg["mining"]["t_off"] = learned.threshold, learned.threshold * 0.7
    out = out or run
    n = nw = 0
    for f in sorted((run / "clips").glob("*.json")):
        rec = json.loads(f.read_text())
        if not rec.get("features"):
            typer.echo(f"skip {f.name}: no stored features (mined with an older version; re-run mining)")
            continue
        impl = [set(i) for i in rec.get("implicated", [])]
        if learned is not None:
            samples = learned_samples(rec["features"], learned.predict_steps(rec["features"], cfg), cfg)
            windows = slice_windows(samples, impl, cfg, rec["fps"], rec.get("last_frame", 0), rec["clip_id"],
                                    rec.get("source", ""))
        else:
            samples, windows = rescore(rec["features"], impl, cfg, rec["fps"], rec.get("last_frame", 0),
                                       rec["clip_id"], rec.get("source", ""))
        extra = {k: v for k, v in rec.items() if k not in ("clip_id", "duration_s", "fps", "windows", "samples",
                                                           "features", "implicated", "last_frame")}
        _write_clip(out / "clips", rec["clip_id"], samples, windows, rec["duration_s"], rec["fps"], extra,
                    rec["features"], [set(i) for i in rec.get("implicated", [])], rec.get("last_frame", 0))
        n += 1
        nw += len(windows)
    typer.echo(f"Re-scored {n} clips -> {nw} windows in {out.resolve()}")


@app.command("nexar-diagnose")
def nexar_diagnose(run: Path = typer.Option(..., help="Nexar run folder"),
                   pre_s: float = typer.Option(1.5, help="Seconds before alert counted as 'event'"),
                   post_s: float = typer.Option(0.5, help="Seconds after event counted as 'event'")):
    """Which signals/features separate near-miss moments from normal driving? (step-level AUC)"""
    from .eval.nexar_eval import feature_separability

    recs = [json.loads(f.read_text()) for f in sorted((run / "clips").glob("*.json"))]
    table = feature_separability(recs, pre_s, post_s)
    typer.echo(f"{'feature':24s} {'AUC':>6s} {'event mean':>11s} {'normal mean':>12s}   (AUC 0.5 = useless, 1.0 = perfect)")
    for name, auc, me, mn in table:
        typer.echo(f"{name:24s} {auc:6.3f} {me:11.3f} {mn:12.3f}")


@app.command("confound")
def confound_cmd(run: Path = typer.Option(..., help="Nexar run folder (train split, with stored features)"),
                 root: Path = typer.Option(..., help="Nexar dataset root (for light/weather/scene labels)"),
                 top: int = typer.Option(25, help="Show the N features furthest from AUC 0.5 (0 = all)"),
                 out_json: Path | None = typer.Option(None, help="Also write the full table as JSON")):
    """Does each cue time the event, or mark the kind of clip events happen in? (pooled vs. stratified AUC)"""
    from .datasets.nexar import load_nexar
    from .eval.confound import confound_table

    meta = {c.clip_id: (c.light, c.weather, c.scene) for c in load_nexar(root, "train")}
    recs = [json.loads(f.read_text()) for f in sorted((run / "clips").glob("*.json"))]
    rows, counts = confound_table(recs, meta)
    typer.echo(f"within-clip: {counts.get('within_clip_clips', 0)} positive clips; scene-matched: "
               f"{counts.get('scene_strata', 0)} light/weather/scene groups; traffic-matched: "
               f"{counts.get('traffic_strata', 0)} density tertiles")
    typer.echo(f"{'feature':20s} {'pooled':>7s} {'within':>7s} {'scene':>7s} {'traffic':>8s}   "
               "(within ~0.5 = clip marker, not event timing)")
    for d in rows[:top or None]:
        typer.echo(f"{d['feature']:20s} {d['pooled']:7.3f} {d['within_clip']:7.3f} {d['scene_matched']:7.3f} "
                   f"{d['traffic_matched']:8.3f}")
    if out_json:
        out_json.write_text(json.dumps({"counts": counts, "rows": rows}, indent=2))


def _apply_gbm(cfg: dict, gbm: str | None, device: str | None) -> dict:
    """--gbm / --device override the config's stage1 section (hgb = scikit-learn CPU, xgboost = GPU-capable)."""
    s1 = cfg.setdefault("stage1", {})
    if gbm:
        if gbm not in ("hgb", "xgboost"):
            raise typer.BadParameter("--gbm must be hgb or xgboost")
        s1["gbm"] = gbm
    if device:
        s1["device"] = device
    return cfg


@app.command("autoresearch-eval")
def autoresearch_eval(
        run: Path = typer.Option(..., help="Training run with stored features (e.g. runs\\nexar_v6)"),
        perception: Path = typer.Option(..., help="Run holding perception/*.json.gz (e.g. runs\\nexar_v4)"),
        root: Path = typer.Option(..., help="Nexar dataset root"),
        heldout: Path = typer.Option(Path("runs/nexar_heldout"), help="Held-out run: refused if any clip leaks in"),
        state: Path = typer.Option(Path("autoresearch/state"), help="Git-ignored loop state (results.tsv, best.json)"),
        desc: str = typer.Option("", help="One line: what this experiment changed"),
        config: Path | None = typer.Option(None, help="Override YAML"),
        seeds: int = typer.Option(3, help="Fold/seed draws (noise estimate)"),
        workers: int = typer.Option(0, help="Processes for the experimental cues (0 = all cores)"),
        gbm: str | None = typer.Option(None, help="Stage-1 booster: hgb (scikit-learn, CPU) or xgboost (GPU)"),
        device: str | None = typer.Option(None, help="xgboost device: cuda (GPU, default) or cpu"),
        tests: bool = typer.Option(True, help="Run the fast guard tests first")):
    """Referee for the autoresearch loop: score mining/experimental.py, decide KEEP/DISCARD, log it."""
    from .eval.autoresearch import decide, evaluate, git_commit, load_oof, record, run_tests

    repo = Path(__file__).resolve().parents[2]
    cfg = _apply_gbm(load_config(config), gbm, device)
    if cfg["stage1"].get("gbm", "hgb") != "hgb" and state == Path("autoresearch/state"):
        state = Path(f"autoresearch/state_{cfg['stage1']['gbm']}")  # never compare across boosters
    commit = git_commit(repo)
    best_path = state / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    if tests:
        ok, tail = run_tests(repo)
        if not ok:
            record(state, commit, None, "CRASH", f"guard tests failed: {tail}", desc)
            typer.echo(f"VERDICT: CRASH (guard tests failed: {tail})")
            raise typer.Exit(1)
    try:
        best_oof = load_oof(state / "best_oof.npz") if best else None
        r = evaluate(run, perception, root, cfg, tuple(range(seeds)), workers=workers,
                     heldout=heldout, best_oof=best_oof, log=typer.echo)
    except Exception as e:  # noqa: BLE001 - a broken experiment is logged as a crash, not a traceback
        record(state, commit, None, "CRASH", f"{type(e).__name__}: {e}", desc)
        typer.echo(f"VERDICT: CRASH ({type(e).__name__}: {e})")
        raise typer.Exit(1) from e
    verdict, reason = decide(best, r, paired=r.get("paired"), paired_fw=r.get("paired_fw"))
    if best and r.get("paired") is None:
        reason += " (no paired check: best has no stored predictions; score the best commit once with a fresh --state)"
    record(state, commit, r, verdict, reason, desc)
    typer.echo("---")
    for k in ("auc_mean", "auc_std", "fw_per_min", "recall", "early_recall", "compression", "within_clip_auc",
              "threshold", "n_features", "seconds"):
        typer.echo(f"{k}: {r[k]:.4f}" if isinstance(r[k], float) else f"{k}: {r[k]}")
    if r.get("paired"):
        pr = r["paired"]
        typer.echo(f"paired_gain: {pr['gain']:+.4f} (95% CI {pr['ci95'][0]:+.4f}, {pr['ci95'][1]:+.4f}; "
                   f"{pr['n_clips']} clips, {pr['n_boot']} draws)")
    if r.get("paired_fw"):
        pf = r["paired_fw"]
        typer.echo(f"paired_fw_change: {pf['change']:+.2f}/min (95% CI {pf['ci95'][0]:+.2f}, {pf['ci95'][1]:+.2f})")
    if best:
        typer.echo(f"best_so_far: auc {best['auc_mean']:.4f} fw/min {best['fw_per_min']:.2f} "
                   f"within {best['within_clip_auc']:.3f} ({best.get('commit')})")
    typer.echo(f"VERDICT: {verdict} ({reason})")


@app.command("autoresearch-sweep")
def autoresearch_sweep(
        run: Path = typer.Option(..., help="Training run with stored features (e.g. runs\\nexar_v6)"),
        perception: Path = typer.Option(..., help="Run holding perception/*.json.gz (e.g. runs\\nexar_v4)"),
        root: Path = typer.Option(..., help="Nexar dataset root"),
        heldout: Path = typer.Option(Path("runs/nexar_heldout"), help="Held-out run: refused if any clip leaks in"),
        state: Path = typer.Option(Path("autoresearch/state"), help="Git-ignored loop state"),
        only: str = typer.Option("", help="Comma list of catalog cues to try (default: all)"),
        config: Path | None = typer.Option(None, help="Override YAML"),
        seeds: int = typer.Option(3, help="Fold/seed draws (noise estimate)"),
        workers: int = typer.Option(0, help="Processes for computing cues (0 = all cores)"),
        write: bool = typer.Option(True, help="Write the kept cues into mining/experimental.py (KEPT)"),
        gbm: str | None = typer.Option(None, help="Stage-1 booster: hgb (scikit-learn, CPU) or xgboost (GPU)"),
        device: str | None = typer.Option(None, help="xgboost device: cuda (GPU, default) or cpu"),
        hard_negatives: bool = typer.Option(False, help="Last round: retrain the kept cues with hard-negative "
                                            "mining (repeat the model's own false alarms), judged by the referee"),
        tests: bool = typer.Option(True, help="Run the fast guard tests first")):
    """The Karpathy loop without an LLM agent: try each catalog cue, keep it only if the referee says KEEP."""
    from .eval.autoresearch import run_tests, sweep, write_kept

    repo = Path(__file__).resolve().parents[2]
    if tests:
        ok, tail = run_tests(repo)
        if not ok:
            typer.echo(f"guard tests failed: {tail}")
            raise typer.Exit(1)
    cfg = _apply_gbm(load_config(config), gbm, device)
    if cfg["stage1"].get("gbm", "hgb") != "hgb" and state == Path("autoresearch/state"):
        state = Path(f"autoresearch/state_{cfg['stage1']['gbm']}")  # never compare across boosters
    typer.echo(f"Stage-1 booster: {cfg['stage1'].get('gbm', 'hgb')}; loop state: {state}")
    r = sweep(run, perception, root, cfg, state, [x.strip() for x in only.split(",") if x.strip()],
              tuple(range(seeds)), workers=workers, heldout=heldout, repo=repo, hard_negatives=hard_negatives,
              log=typer.echo)
    b0, b = r["baseline"], r["best"]
    typer.echo(f"\n{'cue':24s} {'verdict':8s} {'AUC':>7s} {'+-':>6s} {'paired gain [95% CI]':>28s} "
               f"{'fw/min':>7s} {'fw change [95% CI]':>22s} {'within':>7s}")
    for x in r["rounds"]:
        ci = f"{x['paired_gain']:+.4f} [{x['paired_ci95'][0]:+.4f}, {x['paired_ci95'][1]:+.4f}]"
        fci = f"{x['fw_change']:+.2f} [{x['fw_change_ci95'][0]:+.2f}, {x['fw_change_ci95'][1]:+.2f}]"
        typer.echo(f"{x['cue']:24s} {x['verdict']:8s} {x['auc_mean']:7.4f} {x['auc_std']:6.4f} {ci:>28s} "
                   f"{x['fw_per_min']:7.2f} {fci:>22s} {x['within_clip_auc']:7.3f}")
    typer.echo(f"\nbaseline: AUC {b0['auc_mean']:.4f}, {b0['fw_per_min']:.2f} false windows/min, within {b0['within_clip_auc']:.3f}")
    typer.echo(f"best:     AUC {b['auc_mean']:.4f}, {b['fw_per_min']:.2f} false windows/min, within {b['within_clip_auc']:.3f}")
    typer.echo(f"kept cues: {r['kept'] or 'none'}")
    if hard_negatives:
        typer.echo(f"hard negatives: {'KEEP - train with --hard-negatives' if r['hard_negatives'] else 'DISCARD'}")
    if write:
        typer.echo(f"written to {write_kept(r['kept'])} - commit it, then run the one-time held-out check")


@app.command("audit-false-alarms")
def audit_false_alarms(run: Path = typer.Option(..., help="Rescored held-out run (clips/*.json + source videos)"),
                       config: Path | None = typer.Option(None, help="Override YAML (vlm backend/model)"),
                       near_miss: int = typer.Option(50, help="Labelled near-miss windows (judge sensitivity)"),
                       unflagged: int = typer.Option(50, help="Unflagged normal windows (base rate)"),
                       frames: int = typer.Option(10, help="Frames per clip for the judge"),
                       rebuild: bool = typer.Option(False, help="Re-cut clips and restart the judge from scratch")):
    """Step 1, fully automatic: are the false alarms real close calls? Cut clips, blind VLM judge, score, decide."""
    from .eval.review import audit
    from .vlm.factory import build_backend

    def prog(n, t):
        if n % 25 == 0 or n == t:
            typer.echo(f"  {n}/{t}")

    r = audit(run, build_backend(load_config(config)), near_miss, unflagged, n_frames=frames, rebuild=rebuild,
              progress=prog)
    sens, fpr, fl = r["judge_sensitivity"], r["judge_false_close_call_rate"], r["flagged_close_call_observed"]
    typer.echo("items: " + ", ".join(f"{k} {v}" for k, v in r["items"].items()) + f"   judge: {r['judge']}")
    typer.echo(f"judge on labelled near-misses (sensitivity): {sens['share']:.2f} "
               f"[{sens['ci95'][0]:.2f}, {sens['ci95'][1]:.2f}]")
    typer.echo(f"judge 'close call' on unflagged normal (base rate / false positives): {fpr['share']:.2f} "
               f"[{fpr['ci95'][0]:.2f}, {fpr['ci95'][1]:.2f}]")
    typer.echo(f"flagged false alarms judged close calls: {fl['share']:.2f} [{fl['ci95'][0]:.2f}, {fl['ci95'][1]:.2f}]"
               + (f"  -> corrected for judge error: {r['flagged_close_call_corrected']:.2f}"
                  if r["flagged_close_call_corrected"] is not None else ""))
    b = r["model_beats_base_rate"]
    typer.echo(f"flagged vs unflagged: {b['difference']:+.2f} (one-sided Fisher p={b['fisher_p_one_sided']:.4f})")
    typer.echo(f"top causes of flagged non-conflicts: {r['top_causes']}")
    typer.echo(f"\nDECISION: {r['decision']}")
    typer.echo(f"Full result: {(run / 'false_alarm_audit.json').resolve()}")


@app.command("review-sheet")
def review_sheet(run: Path = typer.Option(..., help="Rescored run (clips/*.json with windows + source videos)"),
                 near_miss: int = typer.Option(50, help="Near-miss controls (labelled event windows of positives)"),
                 unflagged: int = typer.Option(50, help="Random windows of normal clips the model did NOT flag"),
                 context: float = typer.Option(1.0, help="Seconds of video added before and after each window"),
                 seed: int = typer.Option(0, help="Sampling / shuffle seed")):
    """Blind video review: every false alarm on normal clips + unflagged-normal and near-miss controls."""
    from .eval.review import build_review

    page, key, counts = build_review(run, near_miss, unflagged, seed, context,
                                     progress=lambda n, t: typer.echo(f"  cut {n}/{t}") if n % 25 == 0 or n == t else None)
    typer.echo(f"{counts['flagged_normal']} flagged (false-alarm) + {counts['unflagged_normal']} unflagged normal + "
               f"{counts['near_miss']} near-miss windows, shuffled and blinded")
    typer.echo(f"Open in a browser: {page.resolve()}")
    typer.echo(f"Answer key (do not open before reviewing): {key.resolve()}")


@app.command("review-judge")
def review_judge(run: Path = typer.Option(..., help="Run with review_key.json and review_clips/"),
                 config: Path | None = typer.Option(None, help="Override YAML (vlm backend/model)"),
                 frames: int = typer.Option(10, help="Frames sampled per clip for the judge"),
                 video_model: str = typer.Option("", help="Native-video judge (transformers), e.g. "
                                                 "Qwen/Qwen3-VL-2B-Instruct; empty = the configured backend"),
                 fps: float = typer.Option(4.0, help="Video judge: frames per second given to the model"),
                 max_frames: int = typer.Option(32, help="Video judge: frame cap per clip"),
                 load_4bit: bool = typer.Option(False, help="Video judge: 4-bit weights (needs bitsandbytes)"),
                 out: Path | None = typer.Option(None, help="Verdict CSV (default <run>/review_judge.csv; give each "
                                                 "judge its own file - the run resumes from it)")):
    """Independent blind VLM judge on the review clips (no telemetry, resumable)."""
    from .eval.review import judge_review
    from .vlm.factory import build_backend

    if video_model:
        from .vlm.hf_video import HFVideoBackend

        backend = HFVideoBackend(video_model, fps, max_frames, load_4bit=load_4bit)
    else:
        backend = build_backend(load_config(config))
    out = judge_review(run, backend, frames, out_csv=out,
                       progress=lambda n, t: typer.echo(f"  judged {n}/{t}") if n % 10 == 0 or n == t else None)
    st = backend.stats.as_dict()
    if st["calls"]:
        typer.echo(f"calls {st['calls']}, valid JSON first try {st['json_validity']:.3f}, failures {st['failures']}, "
                   f"{st['mean_s']:.1f} s per clip")
    typer.echo(f"Judge verdicts: {out.resolve()}")


@app.command("review-score")
def review_score(run: Path = typer.Option(..., help="Run folder holding review_key.json"),
                 answers: list[Path] = typer.Option(..., help="Answer CSVs (human exports and/or judge); repeatable"),
                 out_json: Path | None = typer.Option(None, help="Also write the scores as JSON")):
    """Score a blind review: false-alarm vs base-rate close calls, control recognition, causes, agreement."""
    from .eval.review import score_review

    s = score_review(answers, run / "review_key.json")
    typer.echo("items: " + ", ".join(f"{k} {v}" for k, v in s["items"].items()))
    for name, r in s["raters"].items():
        typer.echo(f"\n== {name} ({r['answered']} answered)")
        for kind, d in r["arms"].items():
            typer.echo(f"  {kind} (n={d['n']}): " + "  ".join(
                f"{v} {x['share']:.2f} [{x['ci95'][0]:.2f},{x['ci95'][1]:.2f}]" for v, x in d["verdicts"].items()))
        c = r["flagged_vs_unflagged_close_call"]
        typer.echo(f"  close calls: flagged {c['flagged']:.2f} vs unflagged {c['unflagged']:.2f} "
                   f"(difference {c['difference']:+.2f}, one-sided Fisher p={c['fisher_p_one_sided']:.4f})")
        fl = r["second_stage_filter"]
        typer.echo(f"  as a second-stage filter: keeps {fl['near_miss_kept']:.2f} of near-misses, removes "
                   f"{fl['false_alarms_removed']:.2f} of false alarms (cant_tell is kept)")
        top = sorted(r["arms"]["flagged_normal"]["causes_of_non_conflicts"].items(), key=lambda kv: -kv[1])
        tagged = ", ".join(f"{k} {n}" for k, n in top if n)
        typer.echo(f"  causes of flagged non-conflicts: {tagged or 'none tagged'}")
    for pair, g in s["agreement"].items():
        typer.echo(f"\nagreement {pair}: n={g['n']}, kappa {g['kappa_4class']:.2f} (4-class), "
                   f"{g['kappa_close_call']:.2f} (close call vs not)")
    typer.echo("\n-- each rater vs the dataset's own labels (Nexar annotators; close call vs not, cant_tell left out)")
    for name, g in s["vs_dataset_labels"].items():
        typer.echo(f"  {name}: n={g['n']}, kappa {g['kappa_close_call']:.2f}, agreement {g['raw_agreement']:.3f} "
                   f"[{g['ci95'][0]:.3f}, {g['ci95'][1]:.3f}]; labelled near-misses called close call "
                   f"{g['labelled_positive_called_close_call']}/{g['labelled_positive']}, labelled negatives "
                   f"called close call {g['labelled_negative_called_close_call']}/{g['labelled_negative']}")
    if out_json:
        out_json.write_text(json.dumps(s, indent=2))


@app.command("review-pack")
def review_pack_cmd(run: Path = typer.Option(..., help="Run folder holding review.html + review_clips/"),
                    out: Path | None = typer.Option(None, help="Zip to write (default <run>/review_pack.zip)")):
    """Zip the blind review page + clips (never the answer key) to send to a second reviewer."""
    from .eval.expert import review_pack

    z = review_pack(run, out)
    typer.echo(f"Send this to the second reviewer: {z.resolve()} ({z.stat().st_size / 1e6:.0f} MB)")
    typer.echo("Their CSV is scored with review-score, next to yours (--answers twice): kappa = inter-rater agreement.")


@app.command("expert-sheet")
def expert_sheet(cards: Path = typer.Option(Path("results/diagnosis/near_miss_cards.jsonl"),
                                            help="Trigger cards (jsonl) whose tags are checked"),
                 out: Path = typer.Option(Path("runs/expert_check"), help="Output folder (page, clips, key)"),
                 n: int = typer.Option(50, help="Events to sample at random"),
                 seed: int = typer.Option(0, help="Sampling seed"),
                 assignments: Path | None = typer.Option(Path("results/taxonomy/assignments.json"),
                                                         help="Failure-mode assignments (recorded in the key)")):
    """Blind expert check of the SOTIF tags: cut clips of sampled events and build the tagging page."""
    from .eval.expert import build_expert_sheet

    page, key = build_expert_sheet(cards, out, n, seed, assignments=assignments if assignments and assignments.exists()
                                   else None, progress=lambda i, t: typer.echo(f"  cut {i}/{t}") if i % 10 == 0 or i == t else None)
    typer.echo(f"Page: {page.resolve()}\nKey (do not show the expert): {key.resolve()}")


@app.command("expert-score")
def expert_score(key: Path = typer.Option(Path("runs/expert_check/expert_key.json"), help="expert_key.json"),
                 answers: list[Path] = typer.Option(..., help="Expert CSVs (repeatable)"),
                 out_json: Path | None = typer.Option(None, help="Also write the scores as JSON")):
    """Agreement of expert tags with the pipeline's SOTIF tags, per field (share, Wilson CI, kappa)."""
    from .eval.expert import score_expert

    s = score_expert(answers, key)
    rule = s["rule"]
    typer.echo(f"{s['items']} events; a field is expert-supported if agreement >= {rule['min_agree']:.0%} "
               f"and kappa >= {rule['min_kappa']}")
    for name, r in s["raters"].items():
        h = r["hazard_visible"]
        typer.echo(f"\n== {name} ({r['answered']} answered): hazardous event visible {h['share']:.2f} "
                   f"[{h['ci95'][0]:.2f},{h['ci95'][1]:.2f}] (n={h['n']})")
        for f, d in r["fields"].items():
            verdict = "SUPPORTED" if d["supported"] else "not supported"
            typer.echo(f"  {f:21s} agree {d['share']:.2f} [{d['ci95'][0]:.2f},{d['ci95'][1]:.2f}] n={d['n']:2d}  "
                       f"kappa {d['kappa']:.2f}  {verdict}")
            for x in d["top_disagreements"][:3]:
                typer.echo(f"      pipeline {x['pipeline']} -> expert {x['expert']}: {x['n']}")
    for pair, ks in s["agreement"].items():
        typer.echo(f"\nexperts {pair}: " + ", ".join(f"{f} kappa {k:.2f}" for f, k in ks.items()))
    if out_json:
        out_json.write_text(json.dumps(s, indent=2))


@app.command("nexar-eval")
def nexar_eval(run: Path = typer.Option(..., help="Folder written by `sotif-miner nexar`"),
               root: Path = typer.Option(..., help="Nexar dataset root"),
               split: str = typer.Option("train"),
               bootstrap: int = typer.Option(0, help="Bootstrap resamples for 95% CIs (e.g. 2000); 0 = off"),
               out_metrics: Path | None = typer.Option(None, help="Write metrics (with CIs) to this JSON"),
               metrics_kind: str = typer.Option("", help="Stamp _meta.kind in out-metrics, e.g. held_out"),
               dataset: str = typer.Option("nexar", help="nexar | ccd (Car Crash Dataset; scored like Nexar train)")):
    """Score a Nexar run: recall, early recall before alert, lead time, false alarms, compression / AP."""
    from .datasets.nexar import load_nexar
    from .eval.nexar_eval import ClipResult, evaluate_test, evaluate_train

    if dataset == "ccd":
        from .datasets.ccd import load_ccd

        clips, split = {c.clip_id: c for c in load_ccd(root)}, "train"
    elif dataset == "nexar":
        clips = {c.clip_id: c for c in load_nexar(root, split)}
    else:
        raise typer.BadParameter("dataset must be nexar or ccd")
    results = []
    for f in sorted((run / "clips").glob("*.json")):
        rec, samples, windows = _load_clip(f)
        if rec["clip_id"] in clips:
            results.append(ClipResult(_clip_for(rec, clips), samples, windows, rec["duration_s"]))
    if not results:
        raise typer.BadParameter(f"no finished clips under {run / 'clips'}")
    metrics = evaluate_train(results, group_auc=True) if split == "train" else evaluate_test(results)
    if bootstrap:
        from .eval.bootstrap import bootstrap_test_ap, bootstrap_train

        if split == "train":
            metrics["ci"] = bootstrap_train(results, ("recall", "early_recall_before_alert", "median_lead_time_s",
                                                      "negative_windows_per_minute", "compression", "step_auc"),
                                            n=bootstrap)
        else:
            metrics["ci"] = bootstrap_test_ap(results, n=bootstrap)
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if out_metrics:
        payload = metrics["ci"] if "ci" in metrics else metrics
        if metrics_kind:
            payload = {**payload, "_meta": {"kind": metrics_kind, "split": split, "n": len(results)}}
        out_metrics.write_text(json.dumps(payload, indent=2))
    typer.echo(json.dumps({k: v for k, v in metrics.items() if k != "by_group"}, indent=2, default=str))
    typer.echo(f"Full metrics (incl. weather/light/scene breakdown): {(run / 'metrics.json').resolve()}")




@app.command("window-onsets")
def window_onsets(run: Path = typer.Option(..., help="Scored run folder (clips/*.json)"),
                  root: Path = typer.Option(..., help="Dataset root (labels)"),
                  dataset: str = typer.Option("nexar", help="nexar | ccd"),
                  edges: str = typer.Option("2,10", help="Bin edges in seconds from the clip start")):
    """Where false windows start on negative clips: windows per minute per time bin (clip-start artefacts)."""
    from .eval.nexar_eval import ClipResult, onset_profile

    if dataset == "ccd":
        from .datasets.ccd import load_ccd

        clips = {c.clip_id: c for c in load_ccd(root)}
    else:
        from .datasets.nexar import load_nexar

        clips = {c.clip_id: c for c in load_nexar(root, "train", require_video=False)}
    results = []
    for f in sorted((run / "clips").glob("*.json")):
        rec, samples, windows = _load_clip(f)
        if rec["clip_id"] in clips:
            results.append(ClipResult(_clip_for(rec, clips), samples, windows, rec["duration_s"]))
    prof = onset_profile(results, tuple(float(x) for x in edges.split(",")))
    typer.echo(f"{run}: false windows on negative clips, by where they start")
    for b in prof:
        span = f"{b['from_s']:.0f}-{b['to_s']:.0f} s" if b["to_s"] is not None else f">= {b['from_s']:.0f} s"
        rate = f"{b['per_minute']:.2f}" if b["per_minute"] is not None else "-"
        typer.echo(f"  {span:>9}: {b['windows']:5d} windows over {b['minutes']:7.1f} min = {rate:>5} per min; "
                   f"{b['clips_with_window']}/{b['clips']} clips")

@app.command("metrics-table")
def metrics_table(runs: list[str] = typer.Argument(..., help="label=run_folder pairs (each holding metrics.json "
                                                   "from nexar-eval)"),
                  out_json: Path | None = typer.Option(None, help="Also write the table as JSON")):
    """One table across evaluated runs: step AUC with CI, recall, false alarms, and per-scene step AUC."""
    rows = []
    for item in runs:
        label, _, folder = item.partition("=")
        m = json.loads((Path(folder) / "metrics.json").read_text())
        ci = (m.get("ci") or {}).get("step_auc", {}).get("ci95")
        g = m.get("by_group", {})
        rows.append({"label": label, "step_auc": m.get("step_auc"), "ci95": ci,
                     "auc_neg_clips": m.get("step_auc_negative_clips"), "recall": m.get("recall"),
                     "neg_flagged": m.get("negative_clip_false_alarm_rate"),
                     "win_per_min": m.get("negative_windows_per_minute"),
                     "auc_ego": g.get("scene=ego_involved", {}).get("step_auc"),
                     "auc_other": g.get("scene=other_vehicles", {}).get("step_auc")})

    def f(x, w=5, d=2):
        return f"{x:{w}.{d}f}" if isinstance(x, (int, float)) else " " * (w - 1) + "-"

    w = max(len(r["label"]) for r in rows)
    typer.echo(f"{'run':<{w}}  step AUC [95% CI]         vs neg clips  recall  neg clips flagged  win/min  "
               "AUC ego  AUC other")
    for r in rows:
        ci = f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]" if r["ci95"] else " " * 14
        typer.echo(f"{r['label']:<{w}}  {f(r['step_auc'], 5, 3)} {ci}  {f(r['auc_neg_clips'], 5, 3)}"
                   f"         {f(r['recall'])}   {f(r['neg_flagged'])}"
                   f"              {f(r['win_per_min'])}   {f(r['auc_ego'], 5, 3)}    {f(r['auc_other'], 5, 3)}")
    if out_json:
        out_json.write_text(json.dumps(rows, indent=2))

if __name__ == "__main__":
    app()
