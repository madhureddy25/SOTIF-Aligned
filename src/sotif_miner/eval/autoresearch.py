"""Fixed referee for the autoresearch (Karpathy) loop. The loop agent edits only `mining/experimental.py`.

One experiment = compute the experimental cues from cached perception logs, train the learned Stage 1 (drop-markers
feature set + experimental cues) with 5-fold CV over the training clips for several fold/seed draws, and report:

* auc_mean / auc_std  - step-level out-of-fold AUC across seeds (the primary metric; std = run-to-run noise);
* fw_per_min, recall, early_recall, compression at the threshold with the most video discarded and recall >= 0.9;
* within_clip_auc     - the confound guardrail (event moment vs. the same clip's quiet moments).

`decide` keeps a change only if AUC beats the best kept result by more than the noise, the gain holds up under a
paired clip bootstrap (resample clips, score both models on the same draw; the 95% interval of the AUC gain must
exclude zero), false windows do not clearly rise (a paired bootstrap of the change, each model at its own threshold)
and the within-clip AUC does not fall. Guardrails use the seed-averaged predictions. The fold/seed spread alone misses
the noise from *which* clips were drawn, which is several times larger. The 200 held-out clips are refused
outright; they are scored once, at the end.
"""

from __future__ import annotations

import copy
import json
import subprocess
import time
from pathlib import Path

import numpy as np

HARD_NEG = "(hard negatives)"  # the sweep's optional last round: same cues, retrained with hard-negative mining
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _exp_for_clip(args: tuple[str, str, dict]) -> tuple[str, list[dict]]:
    """Worker: experimental cues per step of one clip (top-level so Windows' spawn can pickle it)."""
    from ..mining.runner import load_log
    from ..mining.scorer import experimental_step, iter_steps

    clip_id, path, cfg = args
    log = load_log(path)
    return clip_id, [experimental_step(fr, prev, log) for _, fr, prev in iter_steps(log, cfg)]


def perception_dir(p: Path) -> Path:
    """Accept a run folder (as `diagnose --perception` does) or its perception/ subfolder."""
    return p / "perception" if (p / "perception").is_dir() else p


def add_experimental_features(recs: list[dict], perception: Path, cfg: dict, workers: int = 0) -> int:
    """Merge the current experimental cues into each record's stored features (in place). Returns #clips."""
    from ..mining.experimental import EXP_FEATURES

    if not EXP_FEATURES:
        return 0
    perception = perception_dir(perception)
    jobs = [(r["clip_id"], str(perception / f"{r['clip_id']}.json.gz"), cfg) for r in recs]
    missing = [j[1] for j in jobs if not Path(j[1]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} perception caches missing, e.g. {missing[0]}")
    if workers == 1:
        results = map(_exp_for_clip, jobs)
    else:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(workers or None)
        results = pool.imap_unordered(_exp_for_clip, jobs, chunksize=4)
    by_id = {r["clip_id"]: r for r in recs}
    n = 0
    for cid, steps in results:
        feats = by_id[cid]["features"]
        if len(steps) != len(feats):
            raise ValueError(f"{cid}: {len(steps)} experimental steps vs {len(feats)} stored steps")
        for f, x in zip(feats, steps, strict=True):
            f.update(x)
        n += 1
    if workers != 1:
        pool.close()
        pool.join()
    return n


def load_training_recs(run: Path, heldout: Path | None) -> list[dict]:
    """Mined training clips with features and labels; refuses the run if any held-out clip is in it."""
    recs = [json.loads(f.read_text()) for f in sorted((run / "clips").glob("*.json"))]
    recs = [r for r in recs if r.get("features") and "positive" in r]
    if heldout is not None and (heldout / "clips").exists():
        locked = {f.stem for f in (heldout / "clips").glob("*.json")}
        leak = locked & {r["clip_id"] for r in recs}
        if leak:
            raise RuntimeError(f"{len(leak)} held-out clips found in the training run (e.g. {sorted(leak)[0]})")
    return recs


def step_auc(recs: list[dict], oof: dict) -> float:
    from ..eval.nexar_eval import _auc
    from ..mining.learned import step_labels

    pe, pn = [], []
    for r in recs:
        y = step_labels(r["features"], bool(r["positive"]), r.get("event_s"), r.get("alert_s"))
        p = oof[r["clip_id"]]
        pe += list(p[y == 1])
        if not r["positive"]:
            pn += list(p[y == 0])
    return float(_auc(np.array(pe), np.array(pn)))



def _step_table(recs: list[dict]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    """The steps step_auc scores: event steps (label 1, any clip) and steps of normal clips (label 0).
    Returns per kept step its clip index and label, per clip the kept-step mask, and per clip positive/negative."""
    from ..mining.learned import step_labels

    clip_ix, labels, masks = [], [], []
    for i, r in enumerate(recs):
        y = step_labels(r["features"], bool(r["positive"]), r.get("event_s"), r.get("alert_s"))
        keep = (y == 1) | ((y == 0) & (not r["positive"]))
        masks.append(keep)
        clip_ix.append(np.full(int(keep.sum()), i))
        labels.append(y[keep])
    pos_clip = np.array([bool(r["positive"]) for r in recs])
    return np.concatenate(clip_ix), np.concatenate(labels), masks, pos_clip


def _auc_groups(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """Tie group of every step in ascending score order (equal scores share a group)."""
    _, inv = np.unique(scores, return_inverse=True)
    return inv, int(inv.max()) + 1 if len(inv) else 0


def _weighted_auc(group: np.ndarray, n_groups: int, is_pos: np.ndarray, w: np.ndarray) -> float:
    """Mann-Whitney AUC with per-step weights (clip multiplicities of a bootstrap draw), ties counted half."""
    pos = np.bincount(group, w * is_pos, n_groups)
    neg = np.bincount(group, w * ~is_pos, n_groups)
    below = np.cumsum(neg) - neg
    den = pos.sum() * neg.sum()
    return float((pos * (below + 0.5 * neg)).sum() / den) if den > 0 else float("nan")


def paired_auc_gain(recs: list[dict], oof_a: dict, oof_b: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUC(b) - AUC(a) on the same clips, with a 95% interval from a paired clip bootstrap: positive and normal
    clips are resampled separately (so every draw keeps the class balance) and both models are scored on the same
    draw. Clips missing from either prediction set are left out (and counted)."""
    common = [r for r in recs if r["clip_id"] in oof_a and r["clip_id"] in oof_b]
    clip_ix, labels, masks, pos_clip = _step_table(common)
    is_pos = labels == 1
    sa = np.concatenate([oof_a[r["clip_id"]][m] for r, m in zip(common, masks, strict=True)])
    sb = np.concatenate([oof_b[r["clip_id"]][m] for r, m in zip(common, masks, strict=True)])
    ga, na = _auc_groups(sa)
    gb, nb = _auc_groups(sb)
    ones = np.ones(len(labels))
    gain = _weighted_auc(gb, nb, is_pos, ones) - _weighted_auc(ga, na, is_pos, ones)
    rng = np.random.default_rng(seed)
    P, N, n = np.flatnonzero(pos_clip), np.flatnonzero(~pos_clip), len(common)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        wc = (np.bincount(rng.choice(P, len(P)), minlength=n) + np.bincount(rng.choice(N, len(N)), minlength=n))
        w = wc[clip_ix].astype(float)
        diffs[k] = _weighted_auc(gb, nb, is_pos, w) - _weighted_auc(ga, na, is_pos, w)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"gain": float(gain), "ci95": [float(lo), float(hi)], "n_boot": n_boot, "n_clips": n,
            "n_missing": len(recs) - n}


def public(d: dict) -> dict:
    """A result without its in-memory predictions (keys starting with '_'), for JSON."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


def save_oof(path: Path, oof: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        np.savez_compressed(fh, **oof)


def load_oof(path: Path) -> dict | None:
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def within_clip_auc(recs: list[dict], oof: dict, pre_s: float = 1.5, post_s: float = 0.5, margin_s: float = 2.5,
                    warmup_s: float = 2.0) -> float:
    """Confound guardrail: model score in the event band vs. the same positive clip's steps far from it."""
    from .confound import stratified_auc

    strata = []
    for r in recs:
        if not r.get("positive") or r.get("event_s") is None:
            continue
        ev = r["event_s"]
        lo = (r["alert_s"] if r.get("alert_s") is not None else ev) - pre_s
        hi = ev + post_s
        t = np.array([f["t"] for f in r["features"]])
        p = oof[r["clip_id"]]
        band = (t >= lo) & (t <= hi) & (t >= warmup_s)
        far = ((t < lo - margin_s) | (t > hi + margin_s)) & (t >= warmup_s)
        strata.append((p[band], p[far]))
    return stratified_auc(strata)[0]


def _op_table(recs: list[dict], oof: dict, cfg: dict, clips: dict) -> dict:
    """Per threshold and clip, what the operating point is made of: detected (positive clips), false windows and
    minutes (normal clips), seconds covered. Lets the operating point be re-chosen on any bootstrap draw."""
    from ..eval.nexar_eval import ClipResult
    from ..mining.learned import learned_samples
    from ..mining.scorer import slice_windows

    use = [r for r in recs if r["clip_id"] in clips and r["clip_id"] in oof]
    T, n = len(THRESHOLDS), len(use)
    hit, early, nwin, cov = (np.zeros((T, n)) for _ in range(4))
    for ti, thr in enumerate(THRESHOLDS):
        c2 = copy.deepcopy(cfg)
        c2["mining"]["t_on"], c2["mining"]["t_off"] = thr, thr * 0.7
        for ci, r in enumerate(use):
            s = learned_samples(r["features"], oof[r["clip_id"]], c2)
            w = slice_windows(s, [set(i) for i in r.get("implicated", [])], c2, r["fps"], r.get("last_frame", 0),
                              r["clip_id"])
            res = ClipResult(clips[r["clip_id"]], s, w, r["duration_s"])
            hit[ti, ci], early[ti, ci], nwin[ti, ci], cov[ti, ci] = _clip_parts(res)
    return {"clip_ids": [r["clip_id"] for r in use], "pos": np.array([bool(clips[r["clip_id"]].positive) for r in use]),
            "dur": np.array([float(r["duration_s"]) for r in use]), "hit": hit, "early": early, "nwin": nwin,
            "cov": cov}


def _clip_parts(res) -> tuple[float, float, float, float]:
    """One clip at one threshold, counted exactly as evaluate_train counts it."""
    from ..eval.nexar_eval import _covered_seconds, _win_span

    cov = _covered_seconds(res)
    if not res.clip.positive:
        return 0.0, 0.0, float(len(res.windows)), cov
    ev, al = res.clip.event_in_clip_s(), res.clip.alert_in_clip_s()
    if ev is None:
        return 0.0, 0.0, 0.0, cov
    al = al if al is not None else ev
    hit = early = False
    for w in res.windows:
        s, e, on = _win_span(w)
        if s <= ev + 1.0 and e >= al - 1.0:
            hit = True
            early = early or on <= al + 1e-6
    return float(hit), float(early), 0.0, cov


def _op_pick(tab: dict, w: np.ndarray, target_recall: float = 0.9) -> tuple[int, np.ndarray]:
    """Index of the operating threshold under clip weights `w` (train-stage1's rule: most video discarded among
    thresholds with recall >= target, else the best recall), plus the per-threshold false windows/min."""
    pos, dur = tab["pos"], tab["dur"]
    recall = (tab["hit"] * (w * pos)).sum(1) / max((w * pos).sum(), 1e-12)
    neg_min = (w * ~pos * dur).sum() / 60.0
    fw = (tab["nwin"] * (w * ~pos)).sum(1) / neg_min if neg_min else np.full(len(recall), np.nan)
    comp = 1.0 - (tab["cov"] * w).sum(1) / max((w * dur).sum(), 1e-12)
    ok = np.flatnonzero(recall >= target_recall - 1e-12)
    if len(ok):
        return int(ok[np.argmax(comp[ok])]), fw
    return int(max(range(len(recall)), key=lambda i: (recall[i], comp[i]))), fw


def operating_point(recs: list[dict], oof: dict, cfg: dict, clips: dict, target_recall: float = 0.9,
                    table: dict | None = None) -> dict:
    """Same threshold rule as train-stage1: most video discarded among thresholds with recall >= target."""
    tab = table if table is not None else _op_table(recs, oof, cfg, clips)
    pos, dur, ones = tab["pos"], tab["dur"], np.ones(len(tab["dur"]))
    i, fw = _op_pick(tab, ones, target_recall)
    n_pos, neg = max(int(pos.sum()), 1), ~pos
    return {"threshold": THRESHOLDS[i], "recall": float(tab["hit"][i].sum() / n_pos),
            "early_recall": float(tab["early"][i].sum() / n_pos), "fw_per_min": float(fw[i]),
            "compression": float(1.0 - tab["cov"][i].sum() / dur.sum()),
            "normal_clips_flagged": float((tab["nwin"][i][neg] > 0).sum() / max(int(neg.sum()), 1)),
            "target_met": bool(tab["hit"][i].sum() / n_pos >= target_recall - 1e-12)}


def paired_fw_change(tab_a: dict, tab_b: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """False windows/min of b minus a on the same clips, each model at its own operating threshold, with a 95%
    interval from a paired clip bootstrap (classes resampled separately; the threshold is re-chosen on every draw,
    so the jumpiness of the threshold grid is part of the interval)."""
    ids = [c for c in tab_a["clip_ids"] if c in set(tab_b["clip_ids"])]
    ia = {c: k for k, c in enumerate(tab_a["clip_ids"])}
    ib = {c: k for k, c in enumerate(tab_b["clip_ids"])}
    ka, kb = np.array([ia[c] for c in ids], dtype=int), np.array([ib[c] for c in ids], dtype=int)
    def sub(t: dict, k: np.ndarray) -> dict:
        return {**{x: t[x][:, k] for x in ("hit", "early", "nwin", "cov")}, "pos": t["pos"][k], "dur": t["dur"][k]}

    a, b = sub(tab_a, ka), sub(tab_b, kb)

    def diff(w):
        i, fa = _op_pick(a, w)
        j, fb = _op_pick(b, w)
        return fb[j] - fa[i]

    n = len(ids)
    change = diff(np.ones(n))
    rng = np.random.default_rng(seed)
    P, N = np.flatnonzero(a["pos"]), np.flatnonzero(~a["pos"])
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        w = (np.bincount(rng.choice(P, len(P)), minlength=n) + np.bincount(rng.choice(N, len(N)), minlength=n))
        diffs[k] = diff(w.astype(float))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"change": float(change), "ci95": [float(lo), float(hi)], "n_boot": n_boot, "n_clips": n}


def evaluate(run: Path, perception: Path, root: Path, cfg: dict, seeds: tuple[int, ...] = (0, 1, 2),
             folds: int = 5, workers: int = 0, heldout: Path | None = None, best_oof: dict | None = None,
             n_boot: int = 1000, log=print) -> dict:
    from ..datasets.nexar import load_nexar
    from ..mining.experimental import EXP_FEATURES
    from ..mining.learned import select_names

    t0 = time.time()
    recs = load_training_recs(run, heldout)
    n_exp = add_experimental_features(recs, perception, cfg, workers)
    log(f"{len(recs)} clips; experimental cues {sorted(EXP_FEATURES) or 'none'} on {n_exp} clips "
        f"({time.time() - t0:.0f} s)")
    clips = {c.clip_id: c for c in load_nexar(root, "train")}
    r = score_names(recs, cfg, clips, select_names("markers"), seeds, folds, log)
    if best_oof is not None:
        r["paired"] = paired_auc_gain(recs, best_oof, r["_oof"], n_boot)
        r["paired_fw"] = paired_fw_change(_op_table(recs, best_oof, cfg, clips), r["_op_table"], n_boot)
    return {**r, "experimental": sorted(EXP_FEATURES), "seconds": round(time.time() - t0, 1)}


def score_names(recs: list[dict], cfg: dict, clips: dict, names: list[str], seeds: tuple[int, ...] = (0, 1, 2),
                folds: int = 5, log=print) -> dict:
    """Train/score the learned Stage 1 on `names` with CV over several fold/seed draws (the referee's measurement)."""
    from ..mining.learned import cross_validate

    t0 = time.time()
    aucs, total = [], None
    for s in seeds:
        oof = cross_validate(recs, cfg, False, folds, seed=s, names=names)
        aucs.append(step_auc(recs, oof))
        total = oof if total is None else {k: total[k] + oof[k] for k in total}
        log(f"  seed {s}: step AUC {aucs[-1]:.4f} ({time.time() - t0:.0f} s)")
    avg = {k: v / len(seeds) for k, v in total.items()}  # seed-averaged: less noisy guardrails, paired bootstraps
    table = _op_table(recs, avg, cfg, clips)
    op = operating_point(recs, avg, cfg, clips, table=table)
    return {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
            "aucs": aucs, **op, "within_clip_auc": within_clip_auc(recs, avg), "n_features": len(names),
            "n_clips": len(recs), "seconds": round(time.time() - t0, 1), "_oof": avg, "_op_table": table}


def decide(best: dict | None, new: dict, min_gain: float = 0.002, fw_slack: float = 0.15,
           within_slack: float = 0.01, paired: dict | None = None, paired_fw: dict | None = None) -> tuple[str, str]:
    """KEEP or DISCARD with the reason. The first result is the baseline and is always kept. `paired` is
    paired_auc_gain(best, new): when given, a KEEP also needs its 95% interval to lie above zero. `paired_fw` is
    paired_fw_change(best, new): when given, false windows veto only a rise that is both above the slack and real
    (95% interval above zero) - a single operating point on a coarse threshold grid moves by more than the slack."""
    if best is None:
        return "KEEP", "baseline"
    noise = max(min_gain, 2 * max(best.get("auc_std", 0.0), new.get("auc_std", 0.0)))
    gain = new["auc_mean"] - best["auc_mean"]
    if not new.get("target_met", True):
        return "DISCARD", "recall target 0.9 not reached at any threshold"
    if gain <= noise:
        return "DISCARD", f"AUC gain {gain:+.4f} within noise ({noise:.4f})"
    if paired is not None and not paired["ci95"][0] > 0:
        return "DISCARD", (f"AUC gain {gain:+.4f} beats fold noise but not clip resampling: paired gain "
                           f"{paired['gain']:+.4f}, 95% CI [{paired['ci95'][0]:+.4f}, {paired['ci95'][1]:+.4f}]")
    if paired_fw is not None:
        if paired_fw["change"] > fw_slack and paired_fw["ci95"][0] > 0:
            return "DISCARD", (f"false windows/min rose {paired_fw['change']:+.2f}, paired 95% CI "
                               f"[{paired_fw['ci95'][0]:+.2f}, {paired_fw['ci95'][1]:+.2f}]")
    elif new["fw_per_min"] > best["fw_per_min"] + fw_slack:
        return "DISCARD", f"false windows/min rose {best['fw_per_min']:.2f} -> {new['fw_per_min']:.2f}"
    if new["within_clip_auc"] < best["within_clip_auc"] - within_slack:
        return "DISCARD", (f"within-clip AUC fell {best['within_clip_auc']:.3f} -> {new['within_clip_auc']:.3f} "
                           "(gain likely from clip-level shortcuts)")
    ci = (f"; paired 95% CI [{paired['ci95'][0]:+.4f}, {paired['ci95'][1]:+.4f}]" if paired is not None
          else "; no paired check")
    if paired_fw is not None:
        ci += f"; fw/min change {paired_fw['change']:+.2f} [{paired_fw['ci95'][0]:+.2f}, {paired_fw['ci95'][1]:+.2f}]"
    return "KEEP", (f"AUC {gain:+.4f} > noise {noise:.4f}{ci}; fw/min {new['fw_per_min']:.2f}; "
                    f"within {new['within_clip_auc']:.3f}")


def run_tests(repo: Path) -> tuple[bool, str]:
    """The fast guard suite; a failing experimental cue must not be kept."""
    import sys

    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "tests/test_mining.py", "tests/test_scene.py",
           "tests/test_learned.py", "tests/test_autoresearch.py"]
    p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    return p.returncode == 0, (p.stdout + p.stderr).strip().splitlines()[-1] if (p.stdout + p.stderr).strip() else ""


def git_commit(repo: Path) -> str:
    p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True)
    return p.stdout.strip() or "nogit"


def record(state: Path, commit: str, result: dict | None, verdict: str, reason: str, desc: str) -> None:
    """Append one row to <state>/results.tsv and, on KEEP, update <state>/best.json (state is git-ignored)."""
    state.mkdir(parents=True, exist_ok=True)
    tsv = state / "results.tsv"
    if not tsv.exists():
        tsv.write_text("commit\tauc_mean\tauc_std\tfw_per_min\trecall\twithin_clip\tstatus\treason\tdescription\n")
    r = result or {}
    row = [commit, f"{r.get('auc_mean', 0):.4f}", f"{r.get('auc_std', 0):.4f}", f"{r.get('fw_per_min', 0):.2f}",
           f"{r.get('recall', 0):.2f}", f"{r.get('within_clip_auc', 0):.3f}", verdict.lower(), reason,
           desc.replace("\t", " ")]
    with tsv.open("a", encoding="utf-8") as fh:
        fh.write("\t".join(row) + "\n")
    if verdict == "KEEP" and result is not None:
        (state / "best.json").write_text(json.dumps({**public(result), "commit": commit, "description": desc},
                                                    indent=2, default=float))
        if "_oof" in result:  # the next experiment is bootstrapped against these predictions
            save_oof(state / "best_oof.npz", result["_oof"])


# ----------------------------------------------------------------------------------------------- catalog sweep

def _catalog_for_clip(args: tuple[str, str, dict, list[str]]) -> tuple[str, np.ndarray]:
    """Worker: every catalog cue for every step of one clip -> array (steps x cues)."""
    from ..mining.cue_catalog import CUES
    from ..mining.runner import load_log
    from ..mining.scorer import iter_steps

    clip_id, path, cfg, names = args
    log = load_log(path)
    rows = [[float(CUES[n].fn(fr, prev, log.fps, log.width, log.height)) for n in names]
            for _, fr, prev in iter_steps(log, cfg)]
    return clip_id, np.asarray(rows, dtype=np.float32).reshape(len(rows), len(names))


def catalog_version() -> str:
    import hashlib

    from ..mining import cue_catalog, signals

    src = Path(cue_catalog.__file__).read_bytes() + Path(signals.__file__).read_bytes()
    return hashlib.sha1(src).hexdigest()[:12]


def build_cue_cache(recs: list[dict], perception: Path, cfg: dict, state: Path, workers: int = 0,
                    log=print) -> tuple[list[str], dict[str, np.ndarray]]:
    """Compute all catalog cues once (one pass over the perception logs) and cache them under <state>."""
    import pickle

    from ..mining.cue_catalog import CUES

    names = list(CUES)
    cache = state / f"cue_cache_{catalog_version()}.pkl"
    if cache.exists():
        names_c, arrays = pickle.loads(cache.read_bytes())
        if names_c == names and set(arrays) >= {r["clip_id"] for r in recs}:
            log(f"cue cache: {cache.name} ({len(arrays)} clips)")
            return names, arrays
    perception = perception_dir(perception)
    jobs = [(r["clip_id"], str(perception / f"{r['clip_id']}.json.gz"), cfg, names) for r in recs]
    missing = [j[1] for j in jobs if not Path(j[1]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} perception caches missing, e.g. {missing[0]}")
    t0, arrays = time.time(), {}
    if workers == 1:
        it = map(_catalog_for_clip, jobs)
    else:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(workers or None)
        it = pool.imap_unordered(_catalog_for_clip, jobs, chunksize=4)
    for n, (cid, arr) in enumerate(it, 1):
        arrays[cid] = arr
        if n % 100 == 0 or n == len(jobs):
            log(f"  cues computed for {n}/{len(jobs)} clips ({time.time() - t0:.0f} s)")
    if workers != 1:
        pool.close()
        pool.join()
    state.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps((names, arrays)))
    return names, arrays


def merge_cues(recs: list[dict], names: list[str], arrays: dict[str, np.ndarray]) -> None:
    for r in recs:
        arr = arrays[r["clip_id"]]
        if len(arr) != len(r["features"]):
            raise ValueError(f"{r['clip_id']}: {len(arr)} cue steps vs {len(r['features'])} stored steps")
        for f, row in zip(r["features"], arr, strict=True):
            f.update({n: float(v) for n, v in zip(names, row, strict=True)})


def write_kept(kept: list[str], path: Path | None = None) -> Path:
    """Set `KEPT = [...]` in mining/experimental.py (the survivors of the sweep)."""
    import re

    from ..mining import experimental

    path = path or Path(experimental.__file__)
    src = path.read_text(encoding="utf-8")
    new, n = re.subn(r"^KEPT: list\[str\] = .*$", f"KEPT: list[str] = {kept!r}", src, count=1, flags=re.M)
    if n != 1:
        raise ValueError(f"no `KEPT: list[str] = ...` line in {path}")
    path.write_text(new, encoding="utf-8")
    return path


def sweep(run: Path, perception: Path, root: Path, cfg: dict, state: Path, only: list[str] | None = None,
          seeds: tuple[int, ...] = (0, 1, 2), folds: int = 5, workers: int = 0, heldout: Path | None = None,
          repo: Path | None = None, n_boot: int = 1000, hard_negatives: bool = False, log=print) -> dict:
    """The PowerShell Karpathy loop: greedy forward selection over the cue catalog with the fixed referee.

    Baseline = the recommended model's inputs (drop-markers set, no experimental cues). Each round adds ONE catalog
    cue to the kept set, scores it, and keeps it only on a KEEP verdict (same rules as autoresearch-eval). Every
    round is logged to <state>/results.tsv. `hard_negatives` adds a last round: the kept cues retrained with
    hard-negative mining (learned._fit_hard), judged by the same referee against the best so far."""
    from ..datasets.nexar import load_nexar
    from ..mining.cue_catalog import CUES
    from ..mining.learned import select_names
    from ..mining.scorer import FEATURES, LEARNED_ONLY

    recs = load_training_recs(run, heldout)
    names, arrays = build_cue_cache(recs, perception, cfg, state, workers, log)
    merge_cues(recs, names, arrays)
    FEATURES.update({n: CUES[n].spec for n in names})  # z-score floors/directions for the catalog cues
    LEARNED_ONLY.update(names)                          # never part of the hand-weighted rule score
    clips = {c.clip_id: c for c in load_nexar(root, "train")}
    base = [n for n in select_names("markers") if not n.startswith("z.")]
    commit = git_commit(repo) if repo else "nogit"
    candidates = [n for n in names if not only or n in only]

    log("round 0: baseline (recommended model, no experimental cues)")
    best = baseline = score_names(recs, cfg, clips, base, seeds, folds, log)
    record(state, commit, best, "KEEP", "sweep baseline", "sweep baseline")
    kept, rounds, hn_kept = [], [], False
    hn_cfg = copy.deepcopy(cfg)
    hn_cfg.setdefault("stage1", {})["hard_negatives"] = {"enabled": True}
    plan = [(c, cfg) for c in candidates] + ([(HARD_NEG, hn_cfg)] if hard_negatives else [])
    for i, (cue, c_cfg) in enumerate(plan, 1):
        log(f"round {i}/{len(plan)}: + {cue}  (kept so far: {kept or 'none'})")
        r = score_names(recs, c_cfg, clips, base + kept + ([] if cue == HARD_NEG else [cue]), seeds, folds, log)
        paired = paired_auc_gain(recs, best["_oof"], r["_oof"], n_boot)
        pfw = paired_fw_change(best["_op_table"], r["_op_table"], n_boot)
        verdict, reason = decide(best, r, paired=paired, paired_fw=pfw)
        record(state, commit, r, verdict, reason, f"sweep: add {cue}")
        rounds.append({"cue": cue, "verdict": verdict, "reason": reason, "auc_mean": r["auc_mean"],
                       "auc_std": r["auc_std"], "fw_per_min": r["fw_per_min"], "within_clip_auc": r["within_clip_auc"],
                       "paired_gain": paired["gain"], "paired_ci95": paired["ci95"],
                       "fw_change": pfw["change"], "fw_change_ci95": pfw["ci95"]})
        log(f"  -> {verdict}: {reason}")
        if verdict == "KEEP":
            best = r
            if cue == HARD_NEG:
                hn_kept = True
            else:
                kept.append(cue)
    out = {"kept": kept, "hard_negatives": hn_kept, "baseline": public(baseline), "best": public(best), "rounds": rounds,
           "catalog_version": catalog_version(), "n_boot": n_boot}
    (state / "sweep_result.json").write_text(json.dumps(out, indent=2, default=float))
    return out
