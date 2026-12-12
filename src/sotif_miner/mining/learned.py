"""Learned Stage 1 scorer: gradient boosting over the stored per-step features.

Hand-set thresholds over ~25 weak signals cannot find a good operating point (the combined score
is too coarse). This model learns the combination from labelled clips (Nexar near-miss times).

Inputs per 0.5 s step
  * each feature's signed robust z-score vs. the clip's own previous 10 s (same baseline as the rule
    scorer, but unclipped), plus its raw value
  * temporal context: z-scores at step offsets. Offline mining (recorded video) may look ahead:
    offsets -4,-2,0,+2,+4 (+-2 s). `causal=True` uses only -4,-2,0 (real-time anticipation).

Labels
  * positive clips: 1 for t in [alert - pre_s, event + post_s]; steps just before/after that band are
    ambiguous and excluded; the rest of the clip is ordinary driving -> 0
  * negative clips: all steps after warm-up -> 0

Evaluation is grouped by clip (GroupKFold): no clip is ever both trained on and scored.

Hard negatives (`stage1.hard_negatives`, off by default): a second pass that repeats the ordinary-driving steps the
model scores highest (its false alarms) so the booster studies them more. Which steps are "hard" is decided only from
predictions on the training clips themselves (inner cross-validation inside every outer fold), so the clips being
scored never influence their own training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..schemas import SignalSample
from .scorer import FEATURES, score_features

NAMES = list(FEATURES)
RAW_EXTRA = ["rarity"]
# Feature list before the interaction cues were added: models saved without `names` were trained on it.
# Clip markers among the model's inputs: within-clip AUC ~0.5 in the confound check (journal #10) — they mark
# the kind of clip, not the moment. (c.active_tracks and o.glare are stored but never were model inputs.)
# `train-stage1 --drop markers` removes them.
CLIP_MARKERS = ["x.n_corridor", "o.active_tracks", "o.saturation", "l.present"]


def select_names(drop: str) -> list[str]:
    """NAMES minus a comma list of features; an entry ending in '*' is a prefix, 'markers' = CLIP_MARKERS."""
    out = list(NAMES)
    for item in (x.strip() for x in drop.split(",") if x.strip()):
        if item == "markers":
            gone = set(CLIP_MARKERS)
        elif item.endswith("*"):
            gone = {n for n in out if n.startswith(item[:-1])}
        else:
            gone = {item}
        unknown = gone - set(NAMES)
        if unknown:
            raise ValueError(f"unknown feature(s): {sorted(unknown)}")
        out = [n for n in out if n not in gone]
    return out


LEGACY_NAMES = [n for n in NAMES if not (n[:2] in ("l.", "x.", "z.") or n in ("e.speed", "e.decel", "e.pitch_dir"))]


@dataclass
class Stage1Model:
    model: object
    offsets: list[int]
    causal: bool
    threshold: float
    n_features: int
    cv_report: dict | None = None
    names: list[str] | None = None  # feature list it was trained on; None = LEGACY_NAMES (older models)
    raw: bool = True  # False: z-scores only (no absolute levels); older models used raw values too

    def predict_steps(self, feats: list[dict], cfg: dict) -> np.ndarray:
        X = design_matrix(feats, cfg, self.offsets, self.names or LEGACY_NAMES, self.raw)
        return self.model.predict_proba(X)[:, 1] if len(X) else np.zeros(0)


def zscores(feats: list[dict], cfg: dict, names: list[str] | None = None) -> np.ndarray:
    """Signed robust z per feature vs. the previous `baseline_s` (NaN during warm-up).

    Step k is compared with the window X[k-gap-base_n : k-gap] (shorter near the clip start): z = dir * (x - median)
    / max(1.4826 * MAD, floor). Vectorised over the full-length windows; identical to the step-by-step loop."""
    from numpy.lib.stride_tricks import sliding_window_view

    m = cfg["mining"]
    step_s = m["step_s"]
    base_n = max(2, int(round(m.get("baseline_s", 10.0) / step_s)))
    warm_n = int(round(m.get("warmup_s", 2.0) / step_s))
    gap = max(0, int(round(m.get("baseline_gap_s", 0.5) / step_s)))
    names = names or NAMES
    X = np.array([[f.get(n, 0.0) for n in names] for f in feats], dtype=float).reshape(len(feats), len(names))
    Z = np.full_like(X, np.nan)
    n = len(X)
    floors = np.array([FEATURES[x][2] for x in names], dtype=float)
    dirs = np.array([FEATURES[x][1] for x in names], dtype=float)
    full = gap + base_n  # first step whose reference window has its full length
    for k in range(warm_n, min(n, full)):  # short windows near the clip start
        ref = X[max(0, k - gap - base_n):max(0, k - gap)]
        if len(ref) < 2:
            continue
        med = np.median(ref, axis=0)
        mad = np.median(np.abs(ref - med), axis=0) * 1.4826
        Z[k] = dirs * (X[k] - med) / np.maximum(mad, floors)
    if n > full:
        ks = np.arange(max(full, warm_n), n)
        win = sliding_window_view(X[: n - gap], base_n, axis=0)[ks - full]  # (steps, features, base_n)
        med = np.median(win, axis=-1)
        mad = np.median(np.abs(win - med[..., None]), axis=-1) * 1.4826
        Z[ks] = dirs * (X[ks] - med) / np.maximum(mad, floors)
    return np.clip(Z, -20, 20)


def design_matrix(feats: list[dict], cfg: dict, offsets: list[int], names: list[str] | None = None,
                  raw_levels: bool = True) -> np.ndarray:
    """Z-scores (vs. the clip's own recent baseline) at each step offset, plus — unless `raw_levels` is
    False — the raw feature values. Raw levels let the model use clip-level differences (busy traffic,
    glare) as a prior; z-scores only carry change within the clip."""
    if not feats:
        return np.zeros((0, 0))
    names = names or NAMES
    Z = zscores(feats, cfg, names)
    raw = np.array([[f.get(n, 0.0) for n in names + RAW_EXTRA] for f in feats], dtype=float)
    n = len(Z)
    blocks = []
    for off in offsets:
        sh = np.full_like(Z, np.nan)
        if off >= 0:
            sh[: n - off] = Z[off:] if off else Z
        else:
            sh[-off:] = Z[: n + off]
        blocks.append(sh)
    return np.hstack(blocks + [raw]) if raw_levels else np.hstack(blocks)


def step_labels(feats: list[dict], positive: bool, event_s: float | None, alert_s: float | None,
                pre_s: float = 1.5, post_s: float = 0.5, warmup_s: float = 2.0, margin_s: float = 2.5) -> np.ndarray:
    """1 = event band, 0 = ordinary driving, -1 = excluded (warm-up or ambiguous margin).

    The warm-up always wins, also over the event band: inside it the z-scores are missing, so the model cannot be
    trained or judged there. (Until journal #27 the band won; on 5 s clips, whose events start ~3 s in, warm-up
    steps then appeared only as positives and the 5 s models learned "start of clip = event".)"""
    t = np.array([f["t"] for f in feats])
    y = np.zeros(len(t), dtype=int)
    if positive and event_s is not None:
        al = alert_s if alert_s is not None else event_s
        lo, hi = al - pre_s, event_s + post_s
        y[(t >= lo - margin_s) & (t < lo)] = -1
        y[(t > hi) & (t <= hi + margin_s)] = -1
        y[(t >= lo) & (t <= hi)] = 1
    y[t < warmup_s - 1e-9] = -1
    return y


def _new_model(seed: int = 0, cfg: dict | None = None):
    """The Stage-1 booster. `stage1.gbm` picks it: "hgb" (scikit-learn, CPU; the original model) or "xgboost"
    (`stage1.device`: "cuda" for the GPU, or "cpu"). Both use the same capacity: 300 trees, learning rate 0.05,
    31 leaves, L2 1.0, a minimum leaf size of ~40 rows (min_child_weight 10 = 40 x the maximum log-loss hessian)."""
    s1 = (cfg or {}).get("stage1", {}) or {}
    if s1.get("gbm", "hgb") == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_leaves=31, max_depth=0, grow_policy="lossguide",
                             tree_method="hist", min_child_weight=10.0, reg_lambda=1.0, random_state=seed,
                             device=s1.get("device", "cuda"), n_jobs=s1.get("n_jobs", 0) or None,
                             eval_metric="logloss")
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=seed)


def _balanced_fit(model, X: np.ndarray, y: np.ndarray):
    """Balance classes by repeating minority-class rows. Same effect as class_weight='balanced'
    / sample weights, which take a ~60x slower code path in scikit-learn 1.9's histogram GBM."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(pos) and len(neg):
        small, big = (pos, neg) if len(pos) < len(neg) else (neg, pos)
        reps = max(1, int(round(len(big) / len(small))))
        idx = np.concatenate([big, np.tile(small, reps)])
        X, y = X[idx], y[idx]
    try:
        return model.fit(X, y)
    except Exception as e:  # noqa: BLE001 - XGBoost without a usable CUDA device: fall back to its CPU path
        if getattr(model, "device", None) in ("cuda", "gpu") and "xgboost" in type(model).__module__:
            import warnings

            warnings.warn(f"XGBoost could not use the GPU ({e}); training on the CPU instead", stacklevel=2)
            model.set_params(device="cpu")
            return model.fit(X, y)
        raise


def _hard_cfg(cfg: dict) -> dict | None:
    hn = ((cfg or {}).get("stage1", {}) or {}).get("hard_negatives") or None
    if not hn or not hn.get("enabled", True):
        return None
    return {"frac": float(hn.get("frac", 0.05)), "reps": int(hn.get("reps", 3)), "inner_folds": int(hn.get("inner_folds", 3))}


def _hard_rows(scores: np.ndarray, y: np.ndarray, frac: float) -> np.ndarray:
    """Indices of the label-0 rows with the top `frac` scores (the model's false alarms on ordinary driving)."""
    neg = np.flatnonzero(y == 0)
    k = int(round(frac * len(neg)))
    if k <= 0:
        return np.zeros(0, dtype=int)
    return neg[np.argsort(-scores[neg], kind="mergesort")[:k]]


def _fit_hard(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: dict, seed: int, hn: dict):
    """Train once, find the hard negatives with an inner clip-grouped CV over (X, y), then retrain with those rows
    repeated `reps` extra times. Uses only the rows it is given."""
    uniq = np.unique(groups)
    inner = np.empty(len(y))
    fold_of = {g: i % hn["inner_folds"] for i, g in enumerate(np.random.default_rng(seed + 17).permutation(uniq))}
    gf = np.array([fold_of[g] for g in groups])
    for f in range(hn["inner_folds"]):
        tr, te = gf != f, gf == f
        if len(np.unique(y[tr])) < 2 or not te.any():
            inner[te] = 0.0
            continue
        inner[te] = _balanced_fit(_new_model(seed, cfg), X[tr], y[tr]).predict_proba(X[te])[:, 1]
    hard = _hard_rows(inner, y, hn["frac"])
    idx = np.concatenate([np.arange(len(y)), np.tile(hard, hn["reps"])])
    return _balanced_fit(_new_model(seed, cfg), X[idx], y[idx])


def rec_key(rec: dict) -> str:
    """A record's identity in out-of-fold results: `key` when records from several runs are pooled (the same
    clip can appear as a full clip and as cuts), else its clip id."""
    return rec.get("key") or rec["clip_id"]


def _rows(X: np.ndarray, y: np.ndarray, rec: dict) -> tuple[np.ndarray, np.ndarray]:
    """The labelled rows of one record, repeated `reps` times (length balancing, see `length_reps`)."""
    keep = y >= 0
    X, y = X[keep], y[keep]
    reps = int(rec.get("reps", 1) or 1)
    if reps > 1:
        X, y = np.tile(X, (reps, 1)), np.tile(y, reps)
    return X, y


def length_reps(recs: list[dict]) -> dict[float, int]:
    """Repeat counts that give every clip length (a cut's `crop_len`; 0 = full clip) about the same number of
    labelled training rows. Without it a 40 s clip contributes ~76 rows and a 5 s cut ~6, so a model trained on
    a mix of lengths barely sees the short ones. Sets `reps` on each record and returns {length: reps}."""
    rows: dict[float, int] = {}
    for r in recs:
        n = int((step_labels(r.get("features") or [], bool(r.get("positive")), r.get("event_s"),
                             r.get("alert_s")) >= 0).sum()) if r.get("features") else 0
        L = float(r.get("crop_len") or 0)
        rows[L] = rows.get(L, 0) + n
    top = max(rows.values(), default=0)
    reps = {L: max(1, int(round(top / n))) if n else 1 for L, n in rows.items()}
    for r in recs:
        r["reps"] = reps[float(r.get("crop_len") or 0)]
    return reps


def build_dataset(recs: list[dict], cfg: dict, offsets: list[int], names: list[str] | None = None,
                  raw_levels: bool = True):
    Xs, ys, groups = [], [], []
    for gi, r in enumerate(recs):
        feats = r.get("features") or []
        if not feats:
            continue
        X = design_matrix(feats, cfg, offsets, names, raw_levels)
        y = step_labels(feats, bool(r.get("positive")), r.get("event_s"), r.get("alert_s"))
        X, y = _rows(X, y, r)
        Xs.append(X)
        ys.append(y)
        groups.append(np.full(len(y), gi))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(groups)


def offsets_for(causal: bool) -> list[int]:
    return [-4, -2, 0] if causal else [-4, -2, 0, 2, 4]


def cross_validate(recs: list[dict], cfg: dict, causal: bool = False, folds: int = 5, seed: int = 0,
                   names: list[str] | None = None, raw_levels: bool = True) -> dict[str, np.ndarray]:
    """Out-of-fold step probabilities per record (`rec_key`; every clip scored by a model that never saw it).
    Folds are assigned per clip (positives and negatives interleaved), so grouping is by clip."""
    offsets = offsets_for(causal)
    recs = [r for r in recs if r.get("features")]
    clip_idx = np.arange(len(recs))
    # Folds are assigned per group: a record's `group` (the source clip, when one clip appears as a full clip and
    # as cuts) or else the record itself, so no clip is in training and test of the same fold. With one record per
    # group this is exactly the original per-record assignment.
    gid: dict[str, int] = {}
    g_of = np.array([gid.setdefault(r.get("group") or rec_key(r), len(gid)) for r in recs])
    g_pos = np.zeros(len(gid), dtype=int)
    for i, r in enumerate(recs):
        g_pos[g_of[i]] |= 1 if r.get("positive") else 0
    g_idx = np.arange(len(gid))
    # interleave positives/negatives so every fold has both
    pos_idx, neg_idx = g_idx[g_pos == 1], g_idx[g_pos == 0]
    if seed:  # a different fold assignment per seed (seed 0 = the original, deterministic one)
        rng = np.random.default_rng(seed)
        pos_idx, neg_idx = rng.permutation(pos_idx), rng.permutation(neg_idx)
    order = np.concatenate([pos_idx, neg_idx])
    g_fold = np.empty(len(gid), dtype=int)
    g_fold[order] = np.arange(len(order)) % folds
    fold_of = g_fold[g_of]
    # Each clip's design matrix and labels do not depend on the fold: build them once, reuse in every fold.
    mats = [design_matrix(r["features"], cfg, offsets, names, raw_levels) for r in recs]
    labels = [step_labels(r["features"], bool(r.get("positive")), r.get("event_s"), r.get("alert_s")) for r in recs]
    oof: dict[str, np.ndarray] = {}
    hn = _hard_cfg(cfg)
    for f in range(folds):
        train = [i for i in clip_idx if fold_of[i] != f]
        parts = [_rows(mats[i], labels[i], recs[i]) for i in train]
        X = np.vstack([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        if len(np.unique(y)) < 2:
            raise ValueError("training fold has a single class; need positive and negative clips")
        if hn:
            g = np.concatenate([np.full(len(p[1]), i) for i, p in zip(train, parts, strict=True)])
            m = _fit_hard(X, y, g, cfg, seed, hn)
        else:
            m = _balanced_fit(_new_model(seed, cfg), X, y)
        for i in clip_idx[fold_of == f]:
            oof[rec_key(recs[i])] = m.predict_proba(mats[i])[:, 1]
    return oof


def fit(recs: list[dict], cfg: dict, causal: bool = False, threshold: float = 0.5, seed: int = 0,
        names: list[str] | None = None, raw_levels: bool = True) -> Stage1Model:
    offsets = offsets_for(causal)
    names = list(names or NAMES)
    X, y, g = build_dataset(recs, cfg, offsets, names, raw_levels)
    hn = _hard_cfg(cfg)
    model = _fit_hard(X, y, g, cfg, seed, hn) if hn else _balanced_fit(_new_model(seed, cfg), X, y)
    return Stage1Model(model, offsets, causal, threshold, X.shape[1], names=names,
                       raw=raw_levels)


def learned_samples(feats: list[dict], probs: np.ndarray, cfg: dict) -> list[SignalSample]:
    """Rule-based per-signal scores (for explanation) with the learned probability as `combined`.

    Steps inside the warm-up get 0: training never labels them (`step_labels` -> -1), their z-scores are all
    missing, so the model's output there is undefined. Without this, a model can open a window at the start of
    every clip (journal #26: the 5 s models flagged 100% of clips at every threshold)."""
    samples = score_features(feats, cfg)
    warm = cfg["mining"].get("warmup_s", 2.0)
    for s, p in zip(samples, probs, strict=False):
        s.combined = float(p) if s.t >= warm - 1e-9 else 0.0
    return samples
