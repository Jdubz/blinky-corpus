"""ADTOF's kick and snare decisions adapted to each track, taught by the owner's reviews.

Every fixed rule (V1-V7, docs/DRUM_LABEL_FINDINGS.md) failed on some later review: each track has
its own failure mode and its own snare sound. This learns the decision instead, anchored as the
literature says adaptation must be (blinky-firmware docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md):

1. Candidates: ADTOF's kick, snare and hi-hat peaks at half its thresholds, merged within 30 ms, so
   a snare ADTOF called a hat, or missed narrowly, can come back.
2. Features, each relative to the segment (a whole song): ADTOF's five
   activations and their rank, the drum-stem run's picks, co-fire with ADTOF's stock picks, the kick
   and snare slot shares on the segment's grid (also relative to its strongest slot), attack and
   sound as within-segment z-scores, the hit's spectrum against the segment's kick, snare and hat
   prototypes, and V1's and V2's verdicts (adtof_refine).
   No feature is constant within a segment: with a dozen training tracks it only names the track.
3. The teacher: a logistic model per class, fitted on complete human reviews (edm/drums_human/).
   The frozen model is adtof_adapt_model.json (scripts/adtof_adapt.py fits and scores it).

numpy only. Audio is mono float at SR (22050 Hz).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import adtof_refine as R

ADAPT_VERSION = 2  # bump when the features or the decision change
SR = 22050
K, S, H = 0, 1, 3  # kick, snare, hihat in R.CLASSES
CAND_SCALE = 0.5
MERGE_FR = 3
CO_S = 0.030
NB = 12
SEG_S = 0.060
CRACK_HZ = (1500.0, 5000.0)
MODEL_PATH = Path(__file__).with_name("adtof_adapt_model.json")
VARIANTS = ("with_stem", "no_stem")  # the model for clips with a drum stem, and without one
FEATURES = (
    "aK aS aT aH aC pK pS pH rankK rankS aS-aH aK-aS stemK stemS stemH coK coS coH kShare sShare "
    "phaseErr attackZ promZ crackZ lowZ relCrack dK dS dH dS-dK dS-dH sShare*aS kShare*aK stemS*aS "
    "coK*aS sRel kRel sRel*aS v2 v1 v2*stemS"
).split()


STEM_COLS = [FEATURES.index(f) for f in ("stemK", "stemS", "stemH", "stemS*aS", "v2*stemS")]


# --- the sound of a hit ---------------------------------------------------------------------------


def hit_sound(y: np.ndarray, t: float) -> tuple[float, float, float, float]:
    """(attack dB, prominence dB, 1.5-5 kHz share, < 150 Hz share) of the 60 ms from t; the same
    measures as scripts/drum_review_diff.py's sound(). Zeros where the audio ends."""
    n0, n1 = int(t * SR), int((t + 0.060) * SR)
    seg, pre = y[n0:n1], y[max(0, n0 - int(0.030 * SR)):n0]
    ctx = y[max(0, n0 - SR):n0 + SR]
    if len(seg) < 512:
        return 0.0, 0.0, 0.0, 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-9
    rms_pre = float(np.sqrt(np.mean(pre ** 2))) + 1e-9 if len(pre) else 1e-9
    win = int(0.060 * SR)
    levels = [np.sqrt(np.mean(ctx[k:k + win] ** 2)) for k in range(0, max(1, len(ctx) - win), win // 2)]
    tot = spec.sum() + 1e-12
    return (20 * np.log10(rms / rms_pre), 20 * np.log10(rms / (float(np.median(levels)) + 1e-9)),
            float(spec[(f >= CRACK_HZ[0]) & (f < CRACK_HZ[1])].sum() / tot), float(spec[f < 150].sum() / tot))


def hit_shape(y: np.ndarray, t: float) -> np.ndarray:
    """The 60 ms from t as NB log-band energies, mean removed (its spectral shape)."""
    n0 = int(t * SR)
    seg = y[n0:n0 + int(SEG_S * SR)]
    if len(seg) < 512:
        return np.zeros(NB)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    edges = np.geomspace(40, 11000, NB + 1)
    e = np.log10(np.array([spec[(f >= a) & (f < b)].sum() for a, b in zip(edges[:-1], edges[1:])]) + 1e-10)
    return e - e.mean()


# --- one segment's candidates and features --------------------------------------------------------


def near(arr: np.ndarray, t: np.ndarray, tol: float) -> np.ndarray:
    """For each t, whether arr (sorted) has a value within tol."""
    arr, t = np.asarray(arr, float), np.asarray(t, float)
    if not len(arr):
        return np.zeros(len(t), bool)
    i = np.clip(np.searchsorted(arr, t), 1, max(1, len(arr) - 1))
    lo = abs(arr[np.minimum(i - 1, len(arr) - 1)] - t)
    hi = abs(arr[np.minimum(i, len(arr) - 1)] - t)
    return np.minimum(lo, hi) <= tol


def candidates(proc: np.ndarray) -> np.ndarray:
    """Candidate frames: kick, snare and hat peaks at CAND_SCALE of ADTOF's thresholds, merged."""
    cand = sorted(set(R.pick(proc[:, K], CAND_SCALE * R.THR[K])) | set(R.pick(proc[:, S], CAND_SCALE * R.THR[S]))
                  | set(R.pick(proc[:, H], CAND_SCALE * R.THR[H])))
    strength = proc[:, [K, S, H]].max(1)
    merged: list[int] = []
    group: list[int] = []
    for i in cand:
        if group and i - group[0] > MERGE_FR:  # a group spans at most MERGE_FR frames (not chained)
            merged.append(max(group, key=lambda j: strength[j]))
            group = []
        group.append(i)
    if group:
        merged.append(max(group, key=lambda j: strength[j]))
    return np.array(merged, int)


def segment(act: np.ndarray, y: np.ndarray, stem_picks: dict[str, np.ndarray] | None) -> dict[str, Any]:
    """Everything the decision reads for one segment: act (frames x 5, 100 fps), its mono audio at SR
    from the same start, and the drum-stem run's picks (s; None: no stem). Raises if ADTOF found too
    few kicks and snares for a grid (the caller keeps ADTOF's labels then)."""
    act = R.check_act(act)
    n = len(act)
    proc = np.stack([R.proc_curve(act[:, c]) for c in range(5)], 1)
    st = R.stock(act)
    grid = R.track_grid(st[K], st[S], n / R.FPS)  # ValueError: no grid
    fr = candidates(proc)
    t = fr / R.FPS
    win = np.stack([act[np.clip(fr + d, 0, n - 1)] for d in range(-2, 3)]).max(0)
    pwin = np.stack([proc[np.clip(fr + d, 0, n - 1)] for d in range(-2, 3)]).max(0)
    snd = np.array([hit_sound(y, x) for x in t], float).reshape(-1, 4)
    shp = np.stack([hit_shape(y, x) for x in t]) if len(t) else np.zeros((0, NB))
    sp = stem_picks or {}
    ref = R.refine(act, grid=grid)
    v1, _ = R.hard_rule(st[S], st[K], grid["origin_s"], grid["beat_s"] / 4)
    return {"t": t, "act": win, "proc": pwin, "snd": snd, "shp": shp, "st": st, "grid": grid, "refine": ref,
            "has_stem": stem_picks is not None,
            "stem_k": near(sp.get("kick", []), t, R.TOL), "stem_s": near(sp.get("snare", []), t, R.TOL),
            "stem_h": near(sp.get("hihat", []), t, R.TOL),
            "v2": near(ref["labels"]["snare"], t, CO_S).astype(float), "v1": near(v1, t, CO_S).astype(float)}


def zt(x: np.ndarray) -> np.ndarray:
    """Within-segment z-score (median and MAD)."""
    x = np.asarray(x, float)
    if not len(x):
        return x
    med = np.median(x)
    return np.clip((x - med) / (1.4826 * np.median(abs(x - med)) + 1e-9), -6, 6)


def rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)) / max(1, len(x) - 1)


def slot_share_at(times: np.ndarray, hits: np.ndarray, kicks: np.ndarray, grid: dict) -> np.ndarray:
    """The local (+-16 bars) share of bars with one of `hits` in each time's 16th slot."""
    step, origin = grid["beat_s"] / 4, grid["origin_s"]
    share, _, bars, occ = R.slot_shares(np.asarray(hits, float), np.asarray(kicks, float), origin, step)
    sl, bar = R.slot_of(times, origin, step)
    local = R.local_shares(set(bar.tolist()), bars, occ, share)
    return np.array([local[int(b)][int(s)] for s, b in zip(sl, bar)], float)


def stock_anchors(tr: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The prototypes' hits: ADTOF picks the drum-stem run confirms (a kick without a snare, a snare
    in a common slot, a hat without either)."""
    t, st = tr["t"], tr["st"]
    sk, ss, sh = near(st[K], t, CO_S), near(st[S], t, CO_S), near(st[H], t, CO_S)
    s_sh = slot_share_at(t, st[S], st[K], tr["grid"])
    if not tr["has_stem"]:  # no stem to confirm with: ADTOF's picks alone
        return sk & ~ss, ss & (s_sh >= 0.5), sh & ~sk & ~ss
    return sk & tr["stem_k"] & ~ss, ss & tr["stem_s"] & (s_sh >= 0.5), sh & ~sk & ~ss


def without_stem(tr: dict) -> dict:
    """The segment as a clip without a drum stem sees it: no stem picks at all (fitting and scoring the
    stem-free model on exactly what label() gives it when stem_act is None)."""
    none = np.zeros(len(tr["t"]), bool)
    return {**tr, "has_stem": False, "stem_k": none, "stem_s": none, "stem_h": none}


def design(tr: dict) -> np.ndarray:
    """The feature matrix (candidates x FEATURES) for one segment."""
    t, a, p, snd, shp, st, g = tr["t"], tr["act"], tr["proc"], tr["snd"], tr["shp"], tr["st"], tr["grid"]
    anchors = stock_anchors(tr)
    k_sh = slot_share_at(t, st[K], st[K], g)
    s_sh = slot_share_at(t, st[S], st[K], g)
    step = g["beat_s"] / 4
    ph = (t - g["origin_s"]) / step
    phase_err = abs(ph - np.round(ph)) * step * 1000
    protos = [np.median(shp[m], 0) if m.sum() >= 4 else np.median(shp, 0) for m in anchors]
    dist = np.stack([np.linalg.norm(shp - pr, axis=1) for pr in protos], 1)
    crack, low = snd[:, 2], snd[:, 3]
    smed = np.median(crack[anchors[1]]) if anchors[1].sum() >= 4 else np.median(crack)
    co_k = near(st[K], t, CO_S)
    s_rel, k_rel = s_sh / (s_sh.max() + 1e-9), k_sh / (k_sh.max() + 1e-9)
    cols = [
        a[:, K], a[:, S], a[:, 2], a[:, H], a[:, 4], p[:, K], p[:, S], p[:, H],
        rank(a[:, K]), rank(a[:, S]), a[:, S] - a[:, H], a[:, K] - a[:, S],
        tr["stem_k"], tr["stem_s"], tr["stem_h"], co_k, near(st[S], t, CO_S), near(st[H], t, CO_S),
        k_sh, s_sh, np.minimum(phase_err, 40) / 40,
        zt(snd[:, 0]), zt(snd[:, 1]), zt(crack), zt(low), np.log((crack + 1e-4) / (smed + 1e-4)),
        dist[:, 0], dist[:, 1], dist[:, 2], dist[:, 1] - dist[:, 0], dist[:, 1] - dist[:, 2],
        s_sh * a[:, S], k_sh * a[:, K], tr["stem_s"] * a[:, S], co_k * a[:, S],
        s_rel, k_rel, s_rel * a[:, S], tr["v2"], tr["v1"], tr["v2"] * tr["stem_s"],
    ]
    X = np.stack([np.asarray(c, float) for c in cols], 1) if len(t) else np.zeros((0, len(FEATURES)))
    assert X.shape[1] == len(FEATURES)
    if not tr["has_stem"]:
        X[:, STEM_COLS] = 0.0  # no drum stem: the stem-free model, which never saw these
    return X


# --- the teacher ----------------------------------------------------------------------------------


def fit(X: np.ndarray, y: np.ndarray, l2: float = 3.0, iters: int = 30) -> dict[str, list[float]]:
    """L2 logistic regression (Newton), classes balanced."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    pos = max(1.0, float(y.sum()))
    cw = np.where(y > 0, len(y) / (2 * pos), len(y) / (2 * max(1.0, len(y) - pos)))
    reg = l2 * np.eye(len(w))
    reg[-1, -1] = 0
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (cw * (pr - y)) + reg @ w
        Hs = (Z * (cw * pr * (1 - pr))[:, None]).T @ Z + reg
        w -= np.linalg.solve(Hs, g)
    return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}


def predict(m: dict, X: np.ndarray) -> np.ndarray:
    w, mu, sd = np.array(m["w"]), np.array(m["mu"]), np.array(m["sd"])
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    return 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))


def targets(tr: dict, human: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return near(human["kick"], tr["t"], R.TOL).astype(float), near(human["snare"], tr["t"], R.TOL).astype(float)


def train(segs: list[dict], humans: list[dict[str, np.ndarray]], l2: float = 3.0) -> dict[str, Any]:
    """Both variants: with the drum stem's features, and with them zeroed (clips without a stem)."""
    tk, ts = zip(*(targets(s, h) for s, h in zip(segs, humans)))
    yk, ys = np.concatenate(tk), np.concatenate(ts)
    out: dict[str, Any] = {"version": ADAPT_VERSION, "features": list(FEATURES), "l2": l2}
    for v in VARIANTS:
        X = np.vstack([design(s if v == "with_stem" else without_stem(s)) for s in segs])
        out[v] = {"kick": fit(X, yk, l2), "snare": fit(X, ys, l2)}
    return out


# --- the decision ---------------------------------------------------------------------------------

THR_KEEP = 0.5  # keeping one of ADTOF's own picks
THR_ADD = 0.9  # adding a hit ADTOF didn't pick


def teacher(tr: dict, model: dict, with_p: bool = False) -> dict[str, Any]:
    """The teacher's kicks and snares (s) for a segment (the stem-free model when it has no stem);
    with_p: also each kept hit's probability, as (times, p)."""
    X = design(tr)
    m = model["with_stem" if tr["has_stem"] else "no_stem"]
    out: dict[str, Any] = {}
    for cls, c in (("kick", K), ("snare", S)):
        p = predict(m[cls], X)
        own = near(tr["st"][c], tr["t"], CO_S)
        keep = np.where(own, p > THR_KEEP, p > THR_ADD)
        out[cls] = (tr["t"][keep], p[keep]) if with_p else tr["t"][keep]
    return out


def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    m = json.loads(path.read_text())
    if m.get("version") != ADAPT_VERSION or m.get("features") != list(FEATURES):
        raise ValueError(f"{path}: a model for adapt version {m.get('version')} with other features; "
                         "refit it (scripts/adtof_adapt.py --fit)")
    return m


# --- training labels ------------------------------------------------------------------------------


def label(act: np.ndarray, y: np.ndarray, stem_act: np.ndarray | None = None,
          model: dict | None = None) -> dict:
    """Training labels for one whole song: the method that scores highest on the complete reviews
    (scripts/adtof_adapt.py; docs/DRUM_LABEL_FINDINGS.md, "Whole songs, eighteen reviews"): kicks by the
    teacher; snares by V2 where the song passes the gate, else by the teacher; hats as ADTOF picks them.
    A song with no grid keeps ADTOF's labels. y: the song's mono audio at SR. Returns
    adtof_refine.refine()'s record with the teacher's changes (rule "teacher", with p) and the flags of
    the final hits."""
    model = model or load_model()
    out = R.refine(act)
    out["adapt_version"] = ADAPT_VERSION
    out["rule"] = "kicks by the teacher; snares by V2 where gated, the teacher elsewhere"
    out["method"] = "v2" if out["gated"] else ("stock" if out["grid"] is None else "teacher")
    if out["grid"] is None:
        return R._stem_flags(out, stem_act)
    stem_picks = None
    if stem_act is not None:
        sp = R.stock(stem_act)
        stem_picks = {"kick": sp[K], "snare": sp[S], "hihat": sp[H]}
    decided = teacher(segment(act, y, stem_picks), model, with_p=True)
    before = {"kick": np.asarray(out["labels"]["kick"], float), "snare": np.asarray(out["v0_snare"], float)}
    for cls in ("kick", "snare") if out["method"] == "teacher" else ("kick",):
        hits, p = decided[cls]
        gone, new = R.pair(before[cls], hits)
        p_of = dict(zip(np.round(hits, 4).tolist(), p.tolist()))
        out["changes"] += [{"time": round(float(t), 4), "type": cls, "change": "removed", "rule": "teacher"}
                           for t in before[cls][gone]]
        out["changes"] += [{"time": round(float(t), 4), "type": cls, "change": "added", "rule": "teacher",
                            "p": round(float(p_of[round(float(t), 4)]), 4)} for t in hits[new]]
        kept = np.sort(hits)
        out["labels"][cls] = kept
        out["flags"] = [f for f in out["flags"] if f["type"] != cls or R.near_any(kept, f["time"], 0.011)]
        if cls == "snare":
            out["changed_share"] = round(R.changed(before[cls], hits), 4)
    out["changes"].sort(key=lambda c: c["time"])
    return R._stem_flags(out, stem_act)
