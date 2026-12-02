#!/usr/bin/env python3
"""Per-track adaptation of ADTOF's kick and snare labels, taught by the owner's reviews (prototype).

Every fixed rule so far (V1-V7, docs/DRUM_LABEL_FINDINGS.md) failed on some later review: each track
has its own failure mode and its own snare sound. This learns the decision instead, anchored as the
literature says adaptation must be (blinky-firmware docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md):

1. Candidates: ADTOF's kick, snare and hi-hat peaks at half its thresholds, merged within 30 ms, so a
   snare ADTOF called a hat, or missed narrowly, can come back.
2. Features, each relative to the track: ADTOF's five activations there, their rank in the track, the
   drum-stem run's picks, co-fire with ADTOF's stock picks, the kick and snare pattern (slot shares on
   the track's grid), the attack, and the hit's spectrum against the track's own kick, snare and hat
   prototypes.
3. The teacher: a logistic model per class (kick, snare) fitted on the other complete reviews.
4. Per-track adaptation: the pattern and the prototypes are re-read from the teacher's own answers on
   the track (round 2), so the snare pattern comes from hits judged snares, not from ADTOF's doubles.

Scored leave-one-track-out over every complete human file: the held-out track's labels never touch the
model that labels it (round 2 too: training tracks' round-2 features come from models fitted without
them).

    python scripts/adtof_adapt.py [--edm edm] [--cache DIR]

Needs numpy and ffmpeg (decodes the mixes once; features cached in --cache).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from blinky_scoring import adtof_refine as R  # noqa: E402
import drum_review_diff as D  # noqa: E402

K, S, H = 0, 1, 3  # kick, snare, hihat in R.CLASSES
CAND_SCALE = 0.5  # candidates: peaks at this fraction of ADTOF's thresholds
MERGE_FR = 3  # candidate peaks within this many frames are one candidate
CO_S = 0.030  # co-fire window
NB = 12  # spectral shape bands
SEG_S = 0.060


def load_hits(path: Path, cls: str) -> np.ndarray:
    if not path.exists():
        return np.zeros(0)
    return D.times(json.loads(path.read_text()), cls)


def near(arr: np.ndarray, t: np.ndarray, tol: float) -> np.ndarray:
    """For each t, whether arr has a value within tol."""
    if not len(arr):
        return np.zeros(len(t), bool)
    i = np.clip(np.searchsorted(arr, t), 1, len(arr) - 1)
    return np.minimum(abs(arr[i - 1] - t), abs(arr[i] - t)) <= tol


def shape(y: np.ndarray, t: float) -> np.ndarray:
    n0 = int(t * D.SR)
    seg = y[n0:n0 + int(SEG_S * D.SR)]
    if len(seg) < 512:
        return np.zeros(NB)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / D.SR)
    edges = np.geomspace(40, 11000, NB + 1)
    e = np.array([spec[(f >= a) & (f < b)].sum() for a, b in zip(edges[:-1], edges[1:])])
    e = np.log10(e + 1e-10)
    return e - e.mean()


def slot_share_at(times: np.ndarray, hits: np.ndarray, kicks: np.ndarray, grid: dict) -> np.ndarray:
    """The local (+-16 bars) share of bars that have one of `hits` in each time's 16th slot."""
    step = grid["beat_s"] / 4
    origin = grid["origin_s"]
    share, _, bars, occ = R.slot_shares(np.asarray(hits, float), np.asarray(kicks, float), origin, step)
    sl, bar = R.slot_of(times, origin, step)
    local = R.local_shares(set(bar.tolist()), bars, occ, share)
    return np.array([local[int(b)][int(s)] for s, b in zip(sl, bar)])


def track_features(edm: Path, stem: str, cache: Path) -> dict:
    cf = cache / f"{stem}.npz"
    act = R.check_act(np.load(edm / "drums_adtof_act" / f"{stem}.npz")["act"])
    n = len(act)
    proc = np.stack([R.proc_curve(act[:, c]) for c in range(5)], 1)
    st = R.stock(act)
    cand = sorted(set(R.pick(proc[:, K], CAND_SCALE * R.THR[K])) | set(R.pick(proc[:, S], CAND_SCALE * R.THR[S]))
                  | set(R.pick(proc[:, H], CAND_SCALE * R.THR[H])))
    merged, group = [], []
    strength = proc[:, [K, S, H]].max(1)
    for i in cand:
        if group and i - group[-1] > MERGE_FR:
            merged.append(max(group, key=lambda j: strength[j]))
            group = []
        group.append(i)
    if group:
        merged.append(max(group, key=lambda j: strength[j]))
    fr = np.array(merged, int)
    t = fr / R.FPS
    if cf.exists():
        z = np.load(cf)
        snd, shp = z["snd"], z["shp"]
        assert len(snd) == len(t), f"{cf}: stale cache"
    else:
        y = D.decode(edm / f"{stem}.mp3")
        snd = np.array([[v for v in (D.sound(y, x) or {"a": 0, "p": 0, "c": 0, "l": 0}).values()] for x in t], float)
        shp = np.stack([shape(y, x) for x in t])
        np.savez_compressed(cf, snd=snd, shp=shp)
    win = np.stack([act[np.clip(fr + d, 0, n - 1)] for d in range(-2, 3)]).max(0)  # (N, 5)
    pwin = np.stack([proc[np.clip(fr + d, 0, n - 1)] for d in range(-2, 3)]).max(0)
    stem_doc = edm / "drums_adtof_stem" / f"{stem}.kick_weighted.json"
    stem_k, stem_s, stem_h = (load_hits(stem_doc, c) for c in ("kick", "snare", "hihat"))
    grid = R.track_grid(st[K], st[S], n / R.FPS)
    ref = R.refine(act)
    v1, _ = R.hard_rule(st[S], st[K], grid["origin_s"], grid["beat_s"] / 4)
    return {"v2": near(np.asarray(ref["labels"]["snare"], float), t, CO_S).astype(float),
            "v1": near(np.asarray(v1, float), t, CO_S).astype(float),"stem": stem, "t": t, "act": win, "proc": pwin, "snd": snd, "shp": shp, "st": st, "grid": grid,
            "stem_k": near(stem_k, t, R.TOL), "stem_s": near(stem_s, t, R.TOL), "stem_h": near(stem_h, t, R.TOL)}


def zt(x: np.ndarray) -> np.ndarray:
    """Within-track z-score (median and MAD, robust to the track's mix of hit types)."""
    x = np.asarray(x, float)
    med = np.median(x)
    return np.clip((x - med) / (1.4826 * np.median(abs(x - med)) + 1e-9), -6, 6)


def rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)) / max(1, len(x) - 1)


def design(tr: dict, kick_hits: np.ndarray, snare_hits: np.ndarray, anchors: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """The feature matrix for a track, given the kick and snare hits its pattern is read from and the
    candidate masks its kick, snare and hat prototypes are built from."""
    t, a, p, snd, shp = tr["t"], tr["act"], tr["proc"], tr["snd"], tr["shp"]
    st, g = tr["st"], tr["grid"]
    k_sh = slot_share_at(t, kick_hits, kick_hits, g)
    s_sh = slot_share_at(t, snare_hits, kick_hits, g)
    step = g["beat_s"] / 4
    ph = (t - g["origin_s"]) / step
    phase_err = abs(ph - np.round(ph)) * step * 1000
    protos = []
    for m in anchors:
        protos.append(np.median(shp[m], 0) if m.sum() >= 4 else np.median(shp, 0))
    dist = np.stack([np.linalg.norm(shp - pr, axis=1) for pr in protos], 1)
    crack, low = snd[:, 2], snd[:, 3]
    smed = np.median(crack[anchors[1]]) if anchors[1].sum() >= 4 else np.median(crack)
    cols = [
        a[:, K], a[:, S], a[:, 2], a[:, H], a[:, 4], p[:, K], p[:, S], p[:, H],
        rank(a[:, K]), rank(a[:, S]), a[:, S] - a[:, H], a[:, K] - a[:, S],
        tr["stem_k"], tr["stem_s"], tr["stem_h"],
        near(st[K], t, CO_S), near(st[S], t, CO_S), near(st[H], t, CO_S),
        # No feature constant within a track (the grid's fit, say): with a dozen training tracks it only
        # names the track, and an unusual track's value extrapolates the model off a cliff.
        k_sh, s_sh, np.minimum(phase_err, 40) / 40,
        # The sound only relative to the track: every track's snare sounds different (owner, 2026-11-29).
        zt(snd[:, 0]), zt(snd[:, 1]), zt(crack), zt(low), np.log((crack + 1e-4) / (smed + 1e-4)),
        dist[:, 0], dist[:, 1], dist[:, 2], dist[:, 1] - dist[:, 0], dist[:, 1] - dist[:, 2],
        s_sh * a[:, S], k_sh * a[:, K], tr["stem_s"] * a[:, S], near(st[K], t, CO_S) * a[:, S],
        # The pattern relative to the track's own strongest slot (the gate's idea, without a cut), and
        # the label-free rules' verdicts, so the teacher learns where each holds.
        s_sh / (s_sh.max() + 1e-9), k_sh / (k_sh.max() + 1e-9), (s_sh / (s_sh.max() + 1e-9)) * a[:, S],
        tr["v2"], tr["v1"], tr["v2"] * tr["stem_s"],
    ]
    return np.stack([np.asarray(c, float) for c in cols], 1)


def stock_anchors(tr: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Round 1's prototypes: ADTOF hits the drum-stem run confirms (kick without a snare, snare in a
    common slot, hat without a kick or snare)."""
    t, st = tr["t"], tr["st"]
    sk, ss, sh = near(st[K], t, CO_S), near(st[S], t, CO_S), near(st[H], t, CO_S)
    s_sh = slot_share_at(t, st[S], st[K], tr["grid"])
    return sk & tr["stem_k"] & ~ss, ss & tr["stem_s"] & (s_sh >= 0.5), sh & ~sk & ~ss


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    pos = max(1, y.sum())
    cw = np.where(y > 0, len(y) / (2 * pos), len(y) / (2 * max(1, len(y) - pos)))  # balanced classes
    reg = l2 * np.eye(len(w))
    reg[-1, -1] = 0
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (cw * (pr - y)) + reg @ w
        Hs = (Z * (cw * pr * (1 - pr))[:, None]).T @ Z + reg
        w -= np.linalg.solve(Hs, g)
    return w, mu, sd


def predict(m, X: np.ndarray) -> np.ndarray:
    w, mu, sd = m
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    return 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))


def fit_w(X: np.ndarray, y: np.ndarray, sw: np.ndarray, l2: float, iters: int = 25):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    reg = l2 * np.eye(len(w))
    reg[-1, -1] = 0
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (sw * (pr - y)) + reg @ w
        Hs = (Z * (sw * pr * (1 - pr))[:, None]).T @ Z + reg
        w -= np.linalg.solve(Hs, g)
    return w, mu, sd


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def adapt(X: np.ndarray, p_teacher: np.ndarray, conf: float, l2: float, mix: float) -> np.ndarray:
    """Per-track step: a model fitted on this track's own hits the teacher is confident about (its
    pseudo-labels, weighted by confidence), blended with the teacher in the logit (the anchor: the
    teacher's share never goes to 0, so the track can't drift onto its own mistakes)."""
    sure = (p_teacher > conf) | (p_teacher < 1 - conf)
    y = (p_teacher > 0.5).astype(float)
    if sure.sum() < 20 or y[sure].sum() < 8 or (1 - y[sure]).sum() < 8:
        return p_teacher
    sw = np.abs(p_teacher[sure] - 0.5) * 2
    m = fit_w(X[sure], y[sure], sw, l2)
    w, mu, sd = m
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    lt = np.clip(Z @ w, -30, 30)
    return 1 / (1 + np.exp(-(mix * lt + (1 - mix) * logit(p_teacher))))


def labels(tr: dict, human: dict) -> tuple[np.ndarray, np.ndarray]:
    return near(human["kick"], tr["t"], R.TOL).astype(float), near(human["snare"], tr["t"], R.TOL).astype(float)


def round_features(tr: dict, models) -> np.ndarray:
    """Round 2: the pattern and prototypes from round-1 models' answers on this track."""
    X1 = design(tr, tr["st"][K], tr["st"][S], stock_anchors(tr))
    pk, ps = predict(models[0], X1), predict(models[1], X1)
    kick_hits, snare_hits = tr["t"][pk > 0.5], tr["t"][ps > 0.5]
    anchors = (pk > 0.8) & (ps < 0.2), (ps > 0.8), (pk < 0.2) & (ps < 0.2) & near(tr["st"][H], tr["t"], CO_S)
    return design(tr, kick_hits, snare_hits, anchors)


def train(trs: list[dict], humans: list[dict], rnd: int, l2: float):
    Xs, yk, ys = [], [], []
    for i, (tr, hu) in enumerate(zip(trs, humans)):
        if rnd == 1:
            X = design(tr, tr["st"][K], tr["st"][S], stock_anchors(tr))
        else:  # round-1 models fitted without this track
            m1 = train([x for j, x in enumerate(trs) if j != i], [x for j, x in enumerate(humans) if j != i], 1, l2)
            X = round_features(tr, m1)
        k, s = labels(tr, hu)
        Xs.append(X), yk.append(k), ys.append(s)
    X, yk, ys = np.vstack(Xs), np.concatenate(yk), np.concatenate(ys)
    return fit(X, yk, l2), fit(X, ys, l2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edm", type=Path, default=ROOT / "edm")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/adtof_adapt_cache"))
    ap.add_argument("--l2", type=float, default=3.0)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--conf", type=float, default=0.85)
    ap.add_argument("--l2t", type=float, default=10.0)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--add", type=float, default=0.9)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    complete = []
    for f in sorted((a.edm / "drums_human").glob("*.drums.json")):
        doc = json.loads(f.read_text())
        if doc.get("complete") is True:
            complete.append((f.name[: -len(".drums.json")], {c: D.times(doc, c) for c in ("kick", "snare")}))
    trs = [track_features(a.edm, s, a.cache) for s, _ in complete]
    humans = [h for _, h in complete]
    rows = []
    print(f"{'track':26} {'cov k/s':>9} | {'kick F stock':>12} {'r1':>6} {'r2':>6} | {'snare F stock':>13} {'V2':>6} {'r1':>6} {'r2':>6} {'track':>6} | kick track")
    for i, (tr, hu) in enumerate(zip(trs, humans)):
        others = [x for j, x in enumerate(trs) if j != i]
        ohu = [x for j, x in enumerate(humans) if j != i]
        m1 = train(others, ohu, 1, a.l2)
        m2 = train(others, ohu, 2, a.l2)
        X1 = design(tr, tr["st"][K], tr["st"][S], stock_anchors(tr))
        X2 = round_features(tr, m1)
        out = {"track": tr["stem"]}
        for name, X, m in (("r1", X1, m1), ("r2", X2, m2)):
            out[f"kick_{name}"] = R.prf(hu["kick"], tr["t"][predict(m[0], X) > a.thr])
            out[f"snare_{name}"] = R.prf(hu["snare"], tr["t"][predict(m[1], X) > a.thr])
        pk, ps = predict(m2[0], X2), predict(m2[1], X2)
        pk, ps = adapt(X2, pk, a.conf, a.l2t, a.mix), adapt(X2, ps, a.conf, a.l2t, a.mix)
        # Keeping one of ADTOF's own picks takes p > thr; adding a hit it didn't pick, p > add.
        is_k, is_s = near(tr["st"][K], tr["t"], CO_S), near(tr["st"][S], tr["t"], CO_S)
        out["kick_pt"] = R.prf(hu["kick"], tr["t"][np.where(is_k, pk > a.thr, pk > a.add)])
        out["snare_pt"] = R.prf(hu["snare"], tr["t"][np.where(is_s, ps > a.thr, ps > a.add)])
        out["kick_stock"] = R.prf(hu["kick"], tr["st"][K])
        out["snare_stock"] = R.prf(hu["snare"], tr["st"][S])
        act = R.check_act(np.load(a.edm / "drums_adtof_act" / f"{tr['stem']}.npz")["act"])
        out["snare_v2"] = R.prf(hu["snare"], np.asarray(R.refine(act)["labels"]["snare"], float))
        out["coverage"] = (float(near(tr["t"], hu["kick"], R.TOL).mean()), float(near(tr["t"], hu["snare"], R.TOL).mean()))
        rows.append(out)
        f = lambda k: f"{out[k][2]:.3f}"  # noqa: E731
        print(f"{tr['stem']:26} {out['coverage'][0]:.2f}/{out['coverage'][1]:.2f} | {f('kick_stock'):>12} {f('kick_r1'):>6} "
              f"{f('kick_r2'):>6} | {f('snare_stock'):>13} {f('snare_v2'):>6} {f('snare_r1'):>6} {f('snare_r2'):>6} {f('snare_pt'):>6} | {f('kick_pt')}")
    mean = lambda k: np.mean([r[k][2] for r in rows])  # noqa: E731
    print(f"{'mean':26} {'':9} | {mean('kick_stock'):12.3f} {mean('kick_r1'):6.3f} {mean('kick_r2'):6.3f} | "
          f"{mean('snare_stock'):13.3f} {mean('snare_v2'):6.3f} {mean('snare_r1'):6.3f} {mean('snare_r2'):6.3f} {mean('snare_pt'):6.3f} | {mean('kick_pt'):.3f}")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
