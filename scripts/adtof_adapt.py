#!/usr/bin/env python3
"""Fit and score the per-track adaptation (blinky_scoring.adtof_adapt) on the complete human reviews.

The training corpus is 30 s clips, so the methods are scored the way they run there: each complete
edm/ track is cut into consecutive 30 s clips, and every clip is decided alone (its own grid, gate,
pattern, prototypes and z-scores). Leave-one-track-out: the teacher that decides a track's clips was
fitted on the other tracks' clips only.

Methods (snares): stock (ADTOF as is), V2 (adtof_refine, automatic in the training labels since
2026-12-01), teacher, and combined (V2 where the clip passes the gate, the teacher elsewhere). Kicks:
stock and teacher. Scores are snare and kick F (+-50 ms) pooled over each track's clips (matches and
counts summed), then averaged over tracks. Only complete reviews are ground truth (owner,
2026-12-02): unreviewed tracks' labels play no part here.

    python scripts/adtof_adapt.py [--edm edm] [--cache DIR] [--fit]   # --fit: write the model fitted on all

Needs numpy and ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from blinky_scoring import adtof_adapt as A  # noqa: E402
from blinky_scoring import adtof_refine as R  # noqa: E402
import drum_review_diff as D  # noqa: E402

CLIP_S = 30.0
METHODS = ("stock", "v2", "teacher", "combined", "teacher_nostem", "combined_nostem")
assert D.SR == A.SR


def reviews(edm: Path) -> list[tuple[str, dict[str, np.ndarray]]]:
    out = []
    for f in sorted((edm / "drums_human").glob("*.drums.json")):
        doc = json.loads(f.read_text())
        if doc.get("complete") is True:
            out.append((f.name[: -len(".drums.json")], {c: D.times(doc, c) for c in ("kick", "snare")}))
    return out


def clips(edm: Path, stem: str, human: dict[str, np.ndarray], cache: Path) -> list[dict]:
    """The track's consecutive 30 s clips: each its segment (None: no grid) and its human labels."""
    cf = cache / f"{stem}.clips.v{A.ADAPT_VERSION}.pkl"
    if cf.exists():
        return pickle.loads(cf.read_bytes())
    act = np.load(edm / "drums_adtof_act" / f"{stem}.npz")["act"]
    y = D.decode(edm / f"{stem}.mp3")
    sd = json.loads((edm / "drums_adtof_stem" / f"{stem}.kick_weighted.json").read_text())
    stem_all = {c: D.times(sd, c) for c in ("kick", "snare", "hihat")}
    out, o = [], 0.0
    while o + CLIP_S <= len(act) / R.FPS + 1e-6:
        a = act[int(round(o * R.FPS)):int(round((o + CLIP_S) * R.FPS))]
        yy = y[int(o * A.SR):int((o + CLIP_S) * A.SR)]

        def cut(x: np.ndarray, o: float = o) -> np.ndarray:
            return x[(x >= o) & (x < o + CLIP_S)] - o

        try:
            seg = A.segment(a, yy, {c: cut(v) for c, v in stem_all.items()})
        except ValueError:
            seg = None  # too few kicks and snares for a grid: ADTOF's labels stand
        out.append({"track": stem, "o": o, "seg": seg, "act": a, "human": {c: cut(v) for c, v in human.items()}})
        o += CLIP_S
    cf.write_bytes(pickle.dumps(out))
    return out


def counts(ref: np.ndarray, est: np.ndarray) -> list[int]:
    return [R.match(ref, est), len(est), len(ref)]


def f_of(c: list[int]) -> float:
    m, n, h = c
    p, r = m / max(1, n), m / max(1, h)
    return 2 * p * r / (p + r) if p + r else 0.0


def decide(c: dict, model: dict) -> dict[str, dict[str, np.ndarray]]:
    seg, st = c["seg"], R.stock(c["act"])
    stock = {"kick": st[A.K], "snare": st[A.S]}
    if seg is None:
        return {m: stock for m in METHODS}
    v2 = {"kick": st[A.K], "snare": np.asarray(seg["refine"]["labels"]["snare"], float)}
    te = A.teacher(seg, model)
    comb = {"kick": st[A.K], "snare": v2["snare"] if seg["refine"]["gated"] else te["snare"]}
    nost = A.teacher({**seg, "has_stem": False}, model)
    comb_ns = {"kick": st[A.K], "snare": v2["snare"] if seg["refine"]["gated"] else nost["snare"]}
    return {"stock": stock, "v2": v2, "teacher": te, "combined": comb, "teacher_nostem": nost,
            "combined_nostem": comb_ns}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edm", type=Path, default=ROOT / "edm")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/adtof_adapt_cache"))
    ap.add_argument("--fit", action="store_true", help=f"write the model fitted on every complete review ({A.MODEL_PATH.name})")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    revs = reviews(a.edm)
    allc = {s: clips(a.edm, s, h, a.cache) for s, h in revs}
    keys = [(m, c) for m in METHODS for c in ("kick", "snare")]
    rows, pooled = [], {k: [0, 0, 0] for k in keys}
    for s, _ in revs:
        train = [c for t, cs in allc.items() if t != s for c in cs if c["seg"] is not None]
        model = A.train([c["seg"] for c in train], [c["human"] for c in train])
        tot = {k: [0, 0, 0] for k in keys}
        for c in allc[s]:
            d = decide(c, model)
            for m, cls in keys:
                k = counts(c["human"][cls], d[m][cls])
                tot[(m, cls)] = [x + y for x, y in zip(tot[(m, cls)], k)]
                pooled[(m, cls)] = [x + y for x, y in zip(pooled[(m, cls)], k)]
        gated = sum(1 for c in allc[s] if c["seg"] is not None and c["seg"]["refine"]["gated"])
        rows.append({"track": s, "clips": len(allc[s]), "gated": gated,
                     **{f"{m}_{cls}": round(f_of(v), 3) for (m, cls), v in tot.items()}})
    hdr = " ".join(f"{m[:10]:>10}" for m in METHODS)
    print(f"{'snare F':26} clips gated | {hdr} | kick F stock / teacher")
    for r in rows:
        print(f"{r['track']:26} {r['clips']:5d} {r['gated']:5d} | " + " ".join(f"{r[m + '_snare']:10.3f}" for m in METHODS)
              + f" | {r['stock_kick']:.3f} / {r['teacher_kick']:.3f}")
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("track", "clips", "gated")}
    print(f"{'mean over tracks':38} | " + " ".join(f"{mean[m + '_snare']:10.3f}" for m in METHODS)
          + f" | {mean['stock_kick']:.3f} / {mean['teacher_kick']:.3f}")
    print(f"{'pooled over clips':38} | " + " ".join(f"{f_of(pooled[(m, 'snare')]):10.3f}" for m in METHODS)
          + f" | {f_of(pooled[('stock', 'kick')]):.3f} / {f_of(pooled[('teacher', 'kick')]):.3f}")
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "mean": mean}, indent=1))
    if a.fit:
        train = [c for cs in allc.values() for c in cs if c["seg"] is not None]
        model = A.train([c["seg"] for c in train], [c["human"] for c in train])
        model["fitted"] = {"on": [s for s, _ in revs], "clips": len(train), "clip_s": CLIP_S,
                           "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "loto_mean": {k: round(v, 4) for k, v in mean.items()}}
        A.MODEL_PATH.write_text(json.dumps(model, indent=1) + "\n")
        print(f"wrote {A.MODEL_PATH} (fitted on {len(revs)} complete reviews, {len(train)} clips)")


if __name__ == "__main__":
    main()
