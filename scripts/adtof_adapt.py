#!/usr/bin/env python3
"""Fit and score the per-track adaptation (blinky_scoring.adtof_adapt) on the complete human reviews.

The new training songs are whole songs, so each complete edm/ track is decided whole (its own grid,
gate, pattern, prototypes and z-scores). Leave-one-track-out: the teacher that decides a track was
fitted on the other tracks only.

Methods (snares): stock (ADTOF as is), V2 (adtof_refine), teacher, and combined (V2 where the track
passes the gate, the teacher elsewhere). Kicks: stock and teacher. label() uses combined snares and the
teacher's kicks. Scores are snare and kick F (+-50 ms), averaged over tracks and pooled over their hits.
Only complete reviews are ground truth (owner, 2026-12-02): unreviewed tracks' labels play no part here.

    python scripts/adtof_adapt.py [--edm edm] [--cache DIR] [--fit]   # --fit: write the model fitted on all

Needs numpy and ffmpeg.
"""

from __future__ import annotations

import argparse
import hashlib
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

METHODS = ("stock", "v2", "teacher", "combined", "teacher_nostem", "combined_nostem")
assert D.SR == A.SR


MIN_REVIEWS = 3  # leave-one-track-out needs more than one track to fit on


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reviews(edm: Path) -> list[tuple[str, dict[str, np.ndarray]]]:
    """The complete human reviews, each checked against its track's mp3 (as drum_scoring does: a
    replaced recording would otherwise train and score against another recording's hits)."""
    out = []
    for f in sorted((edm / "drums_human").glob("*.drums.json")):
        doc = json.loads(f.read_text())
        if doc.get("complete") is not True:
            continue
        stem = f.name[: -len(".drums.json")]
        if doc.get("track") != stem:
            raise SystemExit(f"{f}: track is {doc.get('track')!r}, not {stem!r}")
        if doc.get("audio_sha256") != sha256(edm / f"{stem}.mp3"):
            raise SystemExit(f"{f}: audio_sha256 isn't {stem}.mp3's: the labels are for another recording")
        out.append((stem, {c: D.times(doc, c) for c in ("kick", "snare")}))
    if len(out) < MIN_REVIEWS:
        raise SystemExit(f"{len(out)} complete review(s) under {edm / 'drums_human'}: need at least {MIN_REVIEWS}")
    return out


def song(edm: Path, stem: str, human: dict[str, np.ndarray], cache: Path) -> dict:
    """The track's segment (None: no grid), activations and human labels."""
    act_path, mp3 = edm / "drums_adtof_act" / f"{stem}.npz", edm / f"{stem}.mp3"
    stem_path = edm / "drums_adtof_stem" / f"{stem}.kick_weighted.json"  # a missing file raises below
    # The cache key: every input's bytes and the method's code, so nothing stale is reused.
    key = hashlib.sha256(b"|".join([act_path.read_bytes(), mp3.read_bytes(), stem_path.read_bytes(),
                                    Path(A.__file__).read_bytes(), Path(R.__file__).read_bytes()])).hexdigest()[:16]
    cf = cache / f"{stem}.{key}.pkl"
    if cf.exists():
        seg = pickle.loads(cf.read_bytes())
        return {"track": stem, "seg": seg, "act": np.load(act_path)["act"], "human": human}
    act = np.load(act_path)["act"]
    sd = json.loads(stem_path.read_text())
    try:
        seg = A.segment(act, D.decode(mp3), {c: D.times(sd, c) for c in ("kick", "snare", "hihat")})
    except ValueError:
        seg = None  # too few kicks and snares for a grid: ADTOF's labels stand
    cf.write_bytes(pickle.dumps(seg))
    return {"track": stem, "seg": seg, "act": act, "human": human}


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
    nost = A.teacher(A.without_stem(seg), model)
    comb_ns = {"kick": st[A.K], "snare": v2["snare"] if seg["refine"]["gated"] else nost["snare"]}
    return {"stock": stock, "v2": v2, "teacher": te, "combined": comb, "teacher_nostem": nost,
            "combined_nostem": comb_ns}


def loto(songs: dict[str, dict], train_fn):
    """(track, its teacher): each fitted on every other track, never its own."""
    for s in songs:
        train = [c for t, c in songs.items() if t != s and c["seg"] is not None]
        assert all(c["track"] != s for c in train)
        yield s, train_fn([c["seg"] for c in train], [c["human"] for c in train])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edm", type=Path, default=ROOT / "edm")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/adtof_adapt_cache"))
    ap.add_argument("--fit", action="store_true", help=f"write the model fitted on every complete review ({A.MODEL_PATH.name})")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    revs = reviews(a.edm)
    songs = {s: song(a.edm, s, h, a.cache) for s, h in revs}
    keys = [(m, c) for m in METHODS for c in ("kick", "snare")]
    rows, pooled = [], {k: [0, 0, 0] for k in keys}
    for s, model in loto(songs, A.train):
        c = songs[s]
        d, tot = decide(c, model), {}
        for m, cls in keys:
            tot[(m, cls)] = counts(c["human"][cls], d[m][cls])
            pooled[(m, cls)] = [x + y for x, y in zip(pooled[(m, cls)], tot[(m, cls)])]
        rows.append({"track": s, "gated": bool(c["seg"] is not None and c["seg"]["refine"]["gated"]),
                     **{f"{m}_{cls}": round(f_of(v), 3) for (m, cls), v in tot.items()}})
    hdr = " ".join(f"{m[:10]:>10}" for m in METHODS)
    print(f"{'snare F':26} gated | {hdr} | kick F stock / teacher")
    for r in rows:
        print(f"{r['track']:26} {'yes' if r['gated'] else 'no':>5} | " + " ".join(f"{r[m + '_snare']:10.3f}" for m in METHODS)
              + f" | {r['stock_kick']:.3f} / {r['teacher_kick']:.3f}")
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("track", "gated")}
    print(f"{'mean over tracks':32} | " + " ".join(f"{mean[m + '_snare']:10.3f}" for m in METHODS)
          + f" | {mean['stock_kick']:.3f} / {mean['teacher_kick']:.3f}")
    print(f"{'pooled over hits':32} | " + " ".join(f"{f_of(pooled[(m, 'snare')]):10.3f}" for m in METHODS)
          + f" | {f_of(pooled[('stock', 'kick')]):.3f} / {f_of(pooled[('teacher', 'kick')]):.3f}")
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "mean": mean}, indent=1))
    if a.fit:
        train = [c for c in songs.values() if c["seg"] is not None]
        model = A.train([c["seg"] for c in train], [c["human"] for c in train])
        model["fitted"] = {"on": [s for s, _ in revs], "songs": len(train),
                           "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "loto_mean": {k: round(v, 4) for k, v in mean.items()}}
        A.MODEL_PATH.write_text(json.dumps(model, indent=1) + "\n")
        print(f"wrote {A.MODEL_PATH} (fitted on {len(revs)} complete reviews, {len(train)} with a grid)")


if __name__ == "__main__":
    main()
