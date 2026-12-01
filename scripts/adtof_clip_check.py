#!/usr/bin/env python3
"""Does the refinement hold on 30 s clips? The training corpus is FMA-medium's 30 s clips, which
training decodes whole (blinky_time ml-training prepare_dataset.py), so refine() sees 15-22 bars there
against 49-120 on an edm/ track.

Cuts each track's stored activations (edm/drums_adtof_act/) into 30 s windows every --stride seconds,
runs blinky_scoring.adtof_refine.refine() on each window alone (its own grid, gate and V2), and compares
it with the full-track run restricted to the window:
- the gate's verdict, the fitted tempo (within 0.5%), and stock picking at the window's edges;
- V2's per-hit decisions: over every snare either run considered in the window (V0 or V2 of either),
  the share where both runs keep it or both drop it (within 10 ms);
- on complete human files, snare F of V0, of the full-track V2 and of the per-window V2, pooled over
  the windows (micro: matches and counts summed).

Slicing activations stands in for running ADTOF on the clip: its recurrent context at a clip's edges
differs, which this can't show.

    python scripts/adtof_clip_check.py [--stride 30] [--out FILE]

Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blinky_scoring import adtof_refine as R  # noqa: E402

EDM = ROOT / "edm"
CLIP_S = 30.0
SAME_HIT = 0.011  # two runs' picks of one hit: the same frame, or one off


def window_rows(stride: float) -> list[dict]:
    rows = []
    for p in sorted((EDM / "drums_adtof_act").glob("*.npz")):
        s = p.stem
        z = np.load(p)
        act = z["act"].astype(np.float32)
        full = R.refine(act)
        h = json.loads((EDM / "drums_human" / f"{s}.drums.json").read_text())
        hs = np.array(sorted(o["time"] for o in h["onsets"] if o["type"] == "snare"))

        def inwin(t, o):
            t = np.asarray(t)
            return t[(t >= o) & (t < o + CLIP_S)]
        o = 0.0
        while o + CLIP_S <= len(act) / R.FPS + 1e-6:
            w = R.refine(act[int(round(o * R.FPS)):int(round((o + CLIP_S) * R.FPS))])
            v0w, v2w = w["v0_snare"] + o, w["labels"]["snare"] + o
            v0f, v2f = inwin(full["v0_snare"], o), inwin(full["labels"]["snare"], o)
            cand = np.unique(np.round(np.concatenate([v0w, v2w, v0f, v2f]), 2))
            same = [R.near_any(v2w, t, SAME_HIT) == R.near_any(v2f, t, SAME_HIT) for t in cand]
            row = {"track": s, "start_s": o, "complete": bool(h.get("complete")),
                   "gate_full": full["gated"], "gate_clip": w["gated"], "gate_clip_reason": w["gate"],
                   "bpm_full": full["grid"]["bpm"], "bpm_clip": w["grid"]["bpm"] if w["grid"] else None,
                   "fit_within_12ms_clip": w["grid"]["fit_within_12ms"] if w["grid"] else None,
                   "v0_edge_parity": R.match(v0f, v0w, SAME_HIT) / max(1, len(v0f)),
                   "candidates": len(cand), "decisions_agree": float(np.mean(same)) if same else 1.0}
            if h.get("complete"):
                hw = inwin(hs, o)
                row["human"] = len(hw)
                for k, v in (("v0", v0f), ("v2_full", v2f), ("v2_clip", v2w)):
                    row[k] = [R.match(hw, v), len(v)]
            rows.append(row)
            o += stride
    return rows


def f_score(m: int, n: int, h: int) -> float:
    p, r = m / max(1, n), m / max(1, h)
    return round(2 * p * r / (p + r), 3) if p + r else 0.0


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    tempo_ok = [r for r in rows if r["bpm_clip"] and abs(r["bpm_clip"] / r["bpm_full"] - 1) < 0.005]
    both_on = [r for r in rows if r["gate_full"] and r["gate_clip"]]
    def why(reason: str) -> str:
        for key, name in (("passed", "passed"), ("would flag", "the 30% cap"), ("top snare slot", "top slot < 60%"),
                          ("no grid", "no grid"), ("no snares", "no snares")):
            if key in reason:
                return name
        raise ValueError(f"unknown gate verdict {reason!r}")
    reasons = Counter(why(r["gate_clip_reason"]) for r in rows if r["gate_full"] != r["gate_clip"])
    out = {"clips": n,
           "gate_agrees": sum(r["gate_full"] == r["gate_clip"] for r in rows),
           "gate_full_vs_clip": {f"{a}/{b}": sum((r["gate_full"], r["gate_clip"]) == (a, b) for r in rows)
                                 for a in (True, False) for b in (True, False)},
           "gate_flip_reasons": dict(reasons),
           "tempo_within_0.5pct": len(tempo_ok),
           "v0_edge_parity_min": round(min(r["v0_edge_parity"] for r in rows), 3),
           "decisions_agree_pooled": round(sum(r["decisions_agree"] * r["candidates"] for r in rows)
                                           / max(1, sum(r["candidates"] for r in rows)), 3),
           "decisions_agree_when_both_gated": round(sum(r["decisions_agree"] * r["candidates"] for r in both_on)
                                                    / max(1, sum(r["candidates"] for r in both_on)), 3),
           "snare_f": {}}
    comp = [r for r in rows if r["complete"]]
    for t in sorted({r["track"] for r in comp}) + ["all complete"]:
        rs = [r for r in comp if t in ("all complete", r["track"])]
        h = sum(r["human"] for r in rs)
        out["snare_f"][t] = {"clips": len(rs), "gated_clips": sum(r["gate_clip"] for r in rs),
                             **{k: f_score(sum(r[k][0] for r in rs), sum(r[k][1] for r in rs), h)
                                for k in ("v0", "v2_full", "v2_clip")}}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stride", type=float, default=CLIP_S, help="seconds between clip starts (default 30: no overlap)")
    p.add_argument("--out", type=Path, help="write {summary, clips} here; otherwise print the summary")
    a = p.parse_args()
    if not (math.isfinite(a.stride) and a.stride > 0):
        p.error(f"--stride {a.stride}: must be a positive number of seconds")
    rows = window_rows(a.stride)
    res = {"stride_s": a.stride, "summary": summary(rows)}
    if a.out:
        a.out.write_text(json.dumps({**res, "clips": rows}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
