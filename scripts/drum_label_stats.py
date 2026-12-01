#!/usr/bin/env python3
"""The numbers docs/DRUM_LABEL_FINDINGS.md quotes that no other script prints, reproducibly.

- ``parity``: stock re-picking of the stored activations (edm/drums_adtof_act/) against
  edm/drums_adtof/, per track: kicks and snares matched within 10 ms, and the counts.
- ``timing``: kept hits (ADTOF matched to the human file within 50 ms): the median offset per track,
  and the share more than 10 ms and 20 ms away, for complete and for unreviewed human files.
- ``kick_pattern_break``: on each complete track, the kicks refine() flags as kick pattern breaks
  (blinky_scoring.adtof_refine) and how many of them the owner removed.
- ``kick_crack_sweep`` (with --audio): V6's threshold, KICK_CRACK_X, swept over 1.5-8 on the first four
  complete reviews only (the tracks it was fixed on): mean snare F of V0 and of V1 after the
  kick-coincidence test. The arg max is the value adtof_post.py uses.

    python scripts/drum_label_stats.py [--audio] [--out docs/drum_label_stats.json]

Needs numpy; --audio needs ffmpeg (it decodes the first four tracks).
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
import adtof_post as ap  # noqa: E402
from blinky_scoring import adtof_refine as R  # noqa: E402

EDM = ROOT / "edm"
# The tracks every rule up to V5, and V6's threshold, were fixed on (docs/DRUM_LABEL_FINDINGS.md).
FIRST_FOUR = ("edm-trap-electro", "reggaeton-fuego-lento", "dnb-energetic-breakbeat", "techno-machine-drum")
SWEEP = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0)


def times(doc: dict, cls: str) -> np.ndarray:
    return np.array(sorted(float(o["time"]) for o in doc["onsets"] if o["type"] == cls))


def human(stem: str) -> dict:
    return json.loads((EDM / "drums_human" / f"{stem}.drums.json").read_text())


def adtof(stem: str) -> dict:
    return json.loads((EDM / "drums_adtof" / f"{stem}.kick_weighted.json").read_text())


def stems() -> list[str]:
    return sorted(p.stem for p in (EDM / "drums_adtof_act").glob("*.npz"))


def offsets(ref: np.ndarray, est: np.ndarray, tol: float = 0.050) -> np.ndarray:
    """|ref - est| in ms over closest-first one-to-one pairs within tol."""
    cand = sorted((abs(r - e), i, j) for i, r in enumerate(ref) for j, e in enumerate(est) if abs(r - e) <= tol)
    ur, ue, out = set(), set(), []
    for d, i, j in cand:
        if i not in ur and j not in ue:
            ur.add(i)
            ue.add(j)
            out.append(d * 1000)
    return np.array(out)


def parity() -> dict:
    out = {}
    for s in stems():
        v0 = ap.stock(ap.load_act(EDM / "drums_adtof_act" / f"{s}.npz"))
        lab = adtof(s)
        out[s] = {c: {"matched_10ms": R.match(times(lab, c), v0[k], 0.010), "drums_adtof": len(times(lab, c)),
                      "repicked": len(v0[k])} for c, k in (("kick", R.KICK), ("snare", R.SNARE))}
    return out


def timing() -> dict:
    per, pooled = {}, {"complete": [], "unreviewed": []}
    for s in stems():
        h = human(s)
        offs = np.concatenate([offsets(times(h, c), times(adtof(s), c)) for c in ("kick", "snare")])
        kind = "complete" if h.get("complete") else "unreviewed"
        per[s] = {"kind": kind, "kept": len(offs), "median_ms": round(float(np.median(offs)), 2),
                  "over_10ms": int((offs > 10).sum()), "over_20ms": int((offs > 20).sum())}
        pooled[kind].append(offs)
    summary = {}
    for kind, xs in pooled.items():
        x = np.concatenate(xs)
        meds = [v["median_ms"] for v in per.values() if v["kind"] == kind]
        summary[kind] = {"kept": len(x), "over_10ms_share": round(float((x > 10).mean()), 4),
                         "over_20ms": int((x > 20).sum()), "median_ms_range": [min(meds), max(meds)]}
    return {"per_track": per, "summary": summary}


def kick_pattern_break() -> dict:
    out, tot = {}, {"flagged": 0, "removed_by_owner": 0}
    for s in stems():
        h = human(s)
        if not h.get("complete"):
            continue
        r = R.refine(ap.load_act(EDM / "drums_adtof_act" / f"{s}.npz"))
        hk = times(h, "kick")
        flags = [f["time"] for f in r["flags"] if f["flag"] == "kick_pattern_break"]
        wrong = sum(1 for t in flags if not R.near_any(hk, t, R.TOL))
        kicks = r["labels"]["kick"]
        extra = len(kicks) - R.match(hk, kicks)
        out[s] = {"flagged": len(flags), "removed_by_owner": wrong, "owner_removed_kicks": extra}
        tot["flagged"] += len(flags)
        tot["removed_by_owner"] += wrong
    return {"per_track": out, "total": tot}


def kick_crack_sweep() -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    import drum_review_diff as drd
    rows = {}
    for s in FIRST_FOUR:
        y = drd.decode(EDM / f"{s}.mp3")

        def crack(t: float, y=y) -> float | None:
            snd = drd.sound(y, float(t))
            return None if snd is None else snd["crack"]
        tv = ap.track_variants(EDM, s)
        g = json.loads((EDM / "drums_suspect" / f"{s}.json").read_text())["grid"]
        hs = times(human(s), "snare")
        v0, k, v1 = tv["s"]["v0"], tv["kick"], tv["s"]["v1"]
        cache = {round(float(t), 4): crack(t) for t in np.concatenate([v0, k])}
        rows[s] = (v0, k, v1, hs, lambda t, c=cache: c[round(float(t), 4)], g)
    out = []
    for x in SWEEP:
        ap.KICK_CRACK_X = x
        f0, f1 = [], []
        for s, (v0, k, v1, hs, crack, g) in rows.items():
            f0.append(R.prf(hs, v0[~ap.kick_doubles(v0, k, crack)])[2])
            f1.append(R.prf(hs, v1[~ap.kick_doubles(v1, k, crack)])[2] if len(v1) else 0.0)
        out.append({"x": x, "v0_test_mean_f": round(float(np.mean(f0)), 4), "v1_test_mean_f": round(float(np.mean(f1)), 4),
                    "v0_test_f": [round(f, 3) for f in f0], "v1_test_f": [round(f, 3) for f in f1]})
    best = {k: max(out, key=lambda r: (r[k], -r["x"]))["x"] for k in ("v0_test_mean_f", "v1_test_mean_f")}
    return {"tracks": list(FIRST_FOUR), "sweep": out, "arg_max": best}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--audio", action="store_true", help="also V6's threshold sweep (decodes four mixes with ffmpeg)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    res = {"parity": parity(), "timing": timing(), "kick_pattern_break": kick_pattern_break()}
    if a.audio:
        res["kick_crack_sweep"] = kick_crack_sweep()
    text = json.dumps(res, indent=1) + "\n"
    if a.out:
        a.out.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
