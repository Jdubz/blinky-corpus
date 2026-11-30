#!/usr/bin/env python3
"""What the human review changed: ADTOF's drum labels against the hand-curated ones, per track.

For every complete edm/drums_human/<stem>.drums.json (or the stems named), matches its kicks and
snares against the ADTOF labels it started from (edm/drums_adtof/, and the drum-stem run in
edm/drums_adtof_stem/ for comparison) within +-50 ms. It then describes each snare ADTOF had and
the reviewer kept (tp), removed (fp) or added (fn) by:
- **pattern:** its 16th slot in the bar, on the track's fitted grid (edm/drums_suspect/<stem>.json
  "grid"), and how many of the track's bars have a human snare in that slot (``slot_share``).
  A snare in a slot the track almost never uses breaks the pattern;
- **sound,** from the audio (numpy + ffmpeg):
  - ``attack_db``: the 60 ms after the onset against the 30 ms before it;
  - ``prominence_db``: those 60 ms against the median level of the surrounding 2 s;
  - ``crack``: the share of energy in 1.5-5 kHz, the snare's crack;
  - ``rel_crack``: crack relative to this track's own confident snares (snares vary per track);
- **context:** an ADTOF hi-hat at the same moment (``hat``), a human kick there (``kick``), and
  another ADTOF snare within 200 ms after it (``dup_before``).

docs/DRUM_LABEL_FINDINGS.md is what these reports have shown so far, and why.

    python scripts/drum_review_diff.py [STEM ...] [--edm edm] [--json OUT.json]

Prints a summary per track; --json writes every hit's numbers too. Needs numpy and ffmpeg.
Read-only: it writes nothing under edm/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOL_S = 0.050  # a match: ADTOF and human within this
SR = 22050
CRACK_HZ = (1500.0, 5000.0)
CLASSES = ("kick", "snare")


def times(doc: dict, cls: str) -> np.ndarray:
    return np.array(sorted(float(o["time"]) for o in doc["onsets"] if o["type"] == cls))


def match(ref: np.ndarray, est: np.ndarray, tol: float = TOL_S) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Closest pairs first, each hit used once: (pairs (ref i, est j), unmatched ref, unmatched est)."""
    cand = []
    for j, t in enumerate(est):
        for i in range(np.searchsorted(ref, t - tol), np.searchsorted(ref, t + tol, side="right")):
            cand.append((abs(ref[i] - t), i, j))
    cand.sort()
    free_r, free_e, pairs = set(range(len(ref))), set(range(len(est))), []
    for _, i, j in cand:
        if i in free_r and j in free_e:
            free_r.discard(i)
            free_e.discard(j)
            pairs.append((i, j))
    return pairs, sorted(free_r), sorted(free_e)


def near(arr: np.ndarray, t: float, lo: float, hi: float) -> bool:
    i = np.searchsorted(arr, t + lo)
    return bool(i < len(arr) and arr[i] <= t + hi)


def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def sound(y: np.ndarray, t: float) -> dict[str, float] | None:
    n0, n1 = int(t * SR), int((t + 0.060) * SR)
    seg, pre = y[n0:n1], y[max(0, n0 - int(0.030 * SR)):n0]
    ctx = y[max(0, n0 - SR):n0 + SR]
    if len(seg) < 512:
        return None
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-9
    rms_pre = float(np.sqrt(np.mean(pre ** 2))) + 1e-9 if len(pre) else 1e-9
    win = int(0.060 * SR)
    levels = [np.sqrt(np.mean(ctx[k:k + win] ** 2)) for k in range(0, max(1, len(ctx) - win), win // 2)]
    return {
        "attack_db": 20 * np.log10(rms / rms_pre),
        "prominence_db": 20 * np.log10(rms / (float(np.median(levels)) + 1e-9)),
        "crack": float(spec[(f >= CRACK_HZ[0]) & (f < CRACK_HZ[1])].sum() / (spec.sum() + 1e-12)),
        "low": float(spec[f < 150].sum() / (spec.sum() + 1e-12)),
    }


def med(xs: list[float]) -> float | None:
    return round(float(np.median(xs)), 3) if xs else None


def track_report(edm: Path, stem: str) -> dict:
    human = json.loads((edm / "drums_human" / f"{stem}.drums.json").read_text())
    mix = json.loads((edm / "drums_adtof" / f"{stem}.kick_weighted.json").read_text())
    stem_doc_path = edm / "drums_adtof_stem" / f"{stem}.kick_weighted.json"
    stem_doc = json.loads(stem_doc_path.read_text()) if stem_doc_path.exists() else None
    sus_path = edm / "drums_suspect" / f"{stem}.json"
    grid = json.loads(sus_path.read_text()).get("grid") if sus_path.exists() else None
    h = {c: times(human, c) for c in CLASSES}
    m = {c: times(mix, c) for c in (*CLASSES, "hihat")}
    s_snare = times(stem_doc, "snare") if stem_doc else np.array([])

    rep: dict = {"track": stem, "complete": human.get("complete"), "human": {c: len(h[c]) for c in CLASSES},
                 "notes": [n.get("text") for n in human.get("notes") or []]}
    for name, doc in (("adtof", mix), ("adtof_stem", stem_doc)):
        if doc is None:
            continue
        out = {}
        for c in CLASSES:
            est = times(doc, c)
            pairs, miss, extra = match(h[c], est)
            out[c] = {"adtof": len(est), "kept": len(pairs), "removed": len(extra), "added": len(miss),
                      "precision": round(len(pairs) / max(1, len(est)), 3),
                      "recall": round(len(pairs) / max(1, len(h[c])), 3),
                      "moved_ms_median": med([abs(est[j] - h[c][i]) * 1000 for i, j in pairs])}
        rep[name] = out

    # slot shares on the fitted grid: of the bars with any human hit, how many have a human snare in each slot
    slot_share = None
    if grid:
        step, origin, spb = grid["beat_s"] / 4, grid["origin_s"], int(grid.get("slots_per_bar", 16))
        allh = np.concatenate([h["kick"], h["snare"]])

        def slot_bar(t: float) -> tuple[int, int]:
            k = int(round((t - origin) / step))
            return k % spb, k // spb
        bars = {slot_bar(t)[1] for t in allh}
        occ = np.zeros(spb)
        for sl, b in {slot_bar(t) for t in h["snare"]}:
            occ[sl] += 1
        slot_share = occ / max(1, len(bars))
        rep["grid"] = {"bpm": grid["bpm"], "snare_slot_share": [round(float(x), 2) for x in slot_share]}

    y = decode(edm / f"{stem}.mp3")
    pairs, miss, extra = match(h["snare"], m["snare"])
    kind = {j: "tp" for _, j in pairs} | {j: "fp" for j in extra}
    hits = []
    for j, t in enumerate(m["snare"]):
        snd = sound(y, t)
        if snd is None:
            continue
        nxt = m["snare"][j + 1] - t if j + 1 < len(m["snare"]) else 9.0
        hit = {"time": round(float(t), 3), "kind": kind[j], **{k: round(v, 3) for k, v in snd.items()},
               "hat": near(m["hihat"], t, -0.020, 0.020), "kick": near(h["kick"], t, -0.030, 0.030),
               "dup_before": bool(nxt < 0.200), "in_stem": near(s_snare, t, -TOL_S, TOL_S)}
        if slot_share is not None:
            hit["slot_share"] = round(float(slot_share[int(round((t - grid["origin_s"]) / (grid["beat_s"] / 4))) % len(slot_share)]), 2)
        hits.append(hit)
    for t in (h["snare"][i] for i in miss):
        snd = sound(y, t)
        if snd:
            hits.append({"time": round(float(t), 3), "kind": "fn", **{k: round(v, 3) for k, v in snd.items()}})
    confident = [x["crack"] for x in hits if x["kind"] == "tp" and not x.get("hat") and x["attack_db"] >= 2]
    ref_crack = float(np.median(confident)) if confident else None
    for x in hits:
        x["rel_crack"] = round(x["crack"] / ref_crack, 2) if ref_crack else None

    def describe(kind_: str) -> dict:
        xs = [x for x in hits if x["kind"] == kind_]
        d = {"n": len(xs)}
        for k in ("attack_db", "prominence_db", "crack", "rel_crack", "low", "slot_share"):
            d[k] = med([x[k] for x in xs if x.get(k) is not None])
        for k in ("hat", "kick", "dup_before", "in_stem"):
            d[k] = sum(1 for x in xs if x.get(k))
        if slot_share is not None:
            d["off_pattern(slot_share<0.25)"] = sum(1 for x in xs if x.get("slot_share", 1) < 0.25)
        return d
    rep["snare"] = {k: describe(k) for k in ("tp", "fp", "fn")}
    rep["hits"] = hits
    return rep


def summary(rep: dict) -> str:
    a, s = rep["adtof"]["snare"], rep["snare"]
    lines = [f"## {rep['track']}  (human: {rep['human']['kick']} kicks, {rep['human']['snare']} snares)",
             f"ADTOF kicks: precision {rep['adtof']['kick']['precision']}, recall {rep['adtof']['kick']['recall']}; "
             f"snares: precision {a['precision']}, recall {a['recall']} ({a['removed']} removed, {a['added']} added)"]
    if "adtof_stem" in rep:
        b = rep["adtof_stem"]["snare"]
        lines.append(f"ADTOF on the drum stem, snares: precision {b['precision']}, recall {b['recall']}")
    for k in ("tp", "fp", "fn"):
        lines.append(f"  {k}: " + ", ".join(f"{n} {v}" for n, v in s[k].items()))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--edm", type=Path, default=ROOT / "edm")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    stems = args.stems or sorted(p.name.removesuffix(".drums.json") for p in (args.edm / "drums_human").glob("*.drums.json")
                                 if json.loads(p.read_text()).get("complete"))
    if not stems:
        sys.exit("no complete human label files")
    reps = [track_report(args.edm, s) for s in stems]
    print("\n\n".join(summary(r) for r in reps))
    if args.json:
        args.json.write_text(json.dumps(reps, indent=1) + "\n")


if __name__ == "__main__":
    main()
