#!/usr/bin/env python3
"""Seed section markers: edm/section_seeds/<stem>.json, suggestions for the drum reviewer, never truth.

The rules are blinky_scoring/section_seeds.py's: (a) the kick and snare bar pattern changes and holds for
2 bars, (b) the kicks stop for 4+ bars (breakdown) and come back (drop), (c) a harmonic change (chroma
novelty). Each file records the labels it was made from (a fingerprint of the human file's kick and snare
times; section markers and notes don't count), the audio's sha256, the grid and the rules' constants.
The drum reviewer (blinky_time labels-service/) reads them from the corpus checkout and draws them hollow
in its sections lane; the owner accepts, moves, retypes or ignores each. Studies never read them
(blinky_scoring.sections takes only the owner's reviewed markers).

    python scripts/section_seeds.py [--edm edm] [--out edm/section_seeds]   # write every track's seeds
    python scripts/section_seeds.py --check [--out DIR]                       # compare, don't write

--check regenerates every track's seeds and compares them with the checked-in file (the seeds' times,
bars, types and reasons exactly; the grid to 1e-6). A file whose labels have changed since it was made
(another fingerprint) is stale, and a track without a file is missing: both are reported and not
compared, even when no seeds can be made from their labels now, and so is a file without a track,
because seeds are a starting point and the human labels keep moving under review (a labels batch never
fails on them). With --out it also writes the regenerated files there. Needs numpy and
ffmpeg (CI has both); the audio is decoded to 22.05 kHz mono.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blinky_scoring import section_seeds as S  # noqa: E402

PURPOSE = ("Seed section markers for the drum reviewer (blinky_time labels-service/): where this track's "
           "sections and phrases might start, from its kick and snare labels and its harmony. Suggestions, never "
           "truth: the owner accepts, moves, retypes or ignores each one, and studies read only the owner's "
           "markers once sections_reviewed is true (blinky_scoring.sections).")
GENERATOR = "scripts/section_seeds.py (blinky_scoring/section_seeds.py)"
GRID_TOL = 1e-6


def decode(mp3: Path) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found")
    pcm = subprocess.run([ffmpeg, "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", str(S.SR), "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0


def drums(doc: dict) -> tuple[list[float], list[float]]:
    ons = doc["onsets"]
    return ([float(o["time"]) for o in ons if o["type"] == "kick"],
            [float(o["time"]) for o in ons if o["type"] == "snare"])


def fingerprint(kicks: list[float], snares: list[float]) -> str:
    """The labels the seeds were made from: their kick and snare times, nothing else in the file."""
    blob = json.dumps({"kick": sorted(kicks), "snare": sorted(snares)}, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def build(edm: Path, stem: str) -> dict:
    human = edm / "drums_human" / f"{stem}.drums.json"
    doc = json.loads(human.read_text())
    kicks, snares = drums(doc)
    mp3 = edm / f"{stem}.mp3"
    grid, grid_doc = S.grid_of(kicks, snares, float(doc["duration"]))  # before the decode: ValueError if it can't fit
    got = {**S.seeds(kicks, snares, float(doc["duration"]), decode(mp3), grid=grid), "grid": grid_doc}
    nov = got["novelty"]
    fin = [(got["first_bar"] + i, float(v)) for i, v in enumerate(nov) if np.isfinite(v)]
    top = sorted(fin, key=lambda x: -x[1])[:5]
    print(f"  harmony: threshold {S.harmonic_threshold(nov):.4f}, median {np.median([v for _, v in fin]):.4f}, "
          f"largest " + ", ".join(f"bar {j} {v:.4f}" for j, v in top), flush=True)
    return {
        "schema": S.SCHEMA,
        "track": stem,
        "purpose": PURPOSE,
        "generator": GENERATOR,
        "inputs": {"labels": f"edm/drums_human/{stem}.drums.json", "labels_fingerprint": fingerprint(kicks, snares),
                   "labels_complete": doc.get("complete") is True,
                   "audio_sha256": hashlib.sha256(mp3.read_bytes()).hexdigest()},
        "params": S.params(),
        "grid": got["grid"],
        "bars": got["bars"],
        "seeds": got["seeds"],
    }


def dump(d: dict) -> str:
    """One seed per line."""
    head = json.dumps({k: v for k, v in d.items() if k != "seeds"}, indent=1, allow_nan=False)
    rows = ",\n  ".join(json.dumps(s) for s in d["seeds"])
    return head[:-2] + ',\n "seeds": [' + (f"\n  {rows}\n " if rows else "") + "]\n}\n"


def differences(want: dict, got: dict) -> list[str]:
    out = []
    if want.get("schema") != got["schema"]:
        out.append(f"schema {want.get('schema')}, now {got['schema']}")
    if want["inputs"].get("audio_sha256") != got["inputs"]["audio_sha256"]:
        out.append("the audio changed")
    if want.get("params") != got["params"]:
        out.append("the rules' constants changed")
    wg, gg = want.get("grid") or {}, got["grid"]
    if set(wg) != set(gg) or any(abs(wg[k] - gg[k]) > GRID_TOL for k in gg):
        out.append(f"grid {gg}, file {wg}")
    if want.get("bars") != got["bars"]:
        out.append(f"{got['bars']} bars, file {want.get('bars')}")
    if want.get("seeds") != got["seeds"]:
        out.append(f"seeds {[(s['bar'], s['type'], s['why']) for s in got['seeds']]}, file "
                   f"{[(s['bar'], s['type'], s['why']) for s in want.get('seeds') or []]}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edm", type=Path, default=ROOT / "edm")
    ap.add_argument("--out", type=Path, help="where to write (default edm/section_seeds; with --check, where "
                                             "to put the regenerated files)")
    ap.add_argument("--check", action="store_true", help="compare with the checked-in files, write nothing there")
    args = ap.parse_args()
    have = args.edm / "section_seeds"
    out = args.out if args.out or args.check else have
    if out:
        out.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in args.edm.glob("*.mp3") if (args.edm / "drums_human" / f"{p.stem}.drums.json").is_file())
    if not stems:
        raise SystemExit(f"no tracks with human labels in {args.edm}")
    bad = stale = 0
    for stem in stems:
        path = have / f"{stem}.json"
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        # --check compares only a file whose labels are unchanged (the same fingerprint). Any other track is
        # a notice, even when its seeds can't be made now (say the review left too few hits to fit a grid):
        # the human review is trusted, and a labels batch must never fail on seeds.
        want = json.loads(path.read_text()) if args.check and path.exists() else None
        fresh = want is not None and want["inputs"].get("labels_fingerprint") == fingerprint(
            *drums(json.loads((args.edm / "drums_human" / f"{stem}.drums.json").read_text())))
        try:
            d = build(args.edm, stem)
        except ValueError as e:
            if not args.check or fresh:
                raise
            print(f"::notice::{stem}: no seeds from its current labels ({e})")
            stale += 1
            continue
        print(f"{stem:32s} {d['grid']['bpm']:7.2f} BPM {d['bars']:4d} bars  {len(d['seeds']):2d} seeds: "
              + " ".join(f"{s['bar']}{'' if s['type'] is None else ':' + s['type']}" for s in d["seeds"]), flush=True)
        if out:
            (out / f"{stem}.json").write_text(dump(d))
        if not args.check:
            continue
        if want is None:  # a new track's first human labels
            print(f"::notice::{stem}: no seed file yet (generate with scripts/section_seeds.py if wanted)")
            stale += 1
        elif not fresh:
            print(f"::notice file={rel}::{stem}: the kick and snare labels changed since these seeds were made "
                  "(stale, not compared; regenerate with scripts/section_seeds.py if wanted)")
            stale += 1
        else:
            why = differences(want, d)
            for w in why:
                print(f"::error file={rel}::{stem}: {w}")
            bad += bool(why)
    if args.check:
        extra = sorted({p.stem for p in have.glob("*.json")} - set(stems))
        for s in extra:  # its track or its human file was deleted (an owner's revert): not a failure either
            print(f"::notice::{s}: a seed file without a track or human labels (delete it if wanted)")
        if bad:
            print(f"{bad} seed file(s) out of date: run `python scripts/section_seeds.py` (numpy + ffmpeg) and "
                  "commit edm/section_seeds/", file=sys.stderr)
            return 1
        print(f"{len(stems) - stale} seed files current, {stale} stale or missing (not compared)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
