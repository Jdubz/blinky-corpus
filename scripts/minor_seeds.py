#!/usr/bin/env python3
"""Minor-hit candidates: edm/minor_seeds/<stem>.json, suggestions for the drum reviewer, never truth.

The rule is blinky_scoring/minor_seeds.py's: a labelled kick or snare 6 dB or more below the same drum's hits
around it (its level read from the audio in the drum's band, as Riley & Dixon estimate velocity), noting when a
louder hit of the same drum follows within a beat. Each file records the labels it was made from (the section
seeds' fingerprint of the human file's kick and snare times, and with any hit flagged minor the minor hits too:
a flag drops its hit from the candidates and the reference levels, so flagging or unflagging one makes the file
stale), the audio's sha256, the beat and the rule's constants. The drum reviewer (blinky_time
labels-service/) reads them from the corpus checkout and outlines each candidate's label; the owner marks it
minor (Q) or leaves it. Only the owner's "minor": true flags are truth (blinky_scoring.drum_scoring).

    python scripts/minor_seeds.py [--edm edm] [--out edm/minor_seeds]   # write every track's candidates
    python scripts/minor_seeds.py --check [--out DIR]                     # compare, don't write

--check works as scripts/section_seeds.py's: a file whose labels are unchanged (the same fingerprint) must
match what the script makes now (times, types and reasons exactly, levels to 0.1 dB); a stale or missing one is
a notice, never a failure, so a labels batch never fails on seeds. With --out it also writes the regenerated
files there. Needs numpy and ffmpeg (CI has both); the audio is decoded to 22.05 kHz mono.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from section_seeds import decode, drums, fingerprint

from blinky_scoring import minor_seeds as M
from blinky_scoring import section_seeds as S

PURPOSE = ("Minor-hit candidates for the drum reviewer (blinky_time labels-service/): labelled kicks and snares "
           "well below the level of the same drum's hits around them (ghost notes, say). Suggestions, never truth: "
           "the owner marks a hit \"minor\": true or leaves it, and only those flags count "
           "(blinky_scoring.drum_scoring.load_drum_labels).")
GENERATOR = "scripts/minor_seeds.py (blinky_scoring/minor_seeds.py)"


def labelled(doc: dict) -> dict[str, list[tuple[float, bool]]]:
    """Each drum's hits as (time, already marked minor)."""
    out: dict[str, list[tuple[float, bool]]] = {"kick": [], "snare": []}
    for o in doc["onsets"]:
        out[o["type"]].append((float(o["time"]), o.get("minor") is True))
    return out


def labels_fingerprint(doc: dict) -> str:
    """The labels a candidate file was made from. Without minor flags it is the section seeds' fingerprint (the
    kick and snare times), so files made before any flag stay current; with flags it covers the minor hits too,
    since they change the candidates: a flag added or taken back makes the file stale (a notice in --check),
    never a mismatch."""
    kicks, snares = drums(doc)
    minor = sorted([float(o["time"]), o["type"]] for o in doc["onsets"] if o.get("minor") is True)
    if not minor:
        return fingerprint(kicks, snares)
    blob = json.dumps({"kick": sorted(kicks), "snare": sorted(snares), "minor": minor}, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def build(edm: Path, stem: str) -> dict:
    human = edm / "drums_human" / f"{stem}.drums.json"
    doc = json.loads(human.read_text())
    kicks, snares = drums(doc)
    mp3 = edm / f"{stem}.mp3"
    grid, grid_doc = S.grid_of(kicks, snares, float(doc["duration"]))  # before the decode: ValueError if it can't fit
    got = M.seeds(labelled(doc), decode(mp3), grid.beat_s)
    return {
        "schema": M.SCHEMA,
        "track": stem,
        "purpose": PURPOSE,
        "generator": GENERATOR,
        "inputs": {"labels": f"edm/drums_human/{stem}.drums.json", "labels_fingerprint": labels_fingerprint(doc),
                   "labels_complete": doc.get("complete") is True,
                   "audio_sha256": hashlib.sha256(mp3.read_bytes()).hexdigest()},
        "params": M.params(),
        "beat_s": grid_doc["beat_s"],
        "levels": got["levels"],
        "candidates": got["candidates"],
    }


def dump(d: dict) -> str:
    """One candidate per line."""
    head = json.dumps({k: v for k, v in d.items() if k != "candidates"}, indent=1, allow_nan=False)
    rows = ",\n  ".join(json.dumps(c) for c in d["candidates"])
    return head[:-2] + ',\n "candidates": [' + (f"\n  {rows}\n " if rows else "") + "]\n}\n"


def differences(want: dict, got: dict) -> list[str]:
    out = []
    if want.get("schema") != got["schema"]:
        out.append(f"schema {want.get('schema')}, now {got['schema']}")
    if want["inputs"].get("audio_sha256") != got["inputs"]["audio_sha256"]:
        out.append("the audio changed")
    if want.get("params") != got["params"]:
        out.append("the rule's constants changed")
    key = lambda c: (c["time"], c["type"], tuple(c["why"]))
    w, g = want.get("candidates") or [], got["candidates"]
    if [key(c) for c in w] != [key(c) for c in g] or any(abs(a["db"] - b["db"]) > 0.11 for a, b in zip(w, g)):
        out.append(f"{len(g)} candidates, file {len(w)}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edm", type=Path, default=ROOT / "edm")
    ap.add_argument("--out", type=Path, help="where to write (default edm/minor_seeds; with --check, where to put "
                                             "the regenerated files)")
    ap.add_argument("--check", action="store_true", help="compare with the checked-in files, write nothing there")
    args = ap.parse_args()
    have = args.edm / "minor_seeds"
    out = args.out if args.out or args.check else have
    if out:
        out.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in args.edm.glob("*.mp3") if (args.edm / "drums_human" / f"{p.stem}.drums.json").is_file())
    if not stems:
        raise SystemExit(f"no tracks with human labels in {args.edm}")
    bad = stale = total = 0
    for stem in stems:
        path = have / f"{stem}.json"
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        want = json.loads(path.read_text()) if args.check and path.exists() else None
        fresh = want is not None and want["inputs"].get("labels_fingerprint") == labels_fingerprint(
            json.loads((args.edm / "drums_human" / f"{stem}.drums.json").read_text()))
        try:
            d = build(args.edm, stem)
        except ValueError as e:
            if not args.check or fresh:
                raise
            print(f"::notice::{stem}: no candidates from its current labels ({e})")
            stale += 1
            continue
        lv = d["levels"]
        nb = sum("before_louder" in c["why"] for c in d["candidates"])
        total += len(d["candidates"])
        print(f"{stem:32s} {len(d['candidates']):3d} candidates ({nb} before a louder hit): "
              + ", ".join(f"{k} {v['candidates']}/{v['hits']} (median {v['median_db']} dB)" for k, v in lv.items()),
              flush=True)
        if out:
            (out / f"{stem}.json").write_text(dump(d))
        if not args.check:
            continue
        if want is None:
            print(f"::notice::{stem}: no candidate file yet (generate with scripts/minor_seeds.py if wanted)")
            stale += 1
        elif not fresh:
            print(f"::notice file={rel}::{stem}: the kick and snare labels or their minor flags changed since these "
                  "candidates were made (stale, not compared; regenerate with scripts/minor_seeds.py if wanted)")
            stale += 1
        else:
            why = differences(want, d)
            for w in why:
                print(f"::error file={rel}::{stem}: {w}")
            bad += bool(why)
    print(f"{total} candidates on {len(stems)} tracks")
    if args.check:
        extra = sorted({p.stem for p in have.glob("*.json")} - set(stems))
        for s in extra:
            print(f"::notice::{s}: a candidate file without a track or human labels (delete it if wanted)")
        if bad:
            print(f"{bad} candidate file(s) out of date: run `python scripts/minor_seeds.py` (numpy + ffmpeg) and "
                  "commit edm/minor_seeds/", file=sys.stderr)
            return 1
        print(f"{len(stems) - stale} candidate files current, {stale} stale or missing (not compared)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
