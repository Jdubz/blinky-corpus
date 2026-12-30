#!/usr/bin/env python3
"""Put labelled training songs into training/, so the drum reviewer can open them.

training/ is laid out like edm/, without the audio: the songs are other people's, and large. The reviewer
reads the audio from a folder on its host, named <song>.mp3, and checks it against the manifest's sha256.

    python scripts/training_review.py SONGS.json LABELS_DIR

SONGS.json: [{"song", "sha256", "duration", "style", "source", "title"?, "artist"?, "license"?}, ...].
LABELS_DIR: blinky_time's labelling output for them, <song>.kick_weighted.json and <song>.act.npz. Writes
  training/track_manifest.json          every song: what it is and its audio_sha256
  training/drums_adtof/<song>...        the corrected automatic labels: the reviewer's seed
  training/drums_adtof_stem/<song>...   ADTOF on the song's drum stem: reference ticks, and evidence for
                                        scripts/drum_suspect.py (run it next with --edm training)
Songs already there are kept; one with a human review is never touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blinky_scoring import adtof_refine as R  # noqa: E402

OUT = ROOT / "training"
ABOUT = ("Songs for the training data, not validation: edm/ is the only validation set. The audio isn't here; "
         "audio_sha256 is what identifies it.")


def write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False) + "\n")


def add(song: dict, labels: Path, out: Path, manifest: dict) -> None:
    name = song["song"]
    if (out / "drums_human" / f"{name}.drums.json").exists():
        raise SystemExit(f"{name} has a human review: its seed must not change under it")
    doc = json.loads((labels / f"{name}.kick_weighted.json").read_text())
    act = np.load(labels / f"{name}.act.npz")
    stem = R.stock(R.check_act(act["stem_act"].astype(np.float32)))
    r = doc["refinement"]
    write(out / "drums_adtof" / f"{name}.kick_weighted.json",
          {"source": doc["source"], "generator": doc["generator"], "onsets": doc["onsets"],
           "refinement": {k: r[k] for k in ("rule", "method", "gated", "grid", "changed_share", "flags")}})
    write(out / "drums_adtof_stem" / f"{name}.kick_weighted.json",
          {"source": f"{doc['source']} on the htdemucs drum stem",
           "onsets": sorted(({"time": round(float(t), 4), "type": R.CLASSES[c]} for c in (R.KICK, R.SNARE, R.HIHAT)
                             for t in stem[c]), key=lambda o: (o["time"], o["type"]))})
    manifest[name] = {"audio_sha256": song["sha256"], "duration": round(len(act["act"]) / R.FPS, 2),
                      **{k: song[k] for k in ("style", "source", "title", "artist", "license") if song.get(k)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("songs", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    path = a.out / "track_manifest.json"
    manifest = json.loads(path.read_text()) if path.is_file() else {"_comment": ABOUT}
    new = [s for s in json.loads(a.songs.read_text()) if s["song"] not in manifest]
    for song in new:
        add(song, a.labels, a.out, manifest)
    a.out.mkdir(exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{len(new)} songs added, {sum(not k.startswith('_') for k in manifest)} in {a.out.name}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
