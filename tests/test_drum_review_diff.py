"""scripts/drum_review_diff.py: matching ADTOF's labels to the human ones, and a report's shape.

The matching tests are numpy only. The report test runs the script on one complete human file;
it needs ffmpeg (CI has it) and skips without it or without a complete file.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import drum_review_diff as D  # noqa: E402


def test_match_pairs_closest_first_and_uses_each_hit_once() -> None:
    ref = np.array([1.00, 2.00, 3.00])
    est = np.array([1.01, 1.03, 2.06, 3.04])
    pairs, miss, extra = D.match(ref, est)
    assert sorted(pairs) == [(0, 0), (2, 3)]  # 1.03 loses to the closer 1.01; 2.06 is past 50 ms
    assert miss == [1] and extra == [1, 2]


def test_near_is_inclusive_on_both_ends() -> None:
    arr = np.array([1.0, 2.0])
    assert D.near(arr, 1.02, -0.02, 0.02)
    assert not D.near(arr, 1.05, -0.02, 0.02)
    assert D.near(arr, 1.8, 0.03, 0.2)  # a hit 30-200 ms after t


def complete_stems() -> list[str]:
    return sorted(p.name.removesuffix(".drums.json") for p in (ROOT / "edm" / "drums_human").glob("*.drums.json")
                  if json.loads(p.read_text()).get("complete"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_report_counts_every_adtof_snare_once() -> None:
    stems = complete_stems()
    if not stems:
        pytest.skip("no complete human label file yet")
    rep = D.track_report(ROOT / "edm", stems[0])
    a = rep["adtof"]["snare"]
    assert a["kept"] + a["removed"] == a["adtof"]
    assert a["kept"] + a["added"] == rep["human"]["snare"]
    s = rep["snare"]
    assert s["tp"]["n"] + s["fp"]["n"] <= a["adtof"]  # a hit at the very end has no 60 ms to measure
    assert all(h["kind"] in ("tp", "fp", "fn") for h in rep["hits"])
