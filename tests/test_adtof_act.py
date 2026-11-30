"""edm/drums_adtof_act/ and scripts/adtof_post.py: the stored activations, re-picked with the copied
picker, reproduce edm/drums_adtof/ (needs numpy; skipped without it)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
EDM = ROOT / "edm"
_spec = importlib.util.spec_from_file_location("adtof_post", ROOT / "scripts" / "adtof_post.py")
ap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ap)
ACTS = sorted((EDM / "drums_adtof_act").glob("*.npz"))


def test_every_track_has_activations():
    assert [p.stem for p in ACTS] == sorted(p.stem for p in EDM.glob("*.mp3"))


@pytest.mark.parametrize("path", ACTS, ids=lambda p: p.stem)
def test_stock_picking_reproduces_the_adtof_labels(path):
    """Within 10 ms, at least 99% of drums_adtof's kicks and snares, and the same counts within 1%: the
    float16 activations and the copied picker are ADTOF as it labelled the corpus."""
    v0 = ap.stock(ap.load_act(path))
    lab = json.loads((EDM / "drums_adtof" / f"{path.stem}.kick_weighted.json").read_text())
    for c, name in ((ap.KICK, "kick"), (ap.SNARE, "snare")):
        ref = np.array(sorted(o["time"] for o in lab["onsets"] if o["type"] == name))
        m = ap.match(ref, v0[c], 0.010)
        assert m >= 0.99 * len(ref), f"{name}: {m}/{len(ref)} matched"
        assert abs(len(v0[c]) - len(ref)) <= max(1, 0.01 * len(ref)), f"{name}: {len(v0[c])} vs {len(ref)}"


def test_the_picker_merges_peaks_within_two_frames():
    proc = np.zeros(20, np.float32)
    proc[[5, 7, 15]] = [0.5, 0.6, 0.3]
    assert ap.pick(proc, 0.25) == [7, 15]
