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


# A synthetic 120 BPM track on a grid at 0 s: 16ths are 0.125 s, a bar is 2 s.
STEP = 0.125


def _bars(slots: list[int], bars: range) -> np.ndarray:
    return np.array(sorted(b * 16 * STEP + s * STEP for b in bars for s in slots))


def test_the_hard_rule_drops_only_off_pattern_snares_on_a_gated_track():
    kicks = _bars([0, 8], range(20))
    breaks = _bars([7], range(2))  # slot 7 in 2 of 20 bars: a pattern break
    snares = np.sort(np.concatenate([_bars([4, 12], range(20)), breaks]))
    kept, gated = ap.hard_rule(snares, kicks, 0.0, STEP)
    assert gated
    assert len(kept) == 40 and not any(ap.near_any(kept, t, 0.001) for t in breaks)


def test_the_hard_rule_leaves_a_track_whose_gate_snares_have_no_dominant_slot():
    kicks = _bars([0, 8], range(20))
    snares = np.sort(np.concatenate([_bars([4, 12], range(20)), _bars([7], range(2))]))
    weak = _bars([4], range(10))  # V1k's gate input: the top slot in only half the bars
    kept, gated = ap.hard_rule(snares, kicks, 0.0, STEP, gate_from=weak)
    assert not gated and len(kept) == len(snares)


def test_kick_doubles_are_judged_against_the_tracks_lone_kicks():
    kicks = _bars([0, 8], range(4))
    snares = _bars([8], range(4))  # every slot-8 kick also has a snare
    real = {snares[0], snares[1]}  # these two carry a snare's crack

    def crack(t):
        return 0.2 if t in real else 0.01  # lone kicks (slot 0) and the doubles: kick-like
    assert ap.kick_doubles(snares, kicks, crack).tolist() == [False, False, True, True]


def test_kick_doubles_need_lone_kicks_and_a_kick_nearby():
    kicks = _bars([0], range(4))
    on_every_kick = _bars([0], range(4))
    assert not ap.kick_doubles(on_every_kick, kicks, lambda t: 0.0).any()  # no lone kick: no reference
    off_kick = _bars([4], range(4))
    assert not ap.kick_doubles(off_kick, kicks, lambda t: 0.0).any()  # no kick within 30 ms


def test_changed_counts_removals_and_additions():
    assert ap.changed(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.01, 4.0])) == pytest.approx(2 / 3)
    assert ap.changed(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0
