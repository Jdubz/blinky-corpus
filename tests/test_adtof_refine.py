"""blinky_scoring/adtof_refine.py: the one copy of ADTOF's re-picking and V2 that training labels use.

It must give exactly the V2 that scripts/adtof_post.py scores against the human labels, fit the same
grid the suspect map has without its librosa tempo hint, and account for every label it changes.
Needs numpy (skipped without it)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from blinky_scoring import adtof_refine as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EDM = ROOT / "edm"
_spec = importlib.util.spec_from_file_location("adtof_post", ROOT / "scripts" / "adtof_post.py")
ap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ap)
STEMS = sorted(p.stem for p in (EDM / "drums_adtof_act").glob("*.npz"))
# Suspect maps made before track_grid's 3/2 check, at 3/2 the tempo: the factor to the right one.
MAPS_LOCKED_AT_THREE_HALVES = {"techno-minimal-emotion": 2 / 3}


def act(stem: str) -> np.ndarray:
    return ap.load_act(EDM / "drums_adtof_act" / f"{stem}.npz")


def suspect_grid(stem: str) -> dict:
    return json.loads((EDM / "drums_suspect" / f"{stem}.json").read_text())["grid"]


@pytest.mark.parametrize("stem", STEMS)
def test_refine_is_the_v2_adtof_post_scores(stem):
    r = R.refine(act(stem), grid=suspect_grid(stem))
    tv = ap.track_variants(EDM, stem)
    assert r["gated"] == tv["gated"]
    assert np.array_equal(np.sort(r["labels"]["snare"]), np.sort(tv["s"]["v2"]))
    assert np.array_equal(r["labels"]["kick"], tv["kick"])  # kicks are never changed


@pytest.mark.parametrize("stem", STEMS)
def test_its_own_grid_matches_the_suspect_maps_without_the_tempo_hint(stem):
    """Training clips have no librosa tempo hint; on the 18 tracks the label-only fit finds the same
    tempo and the same gate verdict. Except where the map predates the grid's 3/2 check (2026-12-04):
    techno-minimal-emotion's map is at 192 BPM, 3/2 of the human labels' 128, which the check undoes
    (tests/test_track_grid.py)."""
    r = R.refine(act(stem))
    g = suspect_grid(stem)
    want = g["bpm"] * MAPS_LOCKED_AT_THREE_HALVES.get(stem, 1.0)
    assert abs(r["grid"]["bpm"] - want) < 0.05
    assert r["gated"] == (g["pattern"]["gate"] == "passed")


@pytest.mark.parametrize("stem", ["edm-trap-electro", "dnb-energetic-breakbeat", "trance-party"])
def test_every_change_is_recorded_with_its_reason(stem):
    r = R.refine(act(stem))
    v0, final = r["v0_snare"], r["labels"]["snare"]
    removed = [c["time"] for c in r["changes"] if c["change"] == "removed"]
    added = [c["time"] for c in r["changes"] if c["change"] == "added"]
    assert all(c["rule"] == "V2" and {"slot", "slot_share", "threshold", "activation"} <= set(c) for c in r["changes"])
    assert len(final) == len(v0) - len(removed) + len(added)
    assert all(not R.near_any(final, t, 0.001) for t in removed)
    assert all(R.near_any(final, t, 0.0001) for t in added)
    assert r["changed_share"] == pytest.approx(R.changed(v0, final), abs=1e-4)
    if not r["gated"]:
        assert r["changes"] == [] and np.array_equal(final, v0)


def test_flags_never_change_a_label():
    r = R.refine(act("edm-trap-electro"))
    breaks = [f["time"] for f in r["flags"] if f["flag"] == "pattern_break"]
    assert all(R.near_any(r["labels"]["snare"], t, 0.0001) for t in breaks)


def test_the_capped_gate_flags_pattern_breaks_without_removing_them():
    """trance-party's gate fails only on the 30% cap: its pattern breaks are flagged, labels stay V0."""
    r = R.refine(act("trance-party"))
    assert r["gate"].startswith("failed: it would flag")
    assert np.array_equal(r["labels"]["snare"], r["v0_snare"])
    assert sum(f["flag"] == "pattern_break_uncapped" for f in r["flags"]) > 0


def test_stem_snares_are_flagged_where_the_stem_run_has_none():
    a = act("edm-trap-electro")
    stem_act = a.copy()
    stem_act[:, R.SNARE] = 0.0  # a stem run with no snares at all
    r = R.refine(a, stem_act=stem_act)
    assert sum(f["flag"] == "stem_missing" for f in r["flags"]) == len(r["labels"]["snare"])


def test_too_few_hits_for_a_grid_leaves_adtof_as_is():
    a = np.zeros((3000, 5), np.float32)
    a[[100, 600, 1100], R.KICK] = 0.9
    r = R.refine(a)
    assert r["grid"] is None and r["gate"].startswith("failed: no grid") and not r["gated"]
    assert len(r["labels"]["kick"]) == 3 and r["changes"] == []


def test_activations_of_the_wrong_shape_are_refused():
    with pytest.raises(ValueError):
        R.refine(np.zeros((100, 4), np.float32))


def test_track_variants_and_v7_on_the_trap_track():
    """V7 keeps only V1 snares that ADTOF on the drum stem confirms within 50 ms."""
    tv = ap.track_variants(EDM, "edm-trap-electro")
    s = tv["s"]
    assert s["v3"] is None and s["v5"] is None and s["v6"] is None  # no features, no audio
    stem_doc = json.loads((EDM / "drums_adtof_stem" / "edm-trap-electro.kick_weighted.json").read_text())
    stem_sn = np.array(sorted(o["time"] for o in stem_doc["onsets"] if o["type"] == "snare"))
    assert all(R.near_any(s["v1"], t, 0.0001) and R.near_any(stem_sn, t, R.TOL) for t in s["v7"])
    dropped = [t for t in s["v1"] if not R.near_any(s["v7"], t, 0.0001)]
    assert all(not R.near_any(stem_sn, t, R.TOL) for t in dropped)
    assert (len(s["v0"]), len(s["v1"]), len(s["v7"])) == (248, 188, 188)


def test_non_finite_activations_are_refused():
    a = np.zeros((3000, 5), np.float32)
    a[10, R.SNARE] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        R.refine(a)


def test_stem_flags_need_no_grid():
    """A sparse clip with no grid still gets its stem_missing flags: masking can't silently skip it."""
    a = np.zeros((3000, 5), np.float32)
    a[[100, 600, 1100], R.SNARE] = 0.9
    r = R.refine(a, stem_act=np.zeros_like(a))
    assert r["grid"] is None
    assert [f["flag"] for f in r["flags"]] == ["stem_missing"] * 3


def test_close_peaks_are_paired_one_to_one():
    """Stock 1.00 s and 1.04 s, V2 keeps 1.00 s: one removal, not none (proximity alone would hide it)."""
    gone, new = R.pair(np.array([1.00, 1.04]), np.array([1.00]))
    assert gone == [1] and new == []
    gone, new = R.pair(np.array([1.00]), np.array([0.99, 1.03]))
    assert gone == [] and new == [1]  # the closer one is the pair
    assert len(R.pair(np.array([1.0, 2.0]), np.array([2.0, 3.0]))[0]) == 2 - R.match(np.array([1.0, 2.0]), np.array([2.0, 3.0]))


def test_the_clip_check_refuses_a_stride_that_never_advances():
    import subprocess
    import sys
    for bad in ("0", "-5", "nan"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "adtof_clip_check.py"), "--stride", bad],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 2 and "positive" in r.stderr
