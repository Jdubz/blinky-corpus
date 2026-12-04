"""Seed section markers (blinky_scoring/section_seeds.py, scripts/section_seeds.py): blinky-firmware
docs/COUPLED_RHYTHM_PLAN_2026_12.md §4.20's L0 known answers and mutation checks.

The known answers are synthetic labels at 120 BPM (a 2 s bar, bar 1 at 0 s), run through the real
``seeds()`` with its own grid fit. Each mutant replaces one piece of the real code and must fail a known
answer. The harmony rule runs on synthetic chords; CI's "Section seeds are current" step checks the
checked-in files against the script. Needs numpy (CI has it); skips without.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blinky_scoring import section_seeds as S  # noqa: E402

BEAT = 0.5
BAR = 4 * BEAT
STEP = BEAT / 4
# Patterns: (kick slots, snare slots) in 16ths.
A = ((0, 4, 8, 12), (4, 12))  # four on the floor, backbeat
B = ((0, 6, 10), (4, 12))  # broken kick
FILL = ((0, 4, 8, 12), (4, 12, 13, 14, 15))  # a snare roll at the end of the bar
NO_KICK = ((), (4, 12))


def track(bars: list[tuple]) -> tuple[list[float], list[float], float]:
    """Kicks, snares and duration of a track whose bar n (from 1) has the pattern bars[n - 1]."""
    kicks, snares = [], []
    for i, (ks, ss) in enumerate(bars):
        kicks += [i * BAR + k * STEP for k in ks]
        snares += [i * BAR + s * STEP for s in ss]
    return kicks, snares, len(bars) * BAR


def seeds_of(bars: list[tuple]) -> list[tuple[int, str | None]]:
    out = S.seeds(*track(bars))
    for s in out["seeds"]:
        assert s["time"] == pytest.approx((s["bar"] - 1) * BAR, abs=2e-3)  # on its bar's downbeat
    return [(s["bar"], s["type"]) for s in out["seeds"]]


# --- L0 known answers --------------------------------------------------------------------------------


def test_the_grid_is_the_labels():
    got = S.seeds(*track([A] * 64))
    assert got["grid"]["beat_s"] == pytest.approx(BEAT, abs=1e-6)
    assert got["grid"]["origin_s"] == pytest.approx(0.0, abs=1e-3)
    assert got["bars"] == 64


def test_a_steady_pattern_has_no_seed():
    assert seeds_of([A] * 64) == []


def test_a_pattern_change_at_bar_33_is_one_seed_at_bar_33():
    assert seeds_of([A] * 32 + [B] * 32) == [(33, None)]


def test_a_one_bar_fill_is_no_seed():
    assert seeds_of([A] * 31 + [FILL] + [A] * 32) == []


def test_a_fill_every_8_bars_is_no_seed():
    assert seeds_of(([A] * 7 + [FILL]) * 8) == []


def test_a_16_bar_gap_in_the_kicks_is_a_breakdown_and_a_drop():
    assert seeds_of([A] * 32 + [NO_KICK] * 16 + [A] * 16) == [(33, "breakdown"), (49, "drop")]


def test_a_short_kick_gap_is_no_breakdown():
    """3 bars without kicks: the pattern rule sees the change and the return, the kick rule doesn't type them."""
    assert seeds_of([A] * 32 + [NO_KICK] * 3 + [A] * 29) == [(33, None), (36, None)]


def test_kicks_that_never_started_are_no_breakdown():
    """An intro without kicks: the drums coming in are a pattern change, not a drop (nothing was removed)."""
    assert seeds_of([NO_KICK] * 8 + [A] * 56) == [(9, None)]


def test_an_extra_bar_before_a_section_puts_the_seed_on_the_change():
    """Rocha 2013: a 33-bar section. The seed is on bar 34, where the pattern changes, not on the 8-bar grid."""
    assert seeds_of([A] * 33 + [B] * 31) == [(34, None)]


def test_a_two_bar_alternation_is_one_section():
    """A new section whose pattern alternates two bars (B, A-with-fill...) is one seed, not one per bar."""
    assert seeds_of([A] * 32 + [B, FILL] * 16) == [(33, None)]


# --- mutation: each must fail a known answer -----------------------------------------------------------


def test_mutant_firing_on_single_bar_changes_fails_the_fill_case(monkeypatch):
    monkeypatch.setattr(S, "MIN_CHANGE_BARS", 1)
    with pytest.raises(AssertionError):
        test_a_one_bar_fill_is_no_seed()


def test_mutant_snapping_seeds_to_an_8_bar_grid_fails_the_extra_bar_case(monkeypatch):
    real = S.pattern_seeds
    monkeypatch.setattr(S, "pattern_seeds", lambda pats: [8 * round(j / 8) for j in real(pats)])
    test_a_pattern_change_at_bar_33_is_one_seed_at_bar_33()  # on the grid, the mutant is right
    with pytest.raises(AssertionError):
        test_an_extra_bar_before_a_section_puts_the_seed_on_the_change()


def test_mutant_without_the_kick_rule_fails_the_gap_case(monkeypatch):
    monkeypatch.setattr(S, "kick_gap_seeds", lambda has_kick: [])
    with pytest.raises(AssertionError):
        test_a_16_bar_gap_in_the_kicks_is_a_breakdown_and_a_drop()


# --- the harmony rule ----------------------------------------------------------------------------------

C_MAJOR = (261.63, 329.63, 392.00)
FS_MAJOR = (369.99, 466.16, 554.37)
A_MINOR = (220.00, 261.63, 329.63)


def chords(per_bar: list[tuple], seed: int = 0) -> np.ndarray:
    """Synthetic audio at S.SR: each bar's chord (three tones with two harmonics) plus a noise-burst
    kick on every beat, at 120 BPM."""
    rng = np.random.default_rng(seed)
    n = int(len(per_bar) * BAR * S.SR)
    t = np.arange(n) / S.SR
    x = np.zeros(n)
    spb = int(BAR * S.SR)
    for i, ch in enumerate(per_bar):
        sl = slice(i * spb, (i + 1) * spb)
        for f in ch:
            for h, a in ((1, 1.0), (2, 0.4), (3, 0.2)):
                x[sl] += 0.08 * a * np.sin(2 * np.pi * f * h * t[sl])
    burst = rng.standard_normal(int(0.05 * S.SR)) * np.exp(-np.arange(int(0.05 * S.SR)) / (0.01 * S.SR))
    for k in range(int(len(per_bar) * 4)):
        a = int(k * BEAT * S.SR)
        x[a:a + len(burst)] += 0.5 * burst[: n - a]
    return x


def harmony_seeds(per_bar: list[tuple]) -> list[tuple[int, str | None, list[str]]]:
    k, s, d = track([A] * len(per_bar))
    return [(x["bar"], x["type"], x["why"]) for x in S.seeds(k, s, d, chords(per_bar))["seeds"]]


def test_a_key_change_is_one_harmony_seed_on_its_downbeat():
    assert harmony_seeds([C_MAJOR] * 16 + [FS_MAJOR] * 16) == [(17, None, ["harmony"])]


def test_a_steady_chord_is_no_harmony_seed():
    assert harmony_seeds([C_MAJOR] * 32) == []


def test_a_chord_loop_is_no_harmony_seed_but_a_new_loop_is():
    """A 4-bar loop (C, Am, C, Am...) averages out over the kernel; a new loop is a change."""
    loop1 = [C_MAJOR, A_MINOR] * 2
    loop2 = [FS_MAJOR, C_MAJOR] * 2
    assert harmony_seeds(loop1 * 6) == []
    assert harmony_seeds(loop1 * 4 + loop2 * 4) == [(17, None, ["harmony"])]


def test_a_harmony_seed_on_a_pattern_seed_is_one_seed_with_both_reasons():
    per_bar = [C_MAJOR] * 16 + [FS_MAJOR] * 16
    k, s, d = track([A] * 16 + [B] * 16)
    got = S.seeds(k, s, d, chords(per_bar))["seeds"]
    assert [(x["bar"], x["type"], x["why"]) for x in got] == [(17, None, ["pattern", "harmony"])]


def test_harmonic_peaks_keep_the_larger_of_two_close_ones():
    nov = np.array([np.nan, 0.0, 0.0, 0.0, 0.3, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert S.harmonic_seeds(nov) == [6]
    nov = np.array([np.nan, 0.0, 0.0, 0.4, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert S.harmonic_seeds(nov) == [3]  # the first of equals


def test_merge_types_by_the_kick_rule_and_lists_every_reason():
    assert S.merge(10, [2, 5], [(5, "breakdown"), (8, "drop")], [2, 9]) == [
        (2, None, ["pattern", "harmony"]), (5, "breakdown", ["pattern", "kicks"]), (8, "drop", ["kicks"]),
        (9, None, ["harmony"])]


def test_too_few_labels_raise():
    with pytest.raises(ValueError):
        S.seeds([0.0, 1.0], [0.5], 4.0)


# --- the checked-in seed files ---------------------------------------------------------------------------

SEED_FILES = sorted((ROOT / "edm" / "section_seeds").glob("*.json"))
TYPES = (None, "intro", "build", "drop", "breakdown", "outro", "other")


@pytest.mark.parametrize("path", SEED_FILES, ids=[p.stem for p in SEED_FILES])
def test_seed_files_are_seeds_never_labels(path):
    """Each file is for an edm track, on its grid's downbeats, inside the track, and carries none of the
    human file's section keys (so nothing can take it for the owner's markers)."""
    d = json.loads(path.read_text())
    assert d["schema"] == S.SCHEMA and d["track"] == path.stem
    assert "sections" not in d and "sections_reviewed" not in d
    # Its track or human file may be gone (an owner's revert): the check reports that, and so does this.
    duration = json.loads((ROOT / "edm" / "track_manifest.json").read_text()).get(path.stem, {}).get("duration")
    if not (ROOT / "edm" / f"{path.stem}.mp3").is_file() or duration is None:
        pytest.skip(f"{path.stem}: no track any more")
    bar = 4 * d["grid"]["beat_s"]
    times = [s["time"] for s in d["seeds"]]
    assert times == sorted(set(times))
    for s in d["seeds"]:
        assert set(s) == {"time", "bar", "type", "why"}
        assert 0 <= s["time"] <= duration
        assert s["time"] == pytest.approx(d["grid"]["origin_s"] + (s["bar"] - 1) * bar, abs=1e-3)
        assert s["type"] in TYPES and s["why"] and set(s["why"]) <= set(S.RULES)
        assert s["type"] is None or "kicks" in s["why"]



# --- scripts/section_seeds.py --check never fails a labels batch ---------------------------------------


def _check(tmp_path, monkeypatch, capsys, fingerprint_of_now: bool) -> int:
    """A track whose reviewed labels have too few hits to fit a grid, with a seed file made from other
    labels (stale) or, impossibly, from these (fresh); plus a seed file whose track is gone."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("section_seeds_script", ROOT / "scripts" / "section_seeds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    edm = tmp_path / "edm"
    (edm / "drums_human").mkdir(parents=True)
    (edm / "section_seeds").mkdir()
    (edm / "x.mp3").write_bytes(b"not audio: never decoded")
    human = {"duration": 60.0, "onsets": [{"time": 1.0, "type": "kick"}, {"time": 2.0, "type": "snare"}]}
    (edm / "drums_human" / "x.drums.json").write_text(json.dumps(human))
    fp = mod.fingerprint([1.0], [2.0]) if fingerprint_of_now else "0" * 64
    for stem in ("x", "gone"):
        (edm / "section_seeds" / f"{stem}.json").write_text(json.dumps({"inputs": {"labels_fingerprint": fp}, "seeds": []}))
    monkeypatch.setattr(sys, "argv", ["section_seeds.py", "--check", "--edm", str(edm), "--out", str(tmp_path / "out")])
    return mod.main()


def test_check_notes_stale_unfittable_labels_and_orphans_without_failing(tmp_path, monkeypatch, capsys):
    assert _check(tmp_path, monkeypatch, capsys, fingerprint_of_now=False) == 0
    out = capsys.readouterr().out
    assert "::notice::x: no seeds from its current labels" in out and "::notice::gone:" in out and "::error" not in out


def test_check_raises_when_unchanged_labels_cannot_make_seeds(tmp_path, monkeypatch, capsys):
    with pytest.raises(ValueError):
        _check(tmp_path, monkeypatch, capsys, fingerprint_of_now=True)
