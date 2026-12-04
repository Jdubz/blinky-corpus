"""blinky_scoring.adtof_refine.track_grid: the grid every consumer counts bars on (blinky-firmware's studies, the
section seeds, the suspect map, the training labels). L0 known answers on synthetic hit lists, and must-fail mutants
that replace one piece of the real code.

What the hits can decide, and so what is tested:
- the beats: the 16th phase holding the most onsets (a kick and a snare together are one onset);
- bar 1: the beat with the most kicks on 1 and, where the snares are a backbeat (on 2 and 4 together), snares on 2
  and 4. A lone snare a bar (a halftime clap) is no backbeat and gets no beat of its own (no beat-3 rule);
- a half-bar-symmetric pattern (four on the floor, backbeat) can't tell bar 1 from beat 3: the kicks' entries (the
  first kick, and the first after two bars without one) decide, and a track whose drums come in on beat 3 reads
  half a bar off (the limit, stated);
- the tempo against a 3/2 lock: the pattern repeats every 4 true beats, 6 beats at 3/2 the tempo, so the bar decides
  even where swing makes the 16ths and the beats tie.
Needs numpy (skipped without it).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from blinky_scoring import adtof_refine as R  # noqa: E402

EDM = Path(__file__).resolve().parents[1] / "edm"
BPM = 128.0
BEAT = 60.0 / BPM
STEP = BEAT / 4  # 117.1875 ms
BAR = 4 * BEAT
ORIGIN = 0.25  # bar 1's downbeat in every synthetic track

# (kick slots, snare slots), 16ths from the downbeat.
FOUR = ((0, 4, 8, 12), (4, 12))  # four on the floor, backbeat: half-bar symmetric
BREAK = ((0, 6, 10), (4, 12))  # breakbeat: kick on 1 and the and-of-3
HALFTIME = ((0, 2, 4, 12, 14), (8,))  # dubstep's kicks around one clap a bar (dubstep-edm-halftime's pattern)
TRAP = ((0, 3, 10), (3, 8, 13))  # a kick and a clap together on the a-of-1 (edm-trap-electro's pattern)


def track(pattern, n_bars=48, origin=ORIGIN, swing=0.0, extra=(), lead=()):
    """Kicks and snares of n_bars bars of `pattern` from `origin`, odd 16ths delayed `swing` s. `extra`: (slot, drum,
    every) hits added in every `every`-th bar. `lead`: (slot, drum) hits in a bar before bar 1 (a pickup)."""
    kicks, snares = [], []
    add = {"k": kicks, "s": snares}

    def put(bar, slot, drum):
        add[drum].append(origin + bar * BAR + slot * STEP + (swing if slot % 2 else 0.0))

    for b in range(n_bars):
        for sl in pattern[0]:
            put(b, sl, "k")
        for sl in pattern[1]:
            put(b, sl, "s")
        for sl, drum, every in extra:
            if b % every == 0:
                put(b, sl, drum)
    for sl, drum in lead:
        put(-1, sl, drum)
    return np.sort(kicks), np.sort(snares)


def bar_offset(origin, true=ORIGIN, bar=BAR):
    """How far (s) an origin's bar lines sit from the true downbeats, in (-bar/2, bar/2]."""
    d = (origin - true) % bar
    return d - bar if d > bar / 2 else d


def grid(k, s):
    return R.track_grid(k, s, float(max(k.max(), s.max())) + 1.0)


# --- L0: bar 1 from any 16th the fit starts on -------------------------------------------------------------------


@pytest.mark.parametrize("pattern", [FOUR, BREAK, HALFTIME, TRAP], ids=["four", "break", "halftime", "trap"])
@pytest.mark.parametrize("off", [1, 2, 3, 5, 8, 15])
def test_bar_phase_finds_the_downbeat_from_a_fit_off_by_n_16ths(pattern, off):
    """fit_grid's t0 is a point of the 16th grid, not a beat: bar_phase from t0 an odd or even number of 16ths
    off the downbeat (1, 2 or 3 is a wrong 16th of the beat; 8 is beat 3) puts bar 1 on the downbeat."""
    k, s = track(pattern)
    origin, _, _ = R.bar_phase(k, s, BEAT, ORIGIN + off * STEP, float(k.max()) + 1.0)
    assert bar_offset(origin) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("pattern", [FOUR, BREAK, HALFTIME, TRAP], ids=["four", "break", "halftime", "trap"])
@pytest.mark.parametrize("start", [0.25, 0.25 + STEP, 0.25 + 2 * STEP, 0.25 + 3 * STEP, 1.3])
def test_track_grid_end_to_end(pattern, start):
    """The whole fit (tempo, 16th phase, beats, bar 1) on tracks starting anywhere."""
    k, s = track(pattern, origin=start)
    g = grid(k, s)
    assert g["bpm"] == pytest.approx(BPM, abs=0.01)
    assert bar_offset(g["origin_s"], start) == pytest.approx(0.0, abs=1e-3)


def test_kick_and_snare_together_are_one_onset():
    """edm-trap-electro's case: counting hits, the beat phase holding the kick-and-clap unison (the a-of-1) wins
    (here with a kick on the a-of-2 every other bar: 5 hits a bar there against 4); counting onsets, the beats are the
    16ths with the kick on 1 and the clap on 3, as the hi-hats say on the real track (none on the other phase's
    beat 2). bar 1 then has the kick, the clap on 3 is no backbeat."""
    k, s = track(TRAP, extra=((7, "k", 2),))
    assert R.beat_phase(k, s, STEP, ORIGIN + STEP) == 3  # t0 one 16th late: the beats are 3 16ths on from it
    assert bar_offset(grid(k, s)["origin_s"]) == pytest.approx(0.0, abs=1e-3)


def test_a_halftime_clap_gets_no_beat_of_its_own():
    """One clap a bar is no backbeat: scored as snares on 2 or 4 it would pull bar 1 a beat either way. With the kicks
    on three beats tied, their entry decides."""
    k, s = track(HALFTIME)
    ki, si = R._slot_indices(k, ORIGIN, STEP), R._slot_indices(s, ORIGIN, STEP)
    assert [R.downbeat_score(ki, si, c) for c in (0, 4, 12)] == [(48, False)] * 3
    assert bar_offset(grid(k, s)["origin_s"]) == pytest.approx(0.0, abs=1e-3)


def test_a_backbeat_counts_where_it_is_the_snares_role():
    """Snares on 2 and 4 in every bar: the role holds, and it decides bar 1 over a beat with as many kicks."""
    k, s = track(FOUR)
    ki, si = R._slot_indices(k, ORIGIN, STEP), R._slot_indices(s, ORIGIN, STEP)
    assert R.downbeat_score(ki, si, 0) == (48 + 96, True)
    assert R.downbeat_score(ki, si, 4) == (48, False)  # snares on 1 and 3


def test_half_bar_symmetry_is_settled_by_the_kicks_entry():
    """Four on the floor with a backbeat scores the same from beat 1 and beat 3; the first kick decides, and so does
    a kick coming back after a breakdown."""
    k, s = track(FOUR)
    ki, si = R._slot_indices(k, ORIGIN, STEP), R._slot_indices(s, ORIGIN, STEP)
    assert R.downbeat_score(ki, si, 0) == R.downbeat_score(ki, si, 8)
    for off in (0, 8):
        origin, _, _ = R.bar_phase(k, s, BEAT, ORIGIN + off * STEP, float(k.max()) + 1.0)
        assert bar_offset(origin) == pytest.approx(0.0, abs=1e-9)
    # a breakdown (8 bars without kicks, the snares go on) and the drop: still bar 1
    drop = (k < ORIGIN + 16 * BAR) | (k >= ORIGIN + 24 * BAR)
    origin, _, _ = R.bar_phase(k[drop], s, BEAT, ORIGIN + 8 * STEP, float(k.max()) + 1.0)
    assert bar_offset(origin) == pytest.approx(0.0, abs=1e-9)


def test_half_bar_symmetry_with_the_drums_in_on_beat_3_reads_half_a_bar_off():
    """The limit, stated: a half-bar-symmetric pattern whose kicks come in on beat 3 (a half-bar pickup) can't be told
    from one that starts there. An asymmetric pattern can: the breakbeat's bar 1 holds with the same pickup."""
    lead = ((8, "k"), (12, "k"), (12, "s"))
    k, s = track(FOUR, lead=lead)
    assert abs(bar_offset(grid(k, s)["origin_s"])) == pytest.approx(BAR / 2, abs=1e-3)
    k, s = track(BREAK, lead=lead)
    assert bar_offset(grid(k, s)["origin_s"]) == pytest.approx(0.0, abs=1e-3)


# --- L0: the tempo against a 3/2 lock -----------------------------------------------------------------------------


GROOVE = ((0, 6, 10, 11), (4, 12, 15))  # breakbeat with a kick on 11 and a ghost snare on 15: two off-16ths in seven
TRIPLET = ((0, 3, 6, 10, 11), (4, 7, 12, 15))  # every beat's last 16th played


@pytest.mark.parametrize("swing", [0.0, 0.020, 0.030, 2 / 3 * BEAT / 2 - STEP], ids=["straight", "20ms", "30ms", "triplet"])
def test_swung_sixteenths_keep_the_true_tempo_and_downbeat(swing):
    """Swung off-16ths sit near the 16th-triplet grid, where a straight 16th grid at 3/2 the tempo (192) fits them;
    fit_grid takes 192 from 30 ms of swing on (20 ms it still fits). The bar check gives 128 back, with bar 1 on
    the downbeat."""
    k, s = track(GROOVE, swing=swing)
    g = grid(k, s)
    assert g["bpm"] == pytest.approx(BPM, abs=0.01)
    assert bar_offset(g["origin_s"]) == pytest.approx(0.0, abs=1e-3)
    if swing >= 0.030:
        assert 60 / R.fit_grid(np.concatenate([k, s]))["T"] == pytest.approx(1.5 * BPM, abs=0.05)
        assert R.meter(k, s)["which"] == "x2/3 tempo"


def test_heavy_triplet_swing_is_decided_at_the_bar():
    """Every beat's last 16th swung to the triplet (39 ms at 128): the hits fit 192's 16ths exactly and hold as many
    beats at 192 as at 128 (blinky-firmware #279 called this undecidable from the beats). The bar decides: the pattern
    repeats every 4 beats at 128 and every 6 at 192, so 192's bar cuts it."""
    k, s = track(TRIPLET, swing=2 / 3 * BEAT / 2 - STEP)
    t = np.concatenate([k, s])
    assert 60 / R.fit_grid(t)["T"] == pytest.approx(192.0, abs=0.05)
    assert R.bar_repeat(k, s, BEAT) == pytest.approx(1.0)
    assert R.bar_repeat(k, s, BEAT * 2 / 3) < 0.5
    g = grid(k, s)
    assert g["bpm"] == pytest.approx(BPM, abs=0.01)
    assert bar_offset(g["origin_s"]) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("bpm", [100.0, 128.0, 140.0, 172.0, 192.0])
@pytest.mark.parametrize("pattern", [FOUR, BREAK, HALFTIME], ids=["four", "break", "halftime"])
def test_a_straight_track_keeps_its_tempo(bpm, pattern):
    """No swing: the fit is kept at every tempo, 192 included (a true 192 is not undone to 128). Its octave is
    fit_grid's (a pattern on 8ths at 100 BPM fits 200 as well; an octave folds a pattern the same)."""
    beat = 60.0 / bpm
    k, s = (np.array([ORIGIN + (x - ORIGIN) * beat / BEAT for x in a]) for a in track(pattern))
    m = R.meter(k, s)
    assert m["which"] == "fit"
    assert m["T"] == pytest.approx(R.fit_grid(np.concatenate([k, s]))["T"])
    assert np.log2(60 / m["T"] / bpm) == pytest.approx(round(np.log2(60 / m["T"] / bpm)), abs=1e-4)


def test_bar_repeat_known_answers():
    """A steady pattern repeats in full; a two-bar pattern too (two bars later); none at a bar that cuts it."""
    k, s = track(BREAK)
    assert R.bar_repeat(k, s, BEAT) == 1.0
    k2, s2 = track(BREAK, extra=((14, "k", 2), (15, "s", 2)))  # a pickup every other bar: a two-bar pattern
    assert R.bar_repeat(k2, s2, BEAT) == 1.0
    assert R.bar_repeat(k, s, BEAT * 2 / 3) < 0.2


def test_the_adtof_three_halves_lock_on_techno_minimal_emotion_is_undone():
    """Real data: ADTOF's kicks and snares on techno-minimal-emotion (its stored activations) fit 192 BPM, the grid
    the reviewer drew (its suspect map); the human labels are at 128. The bar check gives 128."""
    act = np.load(EDM / "drums_adtof_act" / "techno-minimal-emotion.npz")["act"]
    st = R.stock(act)
    assert 60 / R.fit_grid(list(st[R.KICK]) + list(st[R.SNARE]))["T"] == pytest.approx(192.0, abs=0.1)
    m = R.meter(st[R.KICK], st[R.SNARE])
    assert m["which"] == "x2/3 tempo" and 60 / m["T"] == pytest.approx(128.0, abs=0.05)
    sus = json.loads((EDM / "drums_suspect" / "techno-minimal-emotion.json").read_text())["grid"]
    assert sus["bpm"] == pytest.approx(192.0, abs=0.1)


# --- mutants: each replaces one piece of the real code and must fail a known answer -----------------------------------


def test_mutant_counting_hits_not_onsets_fails_the_trap_case(monkeypatch):
    def by_hits(kicks, snares, s, t0):
        ki, si = R._slot_indices(kicks, t0, s), R._slot_indices(snares, t0, s)
        return int(np.argmax(np.bincount(np.concatenate([ki, si]) % 4, minlength=4)))
    monkeypatch.setattr(R, "beat_phase", by_hits)
    k, s = track(TRAP, extra=((7, "k", 2),))
    assert bar_offset(grid(k, s)["origin_s"]) != pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("off", [1, 2, 3])
def test_mutant_beats_on_t0s_16th_fails_the_off_by_n_cases(monkeypatch, off):
    """The old bar_phase: the four beats from t0, wherever t0's 16th is."""
    monkeypatch.setattr(R, "beat_phase", lambda kicks, snares, s, t0: 0)
    k, s = track(BREAK)
    origin, _, _ = R.bar_phase(k, s, BEAT, ORIGIN + off * STEP, float(k.max()) + 1.0)
    assert bar_offset(origin) != pytest.approx(0.0, abs=1e-9)


def test_mutant_snares_on_2_and_4_without_the_role_fails_the_halftime_case(monkeypatch):
    """The old score: every snare on 2 or 4 counts. One clap a bar then pulls bar 1 a beat off."""
    monkeypatch.setattr(R, "BACKBEAT_MIN", 0.0)
    k, s = track(HALFTIME)
    assert bar_offset(grid(k, s)["origin_s"]) != pytest.approx(0.0, abs=1e-3)


def test_mutant_without_the_entry_tie_break_fails_the_half_bar_case(monkeypatch):
    monkeypatch.setattr(R, "kick_entries", lambda kicks, s: np.array([]))
    k, s = track(FOUR)
    origin, _, _ = R.bar_phase(k, s, BEAT, ORIGIN + 8 * STEP, float(k.max()) + 1.0)
    assert bar_offset(origin) != pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("pattern, swing", [(GROOVE, 0.030), (TRIPLET, 2 / 3 * BEAT / 2 - STEP)], ids=["30ms", "triplet"])
def test_mutant_without_the_three_halves_check_fails_the_swing_cases(monkeypatch, pattern, swing):
    monkeypatch.setattr(R, "REPEAT_MARGIN", 10.0)
    k, s = track(pattern, swing=swing)
    assert grid(k, s)["bpm"] != pytest.approx(BPM, abs=0.01)


def test_mutant_one_bar_lag_only_fails_the_two_bar_case(monkeypatch):
    monkeypatch.setattr(R, "REPEAT_BARS", (1,))
    k2, s2 = track(BREAK, extra=((14, "k", 2), (15, "s", 2)))
    assert R.bar_repeat(k2, s2, BEAT) < 1.0
