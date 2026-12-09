"""Minor-hit candidates (blinky_scoring/minor_seeds.py, scripts/minor_seeds.py): known answers on synthetic audio,
and mutation checks (each mutant replaces one piece of the real rule and must fail a known answer). CI's "Minor
seeds are current" step checks the checked-in files against the script. Needs numpy (CI has it); skips without.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blinky_scoring import minor_seeds as M

SR = M.SR
BEAT = 0.5  # 120 BPM, a 2 s bar
BARS = 8


def burst(x: np.ndarray, t: float, amp: float, kind: str, rng) -> None:
    n = int(0.08 * SR)
    i = round(t * SR)
    env = amp * np.exp(-np.arange(n) / (0.02 * SR))
    if kind == "kick":
        sig = np.sin(2 * np.pi * 60 * np.arange(n) / SR)
    else:  # noise high-passed by a first difference: snare-band energy, little below 150 Hz
        sig = np.diff(rng.standard_normal(n + 1)) / 2
    x[i:i + n] += env * sig[: len(x) - i]


def track(ghost_amp: float = 0.25, quiet_half: float = 1.0):
    """Kicks on 1 and 3, snares on 2 and 4 of every bar; a ghost snare a 16th before the backbeat of bar 2; the
    last four bars' snares (a filter sweep, say) at `quiet_half` of the level."""
    rng = np.random.default_rng(3)
    x = np.zeros(int(BARS * 4 * BEAT * SR) + SR)
    kicks, snares = [], []
    for b in range(BARS):
        t0 = b * 4 * BEAT
        for k in (0, 2):
            kicks.append(t0 + k * BEAT)
            burst(x, t0 + k * BEAT, 0.5, "kick", rng)
        for s in (1, 3):
            amp = 0.5 * (quiet_half if b >= BARS // 2 else 1.0)
            snares.append(t0 + s * BEAT)
            burst(x, t0 + s * BEAT, amp, "snare", rng)
    ghost = 1 * 4 * BEAT + 3 * BEAT - BEAT / 4  # bar 2, a 16th before beat 4
    burst(x, ghost, 0.5 * ghost_amp, "snare", rng)
    snares.append(ghost)
    labels = {"kick": [(round(t, 4), False) for t in kicks], "snare": sorted((round(t, 4), False) for t in snares)}
    return x, labels, round(ghost, 4)


def cands(x, labels, beat=BEAT):
    return [(c["time"], c["type"], tuple(c["why"])) for c in M.seeds(labels, x, beat)["candidates"]]


def test_a_ghost_snare_before_the_backbeat_is_the_only_candidate() -> None:
    x, labels, ghost = track()
    assert cands(x, labels) == [(ghost, "snare", ("quiet", "before_louder"))]
    got = M.seeds(labels, x, BEAT)
    assert got["candidates"][0]["db"] <= -M.QUIET_DB
    assert got["levels"]["snare"]["candidates"] == 1 and got["levels"]["kick"]["candidates"] == 0


def test_a_hit_only_slightly_quieter_is_not_a_candidate() -> None:
    x, labels, _ = track(ghost_amp=0.8)  # -2 dB
    assert cands(x, labels) == []


def test_a_quiet_section_is_compared_with_itself() -> None:
    """The last four bars' snares are all 10 dB down (a filter sweep): none is a ghost of its neighbours."""
    x, labels, ghost = track(quiet_half=10 ** (-10 / 20))
    assert cands(x, labels) == [(ghost, "snare", ("quiet", "before_louder"))]


def test_a_hit_already_marked_minor_is_never_offered_and_not_a_reference() -> None:
    x, labels, ghost = track()
    labels["snare"] = [(t, t == ghost) for t, _ in labels["snare"]]
    assert cands(x, labels) == []


def test_mutants_fail() -> None:
    """Each mutant breaks one piece of the rule and must fail a known answer above."""
    x, labels, ghost = track()
    xq, labels_q, _ = track(quiet_half=10 ** (-10 / 20))
    real = (M.NEIGHBOUR_BARS, M.QUIET_DB, M.PEAK_HALF_S)
    try:
        M.NEIGHBOUR_BARS = 1000  # the track's median, not the neighbours': the quiet section is all candidates
        assert cands(xq, labels_q) != [(ghost, "snare", ("quiet", "before_louder"))]
        M.NEIGHBOUR_BARS = real[0]
        M.QUIET_DB = -6.0  # the sign flipped: louder hits
        assert cands(x, labels) != [(ghost, "snare", ("quiet", "before_louder"))]
        M.QUIET_DB = real[1]
        M.PEAK_HALF_S = 0.3  # a window wide enough to take the backbeat's level: the ghost vanishes
        assert cands(x, labels) != [(ghost, "snare", ("quiet", "before_louder"))]
    finally:
        M.NEIGHBOUR_BARS, M.QUIET_DB, M.PEAK_HALF_S = real
    assert cands(x, labels, beat=0.05) == [(ghost, "snare", ("quiet",))]  # the backbeat is more than a beat away


def test_the_script_reads_minor_flags_and_dumps_one_candidate_per_line() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import json

    import minor_seeds as script

    doc = {"onsets": [{"time": 1.0, "type": "kick"}, {"time": 1.375, "type": "snare", "minor": True},
                      {"time": 1.5, "type": "snare"}]}
    assert script.labelled(doc) == {"kick": [(1.0, False)], "snare": [(1.375, True), (1.5, False)]}
    d = {"schema": 1, "track": "t", "levels": {}, "candidates": [
        {"time": 1.0, "type": "snare", "db": -7.5, "why": ["quiet"]},
        {"time": 2.0, "type": "kick", "db": -9.0, "why": ["quiet", "before_louder"]}]}
    text = script.dump(d)
    assert json.loads(text) == d
    assert '\n  {"time": 1.0, "type": "snare", "db": -7.5, "why": ["quiet"]},\n' in text
    full = {**d, "inputs": {"audio_sha256": "x"}, "params": None}
    assert script.differences(full, full) == []
    moved = {**full, "candidates": [{**d["candidates"][0], "time": 1.001}, d["candidates"][1]]}
    assert script.differences(full, moved) != []


def _script_on(tmp_path: Path, monkeypatch, x, labels):
    """scripts/minor_seeds.py on a one-track corpus in tmp: the synthetic audio for the decode, a fixed beat."""
    from types import SimpleNamespace

    sys.path.insert(0, str(ROOT / "scripts"))
    import minor_seeds as script

    edm = tmp_path / "edm"
    (edm / "drums_human").mkdir(parents=True)
    (edm / "t.mp3").write_bytes(b"synthetic")
    monkeypatch.setattr(script, "decode", lambda mp3: x)
    monkeypatch.setattr(script.S, "grid_of", lambda k, s, dur: (SimpleNamespace(beat_s=BEAT), {"beat_s": BEAT}))
    onsets = sorted(({"time": t, "type": ty} for ty in ("kick", "snare") for t, _ in labels[ty]),
                    key=lambda o: o["time"])
    human = edm / "drums_human" / "t.drums.json"

    def write(minor: set[float]) -> None:
        ons = [{**o, "minor": True} if o["time"] in minor else o for o in onsets]
        human.write_text(json.dumps({"duration": len(x) / SR, "onsets": ons}))

    def run(*argv: str) -> int:
        monkeypatch.setattr(sys, "argv", ["minor_seeds.py", "--edm", str(edm), *argv])
        return script.main()

    return script, edm, write, run


def test_a_minor_flag_makes_the_file_stale_not_a_failure(tmp_path, monkeypatch, capsys) -> None:
    """The owner flags a candidate minor (Q), then takes a flag back: --check calls the file stale, a notice, and
    passes; the labels batch publishes. With the section seeds' fingerprint (kick and snare times only) the flag
    went unseen, the file read as current and --check failed on the changed candidates: that mutant must fail."""
    x, labels, ghost = track()
    script, edm, write, run = _script_on(tmp_path, monkeypatch, x, labels)
    write(set())
    assert run() == 0
    made = json.loads((edm / "minor_seeds" / "t.json").read_text())
    assert [c["time"] for c in made["candidates"]] == [ghost]
    assert run("--check", "--out", str(tmp_path / "check")) == 0  # unchanged: current, compared
    assert "1 candidate files current, 0 stale" in capsys.readouterr().out

    write({ghost})  # flagged: no candidate left, so the file is stale
    assert run("--check", "--out", str(tmp_path / "check")) == 0
    out = capsys.readouterr().out
    assert "minor flags changed" in out and "0 candidate files current, 1 stale" in out

    assert run() == 0  # regenerated with the flag, then the flag taken back: stale again, still a pass
    write(set())
    assert run("--check", "--out", str(tmp_path / "check")) == 0
    assert "0 candidate files current, 1 stale" in capsys.readouterr().out

    assert run() == 0  # made without flags (the same hash either way), then the owner flags the ghost
    write({ghost})
    assert run("--check", "--out", str(tmp_path / "check")) == 0
    assert "0 candidate files current, 1 stale" in capsys.readouterr().out
    # The mutant: the old fingerprint can't see the flag, the file reads as current and the candidates differ.
    monkeypatch.setattr(script, "labels_fingerprint", lambda doc: script.fingerprint(*script.drums(doc)))
    assert run("--check", "--out", str(tmp_path / "check")) == 1
    assert "::error" in capsys.readouterr().out


def test_without_minor_flags_the_fingerprint_is_the_section_seeds() -> None:
    """The files made before any flag stay current: no flag, the same hash as the section seeds'."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import minor_seeds as script

    doc = {"onsets": [{"time": 1.0, "type": "kick"}, {"time": 1.5, "type": "snare"}]}
    flagged = {"onsets": [{"time": 1.0, "type": "kick"}, {"time": 1.5, "type": "snare", "minor": True}]}
    assert script.labels_fingerprint(doc) == script.fingerprint([1.0], [1.5])
    assert script.labels_fingerprint(flagged) != script.labels_fingerprint(doc)
