"""Drum-hit scoring (#294): matching, the metrics, and their plumbing into device runs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from blinky_scoring.drum_scoring import clean_kick_weighted, match_count, score_drums
from blinky_scoring.scoring import format_score_summary, score_device_run
from blinky_scoring.track_discovery import (
    discover_tracks,
    load_ground_truth,
    segment_ground_truth,
)
from blinky_scoring.types import (
    DrumLabels,
    GroundTruth,
    GroundTruthHit,
    TestData,
    TransientEvent,
)

CORPUS = Path(__file__).resolve().parents[1] / "edm"

# A two-bar groove at 120 BPM: kick on 1 and 3, snare on 2 and 4, hats on the off-beats.
KICKS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
SNARES = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
HATS = [1.25, 1.75, 2.25, 2.75, 3.25, 3.75]
LABELS = DrumLabels(KICKS, SNARES, HATS)


def det(times: list[float]) -> list[tuple[float, float]]:
    return [(t, 1.0) for t in times]


def test_match_count_is_one_to_one_and_maximal() -> None:
    assert match_count([1.00, 1.01], [1.0], 0.05) == 1  # two detections, one label
    assert match_count([1.0], [0.98, 1.02], 0.05) == 1  # one detection, two labels
    # Greedy nearest would pair 1.04 with 1.06 and strand 1.0; the maximum matching is 2.
    assert match_count([1.04, 1.10], [1.0, 1.06], 0.05) == 2
    assert match_count([], [1.0], 0.05) == 0


def test_a_drum_only_detector_scores_perfectly_through_a_constant_lag() -> None:
    # 40 ms late throughout: a pipeline delay, removed before scoring.
    s = score_drums(det([t + 0.04 for t in sorted(KICKS + SNARES)]), LABELS, 7.0)
    assert s.lag_ms is not None and abs(s.lag_ms - 40) < 5
    assert s.kick_r50 == 1.0 and s.kick_r30 == 1.0 and s.snare_r50 == 1.0
    assert s.on_drum == 1.0 and s.drum_f == 1.0
    assert s.lone_hat == 0.0


def test_a_hat_detector_is_off_drum() -> None:
    # Fires on every lone hat and nothing else; its lag is given (no drums to estimate it on).
    s = score_drums(det(HATS), LABELS, 7.0, lag_ms=0.0)
    assert s.kick_r50 == 0.0 and s.on_drum == 0.0 and s.drum_f == 0.0
    assert s.lone_hat == 1.0


def test_kicks_only_and_spurious_detections() -> None:
    s = score_drums(det([*KICKS, 0.3, 0.6]), LABELS, 7.0, lag_ms=0.0)
    assert s.kick_r50 == 1.0 and s.snare_r50 == 0.0
    assert math.isclose(s.on_drum, 6 / 8)
    p, r = 6 / 8, 6 / 12
    assert math.isclose(s.drum_f, 2 * p * r / (p + r))
    assert s.provisional == ["snare_r50"]  # snare labels are unreliable until #284


def test_a_silent_detector_scores_zero_not_missing() -> None:
    # Too few detections to estimate a lag: scored at the fallback, never left out, so a
    # tuner can't prefer a value that silences the detector (review of #307).
    for d in ([], det([1.0])):
        s = score_drums(d, LABELS, 7.0)
        assert s.lag_estimated is False
        assert s.kick_r50 <= 1 / 6 and s.drum_f <= 0.2 and s.as_dict()["kickR50"] is not None
    s = score_drums([], LABELS, 7.0)
    assert s.kick_r50 == 0.0 and s.drum_f == 0.0 and s.on_drum == 0.0


def test_a_kick_and_snare_in_unison_are_one_drum_hit() -> None:
    """A snare on a kick (common: trance-infected-vibes has every snare on one) is one hit to a detector that fires
    once: a perfect detector scores drum_f 1, and each class's recall still counts it."""
    from blinky_scoring.drum_scoring import drum_hits

    kicks, snares = [1.0, 2.0, 3.0, 4.0], [2.0, 3.01, 3.5, 4.02]
    assert drum_hits(kicks, snares) == [1.0, 2.0, 3.0, 3.5, 4.0]
    assert drum_hits([1.0, 1.01], []) == [1.0, 1.01]  # two kicks are two hits, however close
    assert drum_hits([1.0, 1.01], [1.02]) == [1.0, 1.01]  # a snare joins the latest hit in reach, once
    assert drum_hits([1.0], [1.031]) == [1.0, 1.031]  # past SAME_HIT_SEC: two hits
    s = score_drums(det(drum_hits(kicks, snares)), DrumLabels(kicks, snares, []), 5.0, lag_ms=0.0)
    assert s.drum_f == 1.0 and s.kick_r50 == 1.0 and s.snare_r50 == 1.0 and s.on_drum == 1.0
    assert s.n_kicks == 4 and s.n_snares == 4  # the label counts are the labels'
    # One detection per label (two on each unison) is a false hit for each second one.
    s = score_drums(det(sorted(kicks + snares)), DrumLabels(kicks, snares, []), 5.0, lag_ms=0.0)
    p, r = 5 / 8, 1.0
    assert math.isclose(s.drum_f, 2 * p * r / (p + r))


def test_empty_labels_are_nan() -> None:
    s = score_drums(det(KICKS), DrumLabels([], [], []), 7.0, lag_ms=0.0)
    assert math.isnan(s.kick_r50) and s.as_dict()["kickR50"] is None


def test_a_zero_length_run_serialises() -> None:
    import json

    json.dumps(score_drums([], LABELS, 0.0).as_dict(), allow_nan=False)


def test_cleaning_needs_two_systems_within_70ms() -> None:
    kw = {
        "onsets": [
            {"time": 1.0, "type": "kick"},
            {"time": 2.0, "type": "kick"},
            {"time": 3.0, "type": "snare"},
        ]
    }
    cons = {
        "onsets": [
            {"time": 1.05, "systems": 3},
            {"time": 2.0, "systems": 1},
            {"time": 3.2, "systems": 5},
        ]
    }
    assert [o["time"] for o in clean_kick_weighted(kw, cons)] == [1.0]


def test_segment_shifts_drum_labels_with_the_seek() -> None:
    gt = GroundTruth(pattern="t", duration_ms=10_000, hits=[], onsets=[], drums=LABELS)
    seg = segment_ground_truth(gt, seek_sec=2.0, duration_ms=2000)
    assert seg.drums is not None
    assert seg.drums.kicks == [0.0, 1.0] and seg.drums.snares == [0.5, 1.5]


def test_the_corpus_has_drum_labels_and_they_load() -> None:
    tracks = discover_tracks(CORPUS)
    assert len(tracks) == 18 and all("drum_labels" in t for t in tracks)
    for t in tracks:
        gt = load_ground_truth(t["ground_truth"], t.get("human_edits"), t["drum_labels"])
        # a complete human review, else ADTOF as is (no consensus cleaning); either may be any size
        assert gt.drums is not None and gt.drums.kicks, t["drum_labels"]
        assert ("/drums_human/" in gt.drums.source or "/drums_adtof/" in gt.drums.source) and gt.drums.dropped == 0


def _write(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return path


def test_drum_label_precedence_human_then_adtof_then_legacy(tmp_path: Path) -> None:
    from blinky_scoring.drum_scoring import drum_label_path

    legacy = tmp_path / "kick_weighted" / "t.kick_weighted.json"
    assert drum_label_path(tmp_path, "t") == legacy  # nothing exists: the legacy path
    adtof = _write(tmp_path / "drums_adtof" / "t.kick_weighted.json", {"onsets": []})
    assert drum_label_path(tmp_path, "t") == adtof
    human = _write(tmp_path / "drums_human" / "t.drums.json", {"complete": False, "onsets": []})
    assert drum_label_path(tmp_path, "t") == adtof  # an unfinished review isn't ground truth
    _write(human, {"complete": True, "onsets": []})
    assert drum_label_path(tmp_path, "t") == human


def _human_track(tmp_path: Path, **over: object) -> Path:
    """Track t: its mp3, ADTOF labels with a hat, and a complete human file for that mp3."""
    import hashlib

    mp3 = tmp_path / "t.mp3"
    mp3.write_bytes(b"ID3 not really audio")
    _write(tmp_path / "drums_adtof" / "t.kick_weighted.json", {"onsets": [
        {"time": 1.0, "type": "kick", "weight": 1.0}, {"time": 1.25, "type": "hihat", "weight": 0.0},
    ]})
    doc = {
        "schema": 1,
        "track": "t",
        "audio_sha256": hashlib.sha256(mp3.read_bytes()).hexdigest(),
        "complete": True,
        "onsets": [{"time": 2.0, "type": "snare"}, {"time": 1.0, "type": "kick"}],
    }
    return _write(tmp_path / "drums_human" / "t.drums.json", doc | over)


def test_human_labels_load_as_is_with_hats_from_adtof(tmp_path: Path) -> None:
    from blinky_scoring.drum_scoring import load_drum_labels

    human = _human_track(tmp_path)
    labels = load_drum_labels(human, tmp_path / "unused.json")
    assert labels.kicks == [1.0] and labels.snares == [2.0] and labels.hats == [1.25]
    _write(human, {"complete": False, "onsets": []})
    with pytest.raises(ValueError, match="not marked complete"):
        load_drum_labels(human, tmp_path / "unused.json")


def test_human_labels_with_section_markers_load_the_same(tmp_path: Path) -> None:
    """Section markers ("sections", "sections_reviewed") ride in the human file: the drum loader ignores them."""
    from blinky_scoring.drum_scoring import drum_label_path, load_drum_labels

    human = _human_track(tmp_path, sections_reviewed=True, notes=[{"text": "x", "range": None}],
                         sections=[{"time": 0.0, "type": "intro"}, {"time": 1.5, "type": "drop"}, {"time": 3.0, "type": None}])
    assert drum_label_path(tmp_path, "t") == human
    labels = load_drum_labels(human, tmp_path / "unused.json")
    assert labels.kicks == [1.0] and labels.snares == [2.0] and labels.hats == [1.25]


def test_human_labels_for_other_audio_are_refused(tmp_path: Path) -> None:
    """Human ground truth is for one mp3 (audio_sha256). If the track's audio changed under it
    (a PR that replaces an mp3 changes no label file, so the label checks don't look), its times
    belong to other audio: refused loudly, never scored against."""
    from blinky_scoring.drum_scoring import load_drum_labels

    human = _human_track(tmp_path)
    (tmp_path / "t.mp3").write_bytes(b"ID3 a re-encoded mp3")
    with pytest.raises(ValueError, match="audio_sha256"):
        load_drum_labels(human, tmp_path / "unused.json")
    (tmp_path / "t.mp3").unlink()
    with pytest.raises(ValueError, match="no audio"):
        load_drum_labels(human, tmp_path / "unused.json")


def test_human_labels_are_for_their_own_track(tmp_path: Path) -> None:
    from blinky_scoring.drum_scoring import load_drum_labels

    human = _human_track(tmp_path, track="other")
    with pytest.raises(ValueError, match="track"):
        load_drum_labels(human, tmp_path / "unused.json")


def test_human_labels_without_their_adtof_hats_raise(tmp_path: Path) -> None:
    """lone_hat needs the ADTOF hats; a missing ADTOF file is a missing label file, not 0 hats."""
    from blinky_scoring.drum_scoring import load_drum_labels

    human = _human_track(tmp_path)
    (tmp_path / "drums_adtof" / "t.kick_weighted.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_drum_labels(human, tmp_path / "unused.json")


def test_label_files_without_onsets_raise(tmp_path: Path) -> None:
    """A human or ADTOF file with no `onsets` field is malformed: refused, never scored as empty truth."""
    from blinky_scoring.drum_scoring import load_drum_labels

    human = _human_track(tmp_path)
    doc = json.loads(human.read_text())
    del doc["onsets"]
    _write(human, doc)
    with pytest.raises(ValueError, match="onsets"):
        load_drum_labels(human, tmp_path / "unused.json")
    adtof = _write(tmp_path / "drums_adtof" / "t.kick_weighted.json", {"model": "x"})
    with pytest.raises(ValueError, match="onsets"):
        load_drum_labels(adtof, tmp_path / "unused.json")
    assert load_drum_labels(_write(adtof, {"onsets": []}), tmp_path / "unused.json").kicks == []  # empty is allowed


def test_adtof_labels_are_not_consensus_cleaned(tmp_path: Path) -> None:
    from blinky_scoring.drum_scoring import load_drum_labels

    adtof = _write(tmp_path / "drums_adtof" / "t.kick_weighted.json", {"onsets": [
        {"time": 1.0, "type": "kick", "weight": 1.0}, {"time": 5.0, "type": "snare", "weight": 1.0},
    ]})
    labels = load_drum_labels(adtof, _write(tmp_path / "c.json", {"onsets": []}))
    assert labels.kicks == [1.0] and labels.snares == [5.0] and labels.dropped == 0


def test_device_runs_report_drums() -> None:
    start = 1_000_000.0
    gt = GroundTruth(
        pattern="t",
        duration_ms=7000,
        hits=[GroundTruthHit(time=t, type="onset", strength=1.0) for t in KICKS + SNARES],
        drums=LABELS,
    )
    data = TestData(
        duration=7000.0,
        start_time=start,
        transients=[
            # 300 ms after the labels: a box run's playback start + speaker + mic + detection.
            TransientEvent(timestamp_ms=start + t * 1000 + 300, type="onset", strength=1.0)
            for t in KICKS
        ],
    )
    summary = format_score_summary(score_device_run(data, start, gt))
    assert summary["drums"]["kickR50"] == 1.0 and summary["drums"]["snareR50"] == 0.0
    assert summary["drums"]["lagSource"] == "estimated"
    assert abs(summary["drums"]["lagMs"] - 300) < 5 and not summary["drums"]["lagAmbiguous"]
    no_drums = GroundTruth(pattern="t", duration_ms=7000, hits=gt.hits)
    assert format_score_summary(score_device_run(data, start, no_drums))["drums"] is None


# --- minor hits: the owner's don't-care set (2026-12-08) -------------------------------------------------

def _dc_problems(fn) -> list[str]:
    """What's wrong with a don't-care matcher `fn(est, ref, dont_care, tol) -> DontCareMatch`: the semantics
    the owner set. Run on match_dont_care (none) and on mutants (each must show some)."""
    from blinky_scoring.drum_scoring import DontCareMatch  # noqa: F401  (the shape fn returns)

    bad = []
    # A detection on a minor hit is neither TP nor FP.
    m = fn([1.0, 2.0], [1.0], [2.0], 0.05)
    if (m.tp, m.on_minor, m.fp, m.fn) != (1, 1, 0, 0):
        bad.append(f"a detection on a minor hit: {m}")
    # A missed minor hit is not a miss (FN).
    m = fn([1.0], [1.0], [2.0], 0.05)
    if (m.tp, m.on_minor, m.fp, m.fn) != (1, 0, 0, 0):
        bad.append(f"a missed minor hit: {m}")
    # A minor hit within tolerance of a real hit doesn't steal the real hit's detection: the ghost at 0.97
    # is nearer the only detection (0.98) than the real snare at 1.02, but the real one gets it.
    m = fn([0.98], [1.02], [0.97], 0.05)
    if (m.tp, m.on_minor, m.fp, m.fn) != (1, 0, 0, 0):
        bad.append(f"a minor hit beside a real one: {m}")
    # Two detections, a real hit and a ghost beside it: one each.
    m = fn([0.96, 1.01], [1.0], [0.95], 0.05)
    if (m.tp, m.on_minor, m.fp, m.fn) != (1, 1, 0, 0):
        bad.append(f"a real and a minor hit, two detections: {m}")
    # One-to-one: two detections on one minor hit are one on it and one FP.
    m = fn([2.0, 2.01], [], [2.0], 0.05)
    if (m.tp, m.on_minor, m.fp, m.fn) != (0, 1, 1, 0):
        bad.append(f"two detections on one minor hit: {m}")
    # Out of tolerance is an ordinary FP.
    m = fn([2.2], [], [2.0], 0.05)
    if (m.tp, m.on_minor, m.fp, m.fn) != (0, 0, 1, 0):
        bad.append(f"a detection far from a minor hit: {m}")
    return bad


def test_dont_care_matching_has_the_owners_semantics() -> None:
    from blinky_scoring.drum_scoring import match_dont_care

    assert _dc_problems(match_dont_care) == []


def test_dont_care_mutants_fail() -> None:
    """Mutation checks: a matcher that treats minor hits as truth, one that calls a detection on a minor hit
    a false positive, and one that matches the minor hits first must each fail the semantics test."""
    from blinky_scoring.drum_scoring import DontCareMatch, match_count, match_dont_care

    def minor_as_truth(est, ref, dc, tol):
        return match_dont_care(est, sorted(ref + dc), [], tol)

    def minor_match_is_fp(est, ref, dc, tol):
        m = match_dont_care(est, ref, dc, tol)
        return DontCareMatch(m.tp, 0, m.fp + m.on_minor, m.fn, m.n_minor)

    def minor_first(est, ref, dc, tol):  # the minor hits take their detections before the truth does
        on = match_count(est, dc, tol)
        tp = match_count(est, sorted(ref + dc), tol) - on
        return DontCareMatch(tp, on, len(est) - tp - on, len(ref) - tp, len(dc))

    for mutant in (minor_as_truth, minor_match_is_fp, minor_first):
        assert _dc_problems(mutant), mutant.__name__


def test_without_minor_hits_dont_care_matching_is_match_count() -> None:
    import random

    from blinky_scoring.drum_scoring import match_dont_care

    rng = random.Random(7)
    for _ in range(300):
        est = sorted(round(rng.uniform(0, 5), 3) for _ in range(rng.randint(0, 30)))
        ref = sorted(round(rng.uniform(0, 5), 3) for _ in range(rng.randint(0, 30)))
        n = match_count(est, ref, 0.05)
        m = match_dont_care(est, ref, [], 0.05)
        assert (m.tp, m.on_minor, m.fp, m.fn) == (n, 0, len(est) - n, len(ref) - n)


def test_scores_without_minor_flags_are_unchanged() -> None:
    """No minor hits: as_dict is exactly what it was (no new keys, the same numbers)."""
    dets = det([*KICKS, 0.3, 0.6, 1.26, 3.74])
    for lag in (0.0, None):
        old = score_drums(dets, LABELS, 7.0, lag_ms=lag).as_dict()
        new = score_drums(dets, DrumLabels(KICKS, SNARES, HATS, minor_kicks=[], minor_snares=[]), 7.0, lag_ms=lag).as_dict()
        assert json.dumps(old) == json.dumps(new)
        assert "minorR50" not in new and "minorHits" not in new


def test_detections_on_minor_hits_count_either_way_never() -> None:
    """A ghost snare before each real snare: removed from the truth, a detection on it is neither a hit nor a
    false positive, and a missed one isn't a miss."""
    ghosts = [t - 0.125 for t in SNARES]
    labels = DrumLabels(KICKS, SNARES, HATS, minor_snares=ghosts)
    assert labels.minor == sorted(ghosts)
    base = score_drums(det(KICKS + SNARES), labels, 7.0, lag_ms=0.0)
    on_ghosts = score_drums(det(KICKS + SNARES + ghosts), labels, 7.0, lag_ms=0.0)
    for s in (base, on_ghosts):
        assert s.kick_r50 == 1.0 and s.snare_r50 == 1.0 and s.on_drum == 1.0 and s.drum_f == 1.0
        assert s.n_snares == len(SNARES) and s.n_minor == len(ghosts)
    assert base.minor_r50 == 0.0 and on_ghosts.minor_r50 == 1.0  # the diagnostic: lower is better
    d = on_ghosts.as_dict()
    assert d["minorHits"] == 6 and d["onMinor"] == 6 and d["minorR50"] == 1.0
    # The same detections against labels that call the ghosts truth, or ignore them, score differently.
    as_truth = score_drums(det(KICKS + SNARES), DrumLabels(KICKS, sorted(SNARES + ghosts), HATS), 7.0, lag_ms=0.0)
    assert as_truth.snare_r50 < 1.0
    as_fp = score_drums(det(KICKS + SNARES + ghosts), LABELS, 7.0, lag_ms=0.0)
    assert as_fp.on_drum < 1.0 and as_fp.drum_f < 1.0


def test_minor_hits_ride_through_a_segment() -> None:
    labels = DrumLabels(KICKS, SNARES, HATS, minor_snares=[1.4, 5.4])
    gt = GroundTruth(pattern="t", duration_ms=10_000, hits=[], onsets=[], drums=labels)
    seg = segment_ground_truth(gt, seek_sec=1.0, duration_ms=2000)
    assert seg.drums is not None and seg.drums.minor_snares == [pytest.approx(0.4)] and seg.drums.minor_kicks == []


def test_human_minor_hits_load_as_a_dont_care_set(tmp_path: Path) -> None:
    from blinky_scoring.drum_scoring import load_drum_labels

    human = _human_track(tmp_path, onsets=[
        {"time": 1.0, "type": "kick"}, {"time": 1.4, "type": "kick", "minor": True},
        {"time": 1.875, "type": "snare", "minor": True}, {"time": 2.0, "type": "snare"},
    ])
    labels = load_drum_labels(human, tmp_path / "unused.json")
    assert labels.kicks == [1.0] and labels.snares == [2.0] and labels.hats == [1.25]
    assert labels.minor_kicks == [1.4] and labels.minor_snares == [1.875] and labels.minor == [1.4, 1.875]
    plain = load_drum_labels(_human_track(tmp_path), tmp_path / "unused.json")
    assert plain.minor_kicks == [] and plain.minor_snares == [] and plain.minor == []


def test_dont_care_matching_is_the_best_truth_first_matching() -> None:
    """Against brute force on small random cases: the most truth hits matched, then the most minor hits."""
    import itertools
    import random

    from blinky_scoring.drum_scoring import match_dont_care

    def brute(est, ref, dc, tol):
        targets = [(t, 1) for t in ref] + [(t, 0) for t in dc]
        best = (0, 0)
        for perm in itertools.permutations(range(len(targets) + len(est)), len(est)):
            got = [targets[j] for i, j in enumerate(perm) if j < len(targets) and abs(est[i] - targets[j][0]) <= tol]
            best = max(best, (sum(k for _, k in got), sum(1 - k for _, k in got)))
        return best

    rng = random.Random(11)
    for _ in range(150):
        pts = lambda n: sorted(round(rng.uniform(0, 0.3), 2) for _ in range(n))
        est, ref, dc = pts(rng.randint(0, 4)), pts(rng.randint(0, 3)), pts(rng.randint(0, 3))
        m = match_dont_care(est, ref, dc, 0.045)  # off the 10 ms lattice: no float ties at the window's edge
        assert (m.tp, m.on_minor) == brute(est, ref, dc, 0.045), (est, ref, dc)
