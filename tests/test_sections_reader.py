"""The section reader for studies (blinky_scoring/sections.py): blinky-firmware
docs/COUPLED_RHYTHM_PLAN_2026_12.md §4.20's L0 reader cases and its mutation check.

Section starts come only from human files with ``"sections_reviewed": true``. A track whose sections
aren't reviewed is skipped and listed, never scored, even when it has markers or seeds: no silent
fallback. Standard library.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blinky_scoring import sections as R  # noqa: E402
from blinky_scoring.sections import SectionStart  # noqa: E402

TYPELESS = [{"time": 0.0, "type": None}, {"time": 30.4615, "type": None}, {"time": 60.9231, "type": None}]


def corpus(tmp_path: Path) -> Path:
    """Four tracks: reviewed without types, not reviewed (markers and seeds), seeds only, no human file."""
    edm = tmp_path / "edm"
    (edm / "drums_human").mkdir(parents=True)
    (edm / "section_seeds").mkdir()
    for stem in ("reviewed", "draft", "seeded", "unlabelled"):
        (edm / f"{stem}.mp3").write_bytes(b"")

    def human(stem, **extra):
        doc = {"schema": 1, "track": stem, "duration": 120.0, "complete": True, "onsets": [], **extra}
        (edm / "drums_human" / f"{stem}.drums.json").write_text(json.dumps(doc))

    def seeds(stem):
        doc = {"schema": 1, "track": stem, "seeds": [{"time": 15.0, "bar": 9, "type": "drop", "why": ["kicks"]}]}
        (edm / "section_seeds" / f"{stem}.json").write_text(json.dumps(doc))

    human("reviewed", sections_reviewed=True, sections=TYPELESS)
    human("draft", sections_reviewed=False, sections=[{"time": 15.0, "type": "drop"}])
    human("seeded")
    for stem in ("reviewed", "draft", "seeded"):
        seeds(stem)
    return edm


def test_reviewed_typeless_starts_are_its_starts(tmp_path):
    starts, _ = R.load_reviewed_sections(corpus(tmp_path))
    assert starts == {"reviewed": [SectionStart(0.0, None), SectionStart(30.4615, None), SectionStart(60.9231, None)]}


def test_unreviewed_and_seeds_only_tracks_are_skipped_and_listed(tmp_path):
    starts, skipped = R.load_reviewed_sections(corpus(tmp_path))
    assert set(starts) == {"reviewed"}
    assert dict(skipped) == {"draft": "sections not reviewed (1 marker so far)",
                             "seeded": "sections not reviewed (0 markers so far)",
                             "unlabelled": "no human label file"}


def test_reviewed_with_no_markers_has_no_starts(tmp_path):
    edm = corpus(tmp_path)
    p = edm / "drums_human" / "seeded.drums.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "sections_reviewed": True}))
    starts, _ = R.load_reviewed_sections(edm)
    assert starts["seeded"] == []


def test_typed_starts_keep_their_types():
    doc = {"sections_reviewed": True, "sections": [{"time": 0.0, "type": "intro"}, {"time": 45.6923, "type": "build"},
                                                     {"time": 60.9231, "type": None}]}
    assert R.reviewed_starts(doc) == [SectionStart(0.0, "intro"), SectionStart(45.6923, "build"),
                                      SectionStart(60.9231, None)]


@pytest.mark.parametrize("doc", [
    {"sections_reviewed": "yes", "sections": []},
    {"sections_reviewed": True, "sections": {}},
    {"sections_reviewed": True, "sections": [{"time": 1.0}]},
    {"sections_reviewed": True, "sections": [{"time": 1.0, "type": "chorus"}]},
    {"sections_reviewed": True, "sections": [{"time": -1.0, "type": None}]},
    {"sections_reviewed": True, "sections": [{"time": 2.0, "type": None}, {"time": 1.0, "type": None}]},
])
def test_malformed_markers_raise(doc):
    with pytest.raises(ValueError):
        R.reviewed_starts(doc)


def test_no_tracks_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        R.load_reviewed_sections(tmp_path)


def test_mutant_falling_back_to_seeds_fails_the_skip_case(tmp_path, monkeypatch):
    """A reader that takes a track's seeds when the owner hasn't reviewed its markers."""
    real = R.reviewed_starts
    seeds_dir = tmp_path / "edm" / "section_seeds"

    def fallback(doc, name="label file"):
        got = real(doc, name)
        if got is None:
            p = seeds_dir / name.replace(R.HUMAN_SUFFIX, ".json")
            if p.is_file():
                return [SectionStart(s["time"], s["type"]) for s in json.loads(p.read_text())["seeds"]]
        return got
    monkeypatch.setattr(R, "reviewed_starts", fallback)
    with pytest.raises(AssertionError):
        test_unreviewed_and_seeds_only_tracks_are_skipped_and_listed(tmp_path)
