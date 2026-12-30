"""training/: songs whose audio isn't in the repo. The label checks, the sync and the builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "labels"))
sys.path.insert(0, str(ROOT / "scripts"))
import labelcheck as lc  # noqa: E402
import sync  # noqa: E402
import training_review as T  # noqa: E402

SHA = "a" * 64
PATH = "training/drums_human/fma-1.drums.json"


def human(**over) -> str:
    doc = {"schema": 1, "track": "fma-1", "audio_sha256": SHA, "duration": 10.0, "started_from": {"source": "drums_adtof"},
           "reviewed_ranges": [[2.0, 4.0]], "complete": False, "onsets": [{"time": 2.5, "type": "kick"}],
           "updated": "2026-12-30T00:00:00+00:00"}
    return lc.dumps_doc({**doc, **over})


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "edm").mkdir()
    (tmp_path / "edm" / "a.mp3").write_bytes(b"x")
    T.write(tmp_path / "training" / "track_manifest.json", {"_comment": "c", "fma-1": {"audio_sha256": SHA, "duration": 10.0}})
    return tmp_path


def test_a_training_song_is_known_by_its_manifest(repo):
    assert lc.tracks(repo / "training") == {"fma-1": SHA} and lc.tracks(repo / "edm") == {"a": None}
    export = {"ready": True, "tracks": {PATH: human()}}
    assert sync.validate(export, repo) == (True, {PATH: human()}, [])


@pytest.mark.parametrize(("path", "text", "why"), [
    (PATH, human(audio_sha256="b" * 64), "audio"),  # labels made on another recording
    (PATH, human(duration=30.0), "duration"),
    ("training/drums_human/a.drums.json", human(track="a"), "not <set>"),  # an edm/ track isn't a training song
    ("edm/drums_human/fma-1.drums.json", human(), "not <set>"),
    ("other/drums_human/fma-1.drums.json", human(), "not <set>")])
def test_a_wrong_file_is_refused(repo, path, text, why):
    _, good, problems = sync.validate({"ready": True, "tracks": {path: text}}, repo)
    assert good == {} and why in problems[0]


def test_the_repos_own_training_files_are_complete():
    out = ROOT / "training"
    for name in lc.tracks(out):
        assert not (out / f"{name}.mp3").exists()
        for d, suffix in (("drums_adtof", ".kick_weighted.json"), ("drums_adtof_stem", ".kick_weighted.json"), ("drums_suspect", ".json")):
            assert (out / d / f"{name}{suffix}").is_file(), (d, name)
    assert not set(lc.tracks(out)) & set(lc.tracks(ROOT / "edm"))


def test_the_builder_writes_the_seed_and_the_stem_and_keeps_a_reviewed_song(tmp_path):
    act = np.zeros((1000, 5), np.float16)
    stem = act.copy()
    stem[300, 1] = 0.9  # one snare on the stem
    np.savez(tmp_path / "fma-1.act.npz", act=act, stem_act=stem)
    ref = {k: None for k in ("rule", "method", "gated", "grid", "changed_share", "flags")}
    onsets = [{"time": 1.0, "type": "kick", "weight": 1.0}]
    T.write(tmp_path / "fma-1.kick_weighted.json", {"source": "adtof", "generator": {"version": 4}, "onsets": onsets, "refinement": ref})
    out, m = tmp_path / "training", {}
    song = {"song": "fma-1", "sha256": SHA, "duration": 10, "style": "dnb", "title": None}
    T.add(song, tmp_path, out, m)
    assert m == {"fma-1": {"audio_sha256": SHA, "duration": 10.0, "style": "dnb"}}
    assert json.loads((out / "drums_adtof" / "fma-1.kick_weighted.json").read_text())["onsets"] == onsets
    got = json.loads((out / "drums_adtof_stem" / "fma-1.kick_weighted.json").read_text())["onsets"]
    assert [o["type"] for o in got] == ["snare"] and abs(got[0]["time"] - 3.0) < 0.02
    T.write(out / "drums_human" / "fma-1.drums.json", {})
    with pytest.raises(SystemExit, match="human review"):
        T.add(song, tmp_path, out, m)
