"""blinky_scoring.adtof_adapt: the per-track adaptation the training labels use."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from blinky_scoring import adtof_adapt as A  # noqa: E402
from blinky_scoring import adtof_refine as R  # noqa: E402

EDM = ROOT / "edm"


def test_hit_sound_is_drum_review_diffs_sound() -> None:
    import drum_review_diff as D

    rng = np.random.default_rng(1)
    y = (rng.standard_normal(3 * A.SR) * np.linspace(0.01, 1.0, 3 * A.SR)).astype(np.float32)
    for t in (0.5, 1.234, 2.0):
        want = D.sound(y, t)
        assert want is not None
        assert np.allclose(A.hit_sound(y, t), [want["attack_db"], want["prominence_db"], want["crack"], want["low"]])


def test_the_frozen_model_loads_and_has_both_variants() -> None:
    m = A.load_model()
    assert m["features"] == list(A.FEATURES)
    for v in A.VARIANTS:
        for cls in ("kick", "snare"):
            assert len(m[v][cls]["w"]) == len(A.FEATURES) + 1
    # Fitted on complete reviews only (owner, 2026-12-02: unreviewed tracks are never ground truth).
    for stem in m["fitted"]["on"]:
        assert json.loads((EDM / "drums_human" / f"{stem}.drums.json").read_text())["complete"] is True


def test_a_model_for_other_features_is_refused(tmp_path: Path) -> None:
    m = A.load_model()
    m["features"] = m["features"][:-1]
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="refit"):
        A.load_model(p)


def _clip(stem: str, o: float) -> np.ndarray:
    act = np.load(EDM / "drums_adtof_act" / f"{stem}.npz")["act"]
    return act[int(o * R.FPS):int((o + 30) * R.FPS)]


def test_label_takes_kicks_from_the_teacher_and_snares_by_the_gate() -> None:
    model, methods = A.load_model(), set()
    for stem in ("dubstep-edm-halftime", "dnb-liquid-jungle"):  # the first fails the gate, the second passes
        act = np.load(EDM / "drums_adtof_act" / f"{stem}.npz")["act"]
        y = np.zeros(int(len(act) / R.FPS * A.SR), np.float32)  # silent: the decision still follows the method
        out, ref = A.label(act, y, None, model), R.refine(act)
        te = A.teacher(A.segment(act, y, None), model)
        assert np.allclose(out["labels"]["kick"], np.sort(te["kick"]))
        snare = ref["labels"]["snare"] if ref["gated"] else np.sort(te["snare"])
        assert out["method"] == ("v2" if ref["gated"] else "teacher")
        assert np.allclose(out["labels"]["snare"], snare)
        # The recorded changes turn ADTOF's hits into the labels.
        for cls, i in (("kick", R.KICK), ("snare", R.SNARE)):
            ch = [c for c in out["changes"] if c["type"] == cls]
            n = {k: sum(c["change"] == k for c in ch) for k in ("added", "removed")}
            if cls == "kick" or out["method"] == "teacher":
                assert len(R.stock(act)[i]) + n["added"] - n["removed"] == len(out["labels"][cls])
        methods.add(out["method"])
    assert methods == {"v2", "teacher"}


def test_label_keeps_adtof_without_a_grid() -> None:
    act = np.zeros((3000, 5), np.float32)
    act[100, R.KICK] = act[2000, R.SNARE] = 0.9  # two hits: no grid
    out = A.label(act, np.zeros(30 * A.SR, np.float32), None, A.load_model())
    assert out["method"] == "stock" and out["grid"] is None
    assert np.allclose(out["labels"]["snare"], R.stock(act)[R.SNARE])


def test_each_track_is_decided_by_a_teacher_that_never_saw_it() -> None:
    import adtof_adapt as S

    songs = {t: {"track": t, "seg": {"id": t}, "human": {"t": t}} for t in "abc"}
    seen: list[tuple[str, set[str]]] = []

    def fake_train(segs, humans):
        return {h["t"] for h in humans}

    for track, fitted_on in S.loto(songs, fake_train):
        seen.append((track, fitted_on))
    assert seen == [("a", {"b", "c"}), ("b", {"a", "c"}), ("c", {"a", "b"})]


def test_candidates_dont_chain_into_one_group() -> None:
    proc = np.zeros((200, 5), np.float32)
    for i, f in enumerate((100, 103, 106, 109)):  # 30 ms apart, the first strongest
        proc[f, R.KICK] = 1.0 - 0.1 * i
    # Each group spans at most 30 ms: {100, 103} and {106, 109}, the strongest of each. Chained on
    # adjacent gaps, all four would be one candidate (100) and the hit at 109 would lose its coverage.
    assert A.candidates(proc).tolist() == [100, 106]


def test_the_stem_free_view_is_what_label_sees_without_a_stem() -> None:
    clip = _clip("dubstep-edm-halftime", 0.0)
    y = np.zeros(30 * A.SR, np.float32)
    real = A.segment(clip, y, None)
    stems = {c: R.stock(clip)[i] for c, i in (("kick", R.KICK), ("snare", R.SNARE), ("hihat", R.HIHAT))}
    as_if = A.without_stem(A.segment(clip, y, stems))
    assert np.array_equal(A.design(real), A.design(as_if))
