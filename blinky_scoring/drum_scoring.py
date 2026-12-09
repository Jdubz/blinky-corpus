"""Drum-hit scoring: the primary metric for the onset detector (#294, CLAUDE.md).

The firmware detects kicks and snares; hats and other changes are false positives. All-onset
F1 scored 0.68 while the hat looked "almost entirely random" (#280), so a run is scored on:

  kick_r50, kick_r30  share of kicks with a detection within +-50 / +-30 ms
  snare_r50           share of snares with a detection within +-50 ms (PROVISIONAL until #284)
  on_drum             share of detections within +-50 ms of a kick or snare
  drum_f              F1 of detections against the drum hits (kicks + snares, a kick and a snare in unison
                      one hit: `drum_hits`) at +-50 ms
  lone_hat            share of lone hats (no kick or snare within 50 ms) that fired a detection
  det_per_s           detections per second
  minor_r50           diagnostic only (lower is better): share of the owner's minor hits that got a detection
                      (present only when the labels flag some; never part of any objective)

Matching is one-to-one. A constant per-run lag is removed first, as the #280 study did, so a
fixed pipeline delay isn't scored as misses: the caller's measured lag, else one searched for
against the kick + snare labels within a window of lags the rig can produce, else the caller's
fallback (`lag.py` has the method and its sources). Where it came from is in the score
(`lagSource`, with the evidence: `lagMatches`, `lagRunnerUpMs`, `lagAmbiguous`, `lagNote`).

Labels, best first (`drum_label_path`):
  1. `edm/drums_human/<stem>.drums.json` marked complete: hand-curated ground truth (#4),
     used as is. Loading it raises if its `audio_sha256` isn't the track's mp3 (the times would
     be another recording's) or its `track` isn't the file's.
  2. `edm/drums_adtof/<stem>.kick_weighted.json`: ADTOF (synthetic kick F1 0.93, snare 1.00),
     used as is. The consensus cleaning below was built for the band generator's false
     positives; applied to ADTOF it would drop real hits the onset consensus misses.
  3. `edm/kick_weighted/` (the band-onset generator, legacy) cleaned by
     `ml-training/scripts/clean_kick_weighted.py`'s rule: an onset is kept only if a full-mix
     consensus onset backed by >= 2 systems lies within 70 ms. `ml-training/tests/
     test_drum_label_sync.py` checks this copy of the rule against that script.
A human file's hats (not curated) come from the ADTOF file, for `lone_hat`; that file must exist.

Minor hits (owner-decided 2026-12-08). A human file's onset may carry `"minor": true`: a real kick or snare
the owner marked musically unimportant (a ghost snare, say), like PASCAL VOC's "difficult" flag. It keeps its
type and time, but it isn't truth: `load_drum_labels` leaves it out of `kicks`/`snares` and returns it in
`minor_kicks`/`minor_snares`, a don't-care set. `match_dont_care` scores against both: the detections are
matched one-to-one to the truth first (as many as can be); the ones left over are matched (same tolerance,
one-to-one) to the minor hits, and those are neither hits nor false positives; a minor hit left undetected
is not a miss.
`minor_r50` reports how often detections land on minor hits, a diagnostic that never decides anything. With
no minor flags every score is exactly what it was before.

Pure Python: blinky-server doesn't depend on numpy.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .lag import FALLBACK, SIMULATED, LagEstimate, LagSearch, estimate_lag
from .types import DrumLabels

CLEAN_TOLERANCE_SEC = 0.070
CLEAN_MIN_SYSTEMS = 2
DRUM_TOL_SEC = 0.050
TIGHT_TOL_SEC = 0.030
LONE_HAT_SEC = 0.050
SAME_HIT_SEC = 0.030  # a kick and a snare this close are one drum hit to a detector (one onset)


@dataclass
class DrumScore:
    kick_r50: float
    kick_r30: float
    snare_r50: float
    on_drum: float
    drum_f: float
    lone_hat: float
    det_per_s: float
    lag_ms: float | None
    n_kicks: int
    n_snares: int
    n_detections: int
    # False when the lag couldn't be measured or estimated (too few detections near a label)
    # and the caller's fallback was used (`lag.source == "fallback"`). The run is still
    # scored: a silent detector scores 0.
    lag_estimated: bool = True
    provisional: list[str] = field(default_factory=lambda: ["snare_r50"])
    lag: LagEstimate | None = None  # where lag_ms came from, and the evidence for it
    # The owner's minor hits (don't-care): how many, and how many got a detection (one-to-one, from the
    # detections the real hits left over). Diagnostic only, lower is better; minor_r50 is NaN without any.
    n_minor: int = 0
    n_on_minor: int = 0
    minor_r50: float = float("nan")

    def as_dict(self) -> dict[str, Any]:
        def r(x: float) -> float | None:
            return None if math.isnan(x) else round(x, 4)

        out: dict[str, Any] = {
            "kickR50": r(self.kick_r50),
            "kickR30": r(self.kick_r30),
            "snareR50": r(self.snare_r50),
            "onDrum": r(self.on_drum),
            "drumF": r(self.drum_f),
            "loneHat": r(self.lone_hat),
            "detPerSec": r(self.det_per_s),
            "lagMs": None
            if self.lag_ms is None or math.isnan(self.lag_ms)
            else round(self.lag_ms, 1),
            "kicks": self.n_kicks,
            "snares": self.n_snares,
            "detections": self.n_detections,
            "lagEstimated": self.lag_estimated,
            "provisional": self.provisional,
        }
        if self.lag is not None:
            out.update({k: v for k, v in self.lag.as_dict().items() if k != "lagMs"})
        if self.n_minor:  # only when the labels flag minor hits: every other score is unchanged
            out.update({"minorHits": self.n_minor, "onMinor": self.n_on_minor, "minorR50": r(self.minor_r50)})
        return out


def clean_kick_weighted(kw: dict[str, Any], consensus: dict[str, Any]) -> list[dict[str, Any]]:
    """The kept `kick_weighted` onsets (see the module docstring for the rule)."""
    supported = sorted(
        o["time"] for o in consensus.get("onsets", []) if o.get("systems", 1) >= CLEAN_MIN_SYSTEMS
    )
    if not supported:
        raise ValueError(f"no consensus onsets backed by >= {CLEAN_MIN_SYSTEMS} systems")
    kept = []
    for o in kw.get("onsets", []):
        i = bisect.bisect_left(supported, o["time"])
        near = [abs(supported[j] - o["time"]) for j in (i - 1, i) if 0 <= j < len(supported)]
        if near and min(near) <= CLEAN_TOLERANCE_SEC:
            kept.append(o)
    return kept


HUMAN_DIR = "drums_human"
ADTOF_DIR = "drums_adtof"
LEGACY_DIR = "kick_weighted"


def _human_path(corpus_dir: Path, stem: str) -> Path:
    return corpus_dir / HUMAN_DIR / f"{stem}.drums.json"


def _adtof_path(corpus_dir: Path, stem: str) -> Path:
    return corpus_dir / ADTOF_DIR / f"{stem}.kick_weighted.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _human_complete(path: Path) -> bool:
    return path.is_file() and json.loads(path.read_text()).get("complete") is True


def drum_label_path(corpus_dir: Path, stem: str) -> Path:
    """The best drum labels for a track: complete human ground truth, else ADTOF, else the
    legacy band-generator file (which may not exist; callers check)."""
    human = _human_path(corpus_dir, stem)
    if _human_complete(human):
        return human
    adtof = _adtof_path(corpus_dir, stem)
    if adtof.is_file():
        return adtof
    return corpus_dir / LEGACY_DIR / f"{stem}.kick_weighted.json"


def load_drum_labels(kw_path: Path, consensus_path: Path) -> DrumLabels:
    """Load the labels at ``kw_path`` (any of the three kinds ``drum_label_path`` returns)."""
    data = json.loads(kw_path.read_text())
    if kw_path.parent.name == HUMAN_DIR:
        if data.get("complete") is not True:
            raise ValueError(f"{kw_path}: human drum labels are not marked complete")
        corpus_dir = kw_path.parent.parent
        stem = kw_path.name.removesuffix(".drums.json")
        if data.get("track") != stem:
            raise ValueError(f"{kw_path}: track is {data.get('track')!r}, not {stem!r}")
        # The times are for one mp3. A PR that replaces it changes no label file, so the label
        # checks (tools/labels/labelcheck.py) don't see it: refuse them here rather than score
        # a run against another recording's hits.
        audio = corpus_dir / f"{stem}.mp3"
        if not audio.is_file():
            raise ValueError(f"{kw_path}: no audio {audio} to check its audio_sha256 against")
        if data.get("audio_sha256") != _sha256(audio):
            raise ValueError(f"{kw_path}: audio_sha256 doesn't match {audio}: the labels are for "
                             "other audio")
        if "onsets" not in data:  # malformed, never empty truth
            raise ValueError(f"{kw_path}: human drum labels have no 'onsets'")
        onsets = data["onsets"]

        def human(kind: str, minor: bool) -> list[float]:
            return sorted(o["time"] for o in onsets if o["type"] == kind and (o.get("minor") is True) == minor)

        # Hats aren't curated: the ADTOF file's (lone_hat). It must exist (CI checks every track).
        hats = sorted(
            o["time"]
            for o in json.loads(_adtof_path(corpus_dir, stem).read_text()).get("onsets", [])
            if o["type"] == "hihat"
        )
        # Minor hits (the owner's "minor": true) are a don't-care set, not truth (module docstring).
        return DrumLabels(
            human("kick", False),
            human("snare", False),
            hats,
            source=str(kw_path),
            minor_kicks=human("kick", True),
            minor_snares=human("snare", True),
        )
    if data.get("skipped"):
        raise ValueError(f"{kw_path}: drum labels marked skipped (separation failed upstream)")
    if kw_path.parent.name == ADTOF_DIR:
        if "onsets" not in data:
            raise ValueError(f"{kw_path}: ADTOF drum labels have no 'onsets'")
        kept = data["onsets"]
    else:
        kept = clean_kick_weighted(data, json.loads(consensus_path.read_text()))

    def times(kind: str) -> list[float]:
        return sorted(o["time"] for o in kept if o["type"] == kind)

    return DrumLabels(
        times("kick"),
        times("snare"),
        times("hihat"),
        source=str(kw_path),
        dropped=len(data.get("onsets", [])) - len(kept),
    )


def match_count(est: list[float], ref: list[float], tol: float) -> int:
    """Size of the maximum one-to-one matching between two sorted lists within +-tol. For
    events on a line with equal windows, greedy in time order is optimal."""
    j = n = 0
    for r in ref:
        while j < len(est) and est[j] < r - tol:
            j += 1
        if j < len(est) and est[j] <= r + tol:
            n += 1
            j += 1
    return n


@dataclass(frozen=True)
class DontCareMatch:
    """Detections (or predictions) against truth plus a don't-care set (the owner's minor hits).

    tp        detections matched one-to-one to the truth
    on_minor  of the detections left over, those matched one-to-one to a don't-care hit: neither TP nor FP
    fp        every other detection
    fn        truth left unmatched (an undetected don't-care hit is never a miss)
    The truth is matched first, so a don't-care hit beside a real one never takes the real one's detection."""

    tp: int
    on_minor: int
    fp: int
    fn: int
    n_minor: int

    @property
    def precision(self) -> float:
        """tp / (tp + fp); NaN when every detection landed on a don't-care hit or there were none."""
        n = self.tp + self.fp
        return self.tp / n if n else float("nan")

    @property
    def recall(self) -> float:
        n = self.tp + self.fn
        return self.tp / n if n else float("nan")

    @property
    def minor_rate(self) -> float:
        """Share of the don't-care hits that got a detection: diagnostic only, lower is better."""
        return self.on_minor / self.n_minor if self.n_minor else float("nan")


def match_dont_care(est: list[float], ref: list[float], dont_care: list[float], tol: float) -> DontCareMatch:
    """Score sorted detections `est` against sorted truth `ref` with a sorted don't-care set (minor hits),
    one-to-one within +-tol. The truth comes first: as many truth hits as can be matched are (match_count),
    then as many of the detections left over as can be are matched to don't-care hits. Both at once: a
    maximum matching of `est` against truth + don't-care always contains a maximum matching against the
    truth alone (Mendelsohn-Dulmage), so `on_minor` is the difference of the two counts, and a don't-care
    hit beside a real one never takes the real one's detection. With an empty `dont_care` it is exactly
    match_count's TP/FP/FN."""
    tp = match_count(est, ref, tol)
    dc = match_count(est, sorted(ref + dont_care), tol) - tp if dont_care else 0
    return DontCareMatch(tp=tp, on_minor=dc, fp=len(est) - tp - dc, fn=len(ref) - tp, n_minor=len(dont_care))


def drum_hits(kicks: list[float], snares: list[float]) -> list[float]:
    """The kicks and snares as drum hits, sorted, for `drum_f`: a kick and a snare within SAME_HIT_SEC of a hit's
    first are that one hit (a detector fires once on them, so counting both would cap a perfect detector's recall),
    at its first's time. Two kicks or two snares are never merged. The rule of blinky-firmware's
    tests/tracker/drum_errors_study.py `drum_hits`."""
    times: list[float] = []
    classes: list[set[str]] = []
    for t, c in sorted([(k, "kick") for k in kicks] + [(x, "snare") for x in snares]):
        if times and t - times[-1] <= SAME_HIT_SEC and c not in classes[-1]:
            classes[-1].add(c)
            continue
        times.append(t)
        classes.append({c})
    return times


def _near(sorted_xs: list[float], t: float, tol: float) -> bool:
    i = bisect.bisect_left(sorted_xs, t - tol)
    return i < len(sorted_xs) and sorted_xs[i] <= t + tol


def score_drums(
    detections: list[tuple[float, float]],
    labels: DrumLabels,
    duration_s: float,
    lag_ms: float | None = None,
    fallback_lag_ms: float = 0.0,
    *,
    lag_search: LagSearch = SIMULATED,
) -> DrumScore:
    """Score detections (time_s, strength) against drum labels on the same clock.

    `lag_ms` is the caller's measured lag, used as is (and cross-checked against the music,
    reported in `lag`). Without it the lag is searched for against kicks + snares within
    `lag_search`'s window: the default fits simulated runs (a few frames of detector delay);
    acoustic runs pass their player's (`lag.acoustic_search`). When the music gives no lag (too
    few detections near a label, e.g. a detector a tuning value has silenced), the run is scored
    at `fallback_lag_ms` and flagged (`lag_estimated` False, `lag.source` "fallback"), never
    dropped: dropping it would let a tuner prefer values that silence the detector (review of
    #307). Metrics are NaN only where the labels themselves are empty (e.g. no kicks).

    The labels' minor hits are don't-care (module docstring): a detection on one counts in neither
    `on_drum`'s nor `drum_f`'s denominator, and `minor_r50` reports how many got one. `drum_f` scores
    against `drum_hits` (a kick and a snare in unison are one target); the rest against every label."""
    drums = sorted(labels.kicks + labels.snares)
    hits = drum_hits(labels.kicks, labels.snares)
    minor = labels.minor
    lag = estimate_lag(
        detections,
        drums,
        duration_s,
        search=lag_search,
        tol_s=DRUM_TOL_SEC,
        measured_ms=lag_ms,
        fallback_ms=fallback_lag_ms,
    )
    lag_ms = lag.lag_ms
    det_per_s = len(detections) / duration_s if duration_s > 0 else float("nan")
    est = sorted(t - lag_ms / 1000.0 for t, _ in detections)

    def recall(ref: list[float], tol: float) -> float:
        return match_count(est, ref, tol) / len(ref) if ref else float("nan")

    m = match_dont_care(est, hits, minor, DRUM_TOL_SEC)
    tp, counted = m.tp, len(est) - m.on_minor  # a detection on a minor hit is neither TP nor FP
    p = tp / counted if counted else 0.0
    r = tp / len(hits) if hits else float("nan")
    # on_drum: of the detections off every kick and snare, those on a minor hit (one-to-one) don't count.
    off = [t for t in est if not _near(drums, t, DRUM_TOL_SEC)]
    off_minor = match_count(off, minor, DRUM_TOL_SEC) if minor else 0
    on_n = len(est) - off_minor
    # A hat on a minor hit isn't lone: a detection there is on the minor hit.
    lone = [h for h in labels.hats if not _near(drums, h, LONE_HAT_SEC) and not _near(minor, h, LONE_HAT_SEC)]
    return DrumScore(
        kick_r50=recall(labels.kicks, DRUM_TOL_SEC),
        kick_r30=recall(labels.kicks, TIGHT_TOL_SEC),
        snare_r50=recall(labels.snares, DRUM_TOL_SEC),
        # No detections: on-drum is 0 (as precision is), so silencing can't look neutral.
        on_drum=(sum(_near(drums, t, DRUM_TOL_SEC) for t in est) / on_n) if on_n else 0.0,
        drum_f=(2 * p * r / (p + r)) if (p + r) > 0 else 0.0,
        lone_hat=(sum(_near(est, h, DRUM_TOL_SEC) for h in lone) / len(lone))
        if lone
        else float("nan"),
        det_per_s=det_per_s,
        lag_ms=lag_ms,
        n_kicks=len(labels.kicks),
        n_snares=len(labels.snares),
        n_detections=len(est),
        lag_estimated=lag.source != FALLBACK,
        lag=lag,
        n_minor=len(minor),
        n_on_minor=m.on_minor,
        minor_r50=m.minor_rate,
    )
