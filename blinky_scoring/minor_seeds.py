"""Minor-hit candidates: labelled kicks and snares that might be musically unimportant (a ghost snare, say), so the
owner can mark them `"minor": true` in the drum reviewer (blinky_time labels-service/) without hunting by hand.
Seeds, never truth: the page outlines each candidate's label, the owner flags it minor (Q) or leaves it, and only
the owner's flags count (blinky_scoring.drum_scoring.load_drum_labels). Owner-decided 2026-12-08.

The rule: **a hit well below the level of the same drum's hits around it**.

* Level: Riley & Dixon's velocity estimate (arXiv 2509.24853, 2025): an RMS loudness curve in dB (a ~23 ms
  window, 10 ms hop), and per onset the maximum within a 50 ms window around it. They read it off a separated
  drum stem; the corpus has the mix only, so the RMS is taken in the drum's band, the reviewer's lanes:
  30-150 Hz for kicks, 150 Hz-5 kHz for snares (Parseval over the STFT bins in the band). Automatic drum
  transcription usually ignores dynamics (Wu et al., IEEE/ACM TASLP 2018, §VIII-D, with ghost notes among the
  playing techniques of §III-B), and ADTOF's labels carry none (onsets and five classes from rhythm-game charts,
  Zehren et al. 2021): the level has to come from the audio.
* Reference: a ghost note is quieter than the notes around it (the inverse of an accent), so a hit is compared
  with the median level of the same drum's other labelled hits within NEIGHBOUR_BARS bars either side (at least
  MIN_NEIGHBOURS of them, else the track's median for that drum). A filter sweep or a quiet intro lowers the
  whole neighbourhood and flags nothing.
* Candidate: QUIET_DB or more below that reference, half the amplitude of the hits around it.
  ``why`` is ``["quiet"]``, plus ``"before_louder"`` when the next hit of the same drum comes within one beat
  and is QUIET_DB or more louder than it (the owner's ghost snare just before the backbeat; often but not always
  within a 16th).

Hits the owner has already marked minor are left out of every reference level and never offered again. The beat comes from the track's grid
(adtof_refine.track_grid on the human labels, as the section seeds). Needs numpy; the package doesn't import it.
"""

from __future__ import annotations

import numpy as np

SCHEMA = 1

SR = 22050
WIN = 512  # ~23 ms at 22.05 kHz, Riley & Dixon's 1024 samples at 44.1 kHz
HOP = 220  # ~10 ms
PEAK_HALF_S = 0.025  # the 50 ms window around the onset
BANDS = {"kick": (30.0, 150.0), "snare": (150.0, 5000.0)}  # the reviewer's kick and snare lanes
QUIET_DB = 6.0
NEIGHBOUR_BARS = 2
MIN_NEIGHBOURS = 3
FLOOR_DB = -120.0  # digital silence, so log10 never sees 0

WHY = ("quiet", "before_louder")


def band_db(x: np.ndarray, sr: int = SR) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Frame centre times and, per drum, the band's RMS level in dB (Hann window; Parseval over the bins)."""
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    w = np.hanning(WIN)
    spec = np.abs(np.fft.rfft(x[idx] * w, axis=1)) ** 2
    freqs = np.fft.rfftfreq(WIN, 1.0 / sr)
    norm = WIN * np.sum(w ** 2) / 2.0  # a full-scale sine in the band reads about 0 dB
    out = {}
    for drum, (lo, hi) in BANDS.items():
        e = spec[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) / norm
        out[drum] = np.maximum(10.0 * np.log10(np.maximum(e, 1e-30)), FLOOR_DB)
    times = (np.arange(n) * HOP + WIN / 2) / sr
    return times, out


def hit_levels(times: np.ndarray, db: np.ndarray, hits: list[float]) -> np.ndarray:
    """Each hit's level: the loudest frame whose centre is within PEAK_HALF_S of it (Riley & Dixon)."""
    out = np.empty(len(hits))
    for i, t in enumerate(hits):
        a, b = np.searchsorted(times, [t - PEAK_HALF_S, t + PEAK_HALF_S], side="left")
        b = max(b, a + 1)
        out[i] = float(np.max(db[a:b])) if a < len(db) else float(db[-1])
    return out


def candidates(hits: list[tuple[float, bool]], levels: np.ndarray, beat_s: float, drum: str) -> tuple[list[dict], dict]:
    """One drum's candidates from its labelled hits ((time, already minor), sorted) and their levels. Returns
    the candidates ({time, type, db, why}; db is the level against the reference) and a summary of the drum."""
    times = np.array([t for t, _ in hits], dtype=float)
    minor = np.array([m for _, m in hits], dtype=bool)
    ref_pool = ~minor
    track_ref = float(np.median(levels[ref_pool])) if ref_pool.any() else float("nan")
    half = NEIGHBOUR_BARS * 4 * beat_s
    out = []
    for i, t in enumerate(times):
        if minor[i]:
            continue
        near = ref_pool & (np.abs(times - t) <= half)
        near[i] = False
        ref = float(np.median(levels[near])) if near.sum() >= MIN_NEIGHBOURS else track_ref
        rel = float(levels[i]) - ref
        if not rel <= -QUIET_DB:
            continue
        why = ["quiet"]
        j = i + 1
        if j < len(times) and times[j] - t <= beat_s + 1e-9 and levels[j] - levels[i] >= QUIET_DB:
            why.append("before_louder")
        out.append({"time": round(float(t), 4), "type": drum, "db": round(rel, 1), "why": why})
    summary = {"hits": len(times), "median_db": None if np.isnan(track_ref) else round(track_ref, 1),
               "candidates": len(out)}
    return out, summary


def seeds(labels: dict[str, list[tuple[float, bool]]], audio: np.ndarray, beat_s: float, sr: int = SR) -> dict:
    """Every candidate of a track: `labels` maps kick and snare to their (time, already minor) hits."""
    times, db = band_db(audio, sr)
    cands: list[dict] = []
    levels: dict[str, dict] = {}
    for drum in ("kick", "snare"):
        hits = sorted(labels.get(drum, []))
        if not hits:
            levels[drum] = {"hits": 0, "median_db": None, "candidates": 0}
            continue
        lv = hit_levels(times, db[drum], [t for t, _ in hits])
        c, levels[drum] = candidates(hits, lv, beat_s, drum)
        cands += c
    cands.sort(key=lambda c: (c["time"], c["type"]))
    return {"levels": levels, "candidates": cands}


def params() -> dict:
    return {"sr": SR, "win": WIN, "hop": HOP, "peak_window_s": 2 * PEAK_HALF_S,
            "bands_hz": {k: list(v) for k, v in BANDS.items()}, "quiet_db": QUIET_DB,
            "neighbour_bars": NEIGHBOUR_BARS, "min_neighbours": MIN_NEIGHBOURS}
