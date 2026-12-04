"""Seed section markers: where a track's sections and phrases might start, from its kick and snare labels
and its harmony. Seeds, never truth (blinky-firmware docs/COUPLED_RHYTHM_PLAN_2026_12.md §4.20): the drum
reviewer (blinky_time labels-service/) draws them hollow, the owner accepts, moves, retypes or ignores each
one, and studies measure only against the owner's own markers once ``sections_reviewed`` is true
(blinky_scoring.sections, which never reads a seed).

Every rule works on the bars of the track's grid: ``adtof_refine.track_grid`` fitted to the human kicks
and snares (16 slots a bar), with bar i starting at ``origin_s + i * bar_s``. A seed sits on the downbeat
of its bar, wherever the change is: it is never pulled to a 4, 8 or 16-bar grid, because producers add
extra bars before sections (Rocha, Bogaards & Honingh, SMC 2013).

(a) **pattern**: a bar's pattern is the set of 16th slots its kicks and its snares fall in. A seed starts
    at bar i when bars i and i + 1 (MIN_CHANGE_BARS) both differ from every bar since the last seed (the
    current section's patterns, its own fills included): Jaccard distance over PATTERN_DIFF to each. A
    one-bar fill is not a change; a pattern that holds for two bars is.
(b) **kicks**: a ``breakdown`` seed at the first bar of a run of at least KICK_GAP_BARS bars without a
    kick, once the track has had kicks, and a ``drop`` seed at the bar where they come back. Yadati et al.
    (IEEE TMM 2018): a break is "usually marked by the removal of the bass drum", the drop is where the
    full bass comes back.
(c) **harmony**: Foote's novelty (ICME 2000) on bar-synchronous chroma, offline: the cosine distance
    between the mean chroma of the HARM_HALF_BARS bars before a downbeat and of those after it (a
    checkerboard kernel of 2 x 4 bars on the bar self-similarity, as Vande Veire & De Bie 2018 use 4-bar
    kernels on EDM). A downbeat is a seed where the novelty is the largest within +-HARM_PEAK_BARS bars
    (a peak a bar or two before a stronger one, a fill, is dropped, as Vande Veire do) and clears both
    the track's own median + HARM_Z robust standard deviations (MAD x 1.4826) and HARM_FLOOR. The chroma
    is log-compressed (CLP, gamma 100; Mueller, Fundamentals of Music Processing §3.1) from a 8192-sample
    STFT at 22.05 kHz, C2 to C7.

A bar with seeds from several rules is one seed, typed by the kick rule if it fired (else ``null``, a
plain phrase change), and its ``why`` lists the rules. Needs numpy; the package doesn't import it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from blinky_scoring.adtof_refine import SLOTS, track_grid

SCHEMA = 1

MIN_CHANGE_BARS = 2  # (a) a changed pattern holds this many bars before it's a seed (a one-bar fill isn't)
PATTERN_DIFF = 0.25  # (a) Jaccard distance above which two bars' patterns differ (2 of 7 slots, not 1 of 6)
KICK_GAP_BARS = 4  # (b) "several bars" without a kick
HARM_HALF_BARS = 4  # (c) bars each side of the downbeat
HARM_PEAK_BARS = 2  # (c) a seed is the largest novelty within +- this many bars
HARM_Z = 3.0  # (c) robust standard deviations above the track's median novelty
HARM_FLOOR = 0.02  # (c) and at least this cosine distance (synthetic triads + drums: C to F# major 0.19, a new 4-bar loop 0.045)

SR = 22050
N_FFT = 8192
HOP = 2048
FMIN, FMAX = 65.406, 2093.0  # C2 .. C7
CLP_GAMMA = 100.0

RULES = ("pattern", "kicks", "harmony")


@dataclass(frozen=True)
class Grid:
    beat_s: float
    origin_s: float

    @property
    def bar_s(self) -> float:
        return 4.0 * self.beat_s

    def downbeat(self, i: int) -> float:
        return self.origin_s + i * self.bar_s

    def bars(self, duration: float) -> list[int]:
        """The bars wholly inside the track (a 1/32-bar tolerance at the ends)."""
        tol = self.bar_s / 32
        first = int(np.ceil((-tol - self.origin_s) / self.bar_s))
        out = []
        i = first
        while self.downbeat(i) + self.bar_s <= duration + tol:
            out.append(i)
            i += 1
        return out


def grid_of(kicks, snares, duration: float) -> tuple[Grid, dict]:
    """The track's grid from its kick and snare labels (adtof_refine.track_grid), and the grid as written."""
    g = track_grid(list(kicks), list(snares), duration)
    return Grid(float(g["beat_s"]), float(g["origin_s"])), {
        "bpm": g["bpm"], "beat_s": g["beat_s"], "origin_s": g["origin_s"], "slots_per_bar": SLOTS,
        "fit_within_12ms": g["fit_within_12ms"], "fit_residual_ms_median": g["fit_residual_ms_median"]}


# --- (a) the bar pattern -----------------------------------------------------------------------------


def bar_patterns(kicks, snares, grid: Grid, bars: list[int]) -> list[frozenset]:
    """Each bar's pattern: the (drum, 16th slot) pairs its labels fall in (the nearest 16th)."""
    step = grid.beat_s / 4
    by_bar: dict[int, set] = {}
    for drum, times in (("kick", kicks), ("snare", snares)):
        for t in times:
            k = int(round((t - grid.origin_s) / step))
            by_bar.setdefault(k // SLOTS, set()).add((drum, k % SLOTS))
    return [frozenset(by_bar.get(i, ())) for i in bars]


def distance(p: frozenset, q: frozenset) -> float:
    """Jaccard distance; two empty bars are the same."""
    union = len(p | q)
    return 0.0 if union == 0 else 1.0 - len(p & q) / union


def differs(p: frozenset, vocab: list[frozenset]) -> bool:
    return all(distance(p, q) > PATTERN_DIFF for q in vocab)


def pattern_seeds(pats: list[frozenset]) -> list[int]:
    """(a): the positions (into pats) where the pattern changes and holds for MIN_CHANGE_BARS bars."""
    out: list[int] = []
    if not pats:
        return out
    vocab = [pats[0]]
    i = 1
    while i + MIN_CHANGE_BARS <= len(pats):
        if all(differs(pats[j], vocab) for j in range(i, i + MIN_CHANGE_BARS)):
            out.append(i)
            vocab = list(pats[i:i + MIN_CHANGE_BARS])
            i += MIN_CHANGE_BARS
            continue
        vocab.append(pats[i])
        i += 1
    return out


# --- (b) kicks stop and come back --------------------------------------------------------------------


def kick_gap_seeds(has_kick: list[bool]) -> list[tuple[int, str]]:
    """(b): (position, "breakdown") where a run of >= KICK_GAP_BARS kickless bars starts after kicks, and
    (position, "drop") where the kicks come back."""
    out: list[tuple[int, str]] = []
    seen = False
    i, n = 0, len(has_kick)
    while i < n:
        if has_kick[i]:
            seen = True
            i += 1
            continue
        j = i
        while j < n and not has_kick[j]:
            j += 1
        if seen and j - i >= KICK_GAP_BARS:
            out.append((i, "breakdown"))
            if j < n:
                out.append((j, "drop"))
        i = j
    return out


# --- (c) harmony -------------------------------------------------------------------------------------


def chroma(x: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """(frame centre times, CLP chroma (frames, 12)) of mono float samples."""
    if sr != SR:
        raise ValueError(f"chroma wants {SR} Hz audio, got {sr}")
    if len(x) < N_FFT:
        raise ValueError(f"audio too short for one frame ({len(x)} samples)")
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    band = (freqs >= FMIN) & (freqs <= FMAX)
    pc = (np.round(69 + 12 * np.log2(freqs[band] / 440.0)).astype(int)) % 12
    fold = np.zeros((band.sum(), 12))
    fold[np.arange(band.sum()), pc] = 1.0
    win = np.hanning(N_FFT)
    n = 1 + (len(x) - N_FFT) // HOP
    out = np.empty((n, 12))
    for a in range(0, n, 256):  # in blocks: a whole track's frames at once is a few hundred MB
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(a, min(n, a + 256))[:, None]
        mag = np.abs(np.fft.rfft(x[idx] * win, axis=1))[:, band]
        out[a:a + len(idx)] = mag @ fold
    peak = out.max()
    if peak <= 0:
        raise ValueError("silent audio: no chroma")
    times = (np.arange(n) * HOP + N_FFT / 2) / SR
    return times, np.log1p(CLP_GAMMA * out / peak)


def bar_chroma(times: np.ndarray, frames: np.ndarray, grid: Grid, bars: list[int]) -> np.ndarray:
    """Each bar's mean chroma, unit length (zeros for a bar without frames or with silence)."""
    out = np.zeros((len(bars), 12))
    for j, i in enumerate(bars):
        a = grid.downbeat(i)
        m = (times >= a) & (times < a + grid.bar_s)
        if m.any():
            v = frames[m].mean(axis=0)
            nv = np.linalg.norm(v)
            if nv > 0:
                out[j] = v / nv
    return out


def harmonic_novelty(bc: np.ndarray) -> np.ndarray:
    """At each bar's downbeat (position j: between bars j - 1 and j), 1 - cos of the mean chroma of the
    HARM_HALF_BARS bars before and after; NaN within HARM_HALF_BARS bars of either end (a shorter side is
    mostly the track's own fade or cut: on the corpus it put a seed on the last bar or two of 14 of the
    18 tracks) and where a side is silent."""
    n = len(bc)
    nov = np.full(n, np.nan)
    for j in range(1, n):
        left, right = bc[max(0, j - HARM_HALF_BARS):j], bc[j:j + HARM_HALF_BARS]
        if len(left) < HARM_HALF_BARS or len(right) < HARM_HALF_BARS:
            continue
        lv, rv = left.mean(axis=0), right.mean(axis=0)
        nl, nr = np.linalg.norm(lv), np.linalg.norm(rv)
        if nl > 0 and nr > 0:
            nov[j] = 1.0 - float(lv @ rv) / (nl * nr)
    return nov


def harmonic_threshold(nov: np.ndarray) -> float:
    v = nov[np.isfinite(nov)]
    if not len(v):
        return float("inf")
    med = float(np.median(v))
    return max(HARM_FLOOR, med + HARM_Z * 1.4826 * float(np.median(np.abs(v - med))))


def harmonic_seeds(nov: np.ndarray) -> list[int]:
    """(c): the positions whose novelty clears harmonic_threshold and is the largest within
    +-HARM_PEAK_BARS (the first of equals)."""
    thr = harmonic_threshold(nov)
    out = []
    for j, v in enumerate(nov):
        if not np.isfinite(v) or v < thr:
            continue
        lo, hi = max(0, j - HARM_PEAK_BARS), min(len(nov), j + HARM_PEAK_BARS + 1)
        near = [(w if np.isfinite(w) else -np.inf) for w in nov[lo:hi]]
        if v >= max(near) and all(w < v for w in near[: j - lo]):
            out.append(j)
    return out


# --- together ----------------------------------------------------------------------------------------


def merge(n_bars: int, pattern: list[int], gaps: list[tuple[int, str]], harmony: list[int]) -> list[tuple[int, str | None, list[str]]]:
    """One seed per bar: (position, type, why). The kick rule's type wins over null."""
    why: dict[int, set] = {}
    typ: dict[int, str | None] = {}
    for j in pattern:
        why.setdefault(j, set()).add("pattern")
    for j, ty in gaps:
        why.setdefault(j, set()).add("kicks")
        typ[j] = ty
    for j in harmony:
        why.setdefault(j, set()).add("harmony")
    out = []
    for j in sorted(why):
        if not 0 <= j < n_bars:
            raise ValueError(f"seed position {j} outside the {n_bars} bars")
        out.append((j, typ.get(j), [r for r in RULES if r in why[j]]))
    return out


def seeds(kicks, snares, duration: float, audio: np.ndarray | None = None, grid: Grid | None = None) -> dict:
    """A track's seeds: {"grid", "bars", "seeds": [{"time", "bar", "type", "why"}], "novelty"}. ``audio``: mono float
    samples at SR for the harmony rule (None: rules (a) and (b) only). ``grid``: given, else fitted to
    the labels. ``bar`` counts from 1 at the grid's origin, as the reviewer numbers bars. ``novelty``: the
    harmony rule's curve, one value per bar (None without audio)."""
    kicks, snares = sorted(float(t) for t in kicks), sorted(float(t) for t in snares)
    grid_doc = None
    if grid is None:
        grid, grid_doc = grid_of(kicks, snares, duration)
    bars = grid.bars(duration)
    if len(bars) < 2:
        raise ValueError(f"{len(bars)} whole bars: too short for seeds")
    pats = bar_patterns(kicks, snares, grid, bars)
    has_kick = [any(d == "kick" for d, _ in p) for p in pats]
    harm: list[int] = []
    nov = None
    if audio is not None:
        times, frames = chroma(audio)
        nov = harmonic_novelty(bar_chroma(times, frames, grid, bars))
        harm = harmonic_seeds(nov)
    out = []
    for j, ty, why in merge(len(bars), pattern_seeds(pats), kick_gap_seeds(has_kick), harm):
        i = bars[j]
        out.append({"time": round(grid.downbeat(i), 4), "bar": i + 1, "type": ty, "why": why})
    return {"grid": grid_doc, "bars": len(bars), "first_bar": bars[0] + 1, "seeds": out, "novelty": nov}


def params() -> dict:
    """The rules' constants, as each seed file records them."""
    return {"min_change_bars": MIN_CHANGE_BARS, "pattern_diff": PATTERN_DIFF, "kick_gap_bars": KICK_GAP_BARS,
            "harm_half_bars": HARM_HALF_BARS, "harm_peak_bars": HARM_PEAK_BARS,
            "harm_z": HARM_Z, "harm_floor": HARM_FLOOR, "sr": SR, "n_fft": N_FFT, "hop": HOP,
            "fmin": FMIN, "fmax": FMAX, "clp_gamma": CLP_GAMMA}
