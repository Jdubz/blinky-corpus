"""ADTOF's frame activations re-decided into drum labels: its own peak picking, the track's grid, and
the label-free snare refinement that runs on unreviewed audio (docs/DRUM_LABEL_FINDINGS.md).

One copy for every consumer: scripts/adtof_post.py (the variants scored against the human labels),
scripts/drum_suspect.py (the grid), and blinky_time's ml-training (training labels, through its
``corpus/`` submodule). Needs numpy, unlike the rest of blinky_scoring; the package doesn't import it.

``refine(act)`` applies exactly one rule automatically, V2: on a track (or clip) with one dominant
snare pattern (the gate), the snare threshold in each 16th slot is the stock threshold times the
slot's prior odds against a 50% slot, from ADTOF's own snares within +-16 bars, bounded to
[0.12, 0.6]. Every snare it adds or removes is listed in ``changes`` with why. Everything else is a
flag in ``flags`` and changes no label:
- ``pattern_break``: a snare in a slot ADTOF's snares use in < 35% of the bars, on a gated track (V1);
- ``pattern_break_uncapped``: the same on a track whose gate fails only on the 30% cap;
- ``kick_pattern_break``: a kick in a slot ADTOF's kicks use in < 35% of the bars, where the top kick
  slot is in >= 60% of them (an off-beat kick is a target, so never a deletion);
- ``stem_missing``: a snare ADTOF on the drum stem doesn't have within 50 ms (V7), when stem
  activations are given.

``track_grid(kicks, snares, duration)`` is the grid every consumer counts bars on, ADTOF's or the human
labels' (blinky-firmware's studies, the section seeds): one constant tempo (fit_grid), checked against a
3/2 lock at the bar (three_halves), then the beats on the 16th phase holding the most onsets and bar 1
on the beat with the most kicks on 1 and, where the snares are a backbeat, snares on 2 and 4 (bar_phase).
"""

from __future__ import annotations

import numpy as np

REFINE_VERSION = 2  # bump when refine()'s output for the same activations changes (2: the grid's bar phase and 3/2 check)
FPS = 100
CLASSES = ("kick", "snare", "tom", "hihat", "cymbal")  # ADTOF's output order
THR = [0.22, 0.24, 0.32, 0.22, 0.30]  # adtof_pytorch FRAME_RNN_THRESHOLDS, in CLASSES order
KICK, SNARE, HIHAT = 0, 1, 3
TOL = 0.050  # one hit matching another
SLOTS = 16
OFF = 0.35  # V1: a slot used in fewer of the bars than this breaks the pattern
TOP_MIN, MAX_FLAG = 0.60, 0.30  # the gate: one dominant snare slot, and at most this share flagged
W_BARS = 16  # V2: the local pattern window, +- bars
THR_LO, THR_HI = 0.12, 0.60  # V2: the per-slot threshold's bounds
GRID_TOL_S = 0.012
MIN_GRID_HITS = 16
BACKBEAT_MIN = 0.5  # bar_phase: snares are a backbeat where the bars with one on 2 or 4 have both this often
ENTRY_GAP_BARS = 2  # bar_phase's tie-break: kicks come in after at least this many bars without one
REPEAT_TOL_S = 0.030  # three_halves: a hit repeats when one of its drum is this close a bar later
REPEAT_BARS = (1, 2)  # three_halves: the lags (bars) bar_repeat looks a hit up at: one, or two for two-bar patterns
REPEAT_MARGIN = 0.20  # three_halves: 3/2 or 2/3 the tempo must repeat this much better to replace the fit


# --- ADTOF's peak picking (adtof-pytorch's NotePeakPickingProcessor, copied) ------------------------


def proc_curve(act: np.ndarray) -> np.ndarray:
    """act minus its moving average (10 frames before, 1 after), floored at 0."""
    pre, post = 10, 1
    k = np.ones(pre + 1 + post, np.float32) / (pre + 1 + post)
    ma = np.convolve(np.pad(act, (pre, post), mode="edge"), k, mode="valid").astype(np.float32)
    return np.maximum(0.0, act - ma)


def pick(proc: np.ndarray, thr: np.ndarray | float) -> list[int]:
    """Peaks: local max over [-2, +1] frames, at least thr (per frame allowed), groups within 2 frames merged."""
    n = len(proc)
    padded = np.pad(proc, (2, 1), mode="edge")
    wmax = np.max(np.stack([padded[k:k + n] for k in range(4)]), axis=0)
    t = np.broadcast_to(np.asarray(thr, np.float32), proc.shape)
    idx = np.where((proc >= wmax) & (proc >= t))[0]
    kept, group = [], []
    for i in idx:
        if group and i - group[-1] > 2:
            kept.append(max(group, key=lambda j: proc[j]))
            group = []
        group.append(int(i))
    if group:
        kept.append(max(group, key=lambda j: proc[j]))
    return kept


def check_act(act: np.ndarray) -> np.ndarray:
    act = np.asarray(act, np.float32)
    if act.ndim != 2 or act.shape[1] != len(CLASSES):
        raise ValueError(f"activations shaped {act.shape}: expected (frames, {len(CLASSES)}) in {CLASSES}")
    if not np.isfinite(act).all():
        raise ValueError(f"activations hold {int((~np.isfinite(act)).sum())} non-finite values: a broken model run, "
                         "not a quiet track")
    return act


def stock(act: np.ndarray) -> dict[int, np.ndarray]:
    """V0: ADTOF's own picks, times in s, for every class (index into CLASSES)."""
    act = check_act(act)
    return {c: np.array(pick(proc_curve(act[:, c]), THR[c]), float) / FPS for c in range(len(CLASSES))}


# --- matching -----------------------------------------------------------------------------------


def match(ref: np.ndarray, est: np.ndarray, tol: float = TOL) -> int:
    """One-to-one matches within tol (greedy in time order is optimal on a line)."""
    est, n, j = np.sort(est), 0, 0
    used = np.zeros(len(est), bool)
    for r in np.sort(ref):
        while j < len(est) and est[j] < r - tol:
            j += 1
        k = j
        while k < len(est) and est[k] <= r + tol:
            if not used[k]:
                used[k] = True
                n += 1
                break
            k += 1
    return n


def prf(ref: np.ndarray, est: np.ndarray, tol: float = TOL) -> tuple[float, float, float]:
    m = match(ref, est, tol)
    p, r = m / max(1, len(est)), m / max(1, len(ref))
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def near_any(ref: np.ndarray, t: float, tol: float) -> bool:
    return bool(len(ref)) and float(np.min(np.abs(np.asarray(ref) - t))) <= tol


def pair(ref: np.ndarray, est: np.ndarray, tol: float = TOL) -> tuple[list[int], list[int]]:
    """Closest pairs first, each hit used once: (the ref indices left unpaired, the est indices left
    unpaired). Its pair count equals match()'s."""
    cand = sorted((abs(float(r) - float(e)), i, j) for i, r in enumerate(ref) for j, e in enumerate(est)
                  if abs(float(r) - float(e)) <= tol)
    free_r, free_e = set(range(len(ref))), set(range(len(est)))
    for _, i, j in cand:
        if i in free_r and j in free_e:
            free_r.discard(i)
            free_e.discard(j)
    return sorted(free_r), sorted(free_e)


def changed(v0: np.ndarray, v: np.ndarray) -> float:
    """The share of v0's hits that v removed or added (one-to-one within TOL)."""
    m = match(v0, v)
    return (len(v0) - m + len(v) - m) / max(1, len(v0))


# --- the grid -------------------------------------------------------------------------------------


def _refine(t: np.ndarray, T: float, iters: int = 4):
    t0 = 0.0
    for _ in range(iters):
        s = T / 4
        ph = np.angle(np.mean(np.exp(2j * np.pi * t / s))) / (2 * np.pi) * s
        k = np.round((t - ph) / s)
        ok = np.abs(t - (ph + k * s)) < 0.25 * s
        if ok.sum() < 8:
            return None
        A = np.vstack([np.ones(ok.sum()), k[ok]]).T
        (t0, s_new), *_ = np.linalg.lstsq(A, t[ok], rcond=None)
        T = 4 * s_new
    return T, t0


def _grid_score(t: np.ndarray, T: float, t0: float):
    s = T / 4
    res = t - (t0 + np.round((t - t0) / s) * s)
    on = float(np.mean(np.abs(res) <= GRID_TOL_S))
    return on - min(1.0, 2 * GRID_TOL_S / s), on, res


def fit_grid(times, tempo_hint: float | None = None) -> dict:
    """One constant tempo fitted to the kick and snare times: candidate beat periods are the local
    maxima of the events' vector strength (60-200 BPM) plus the hint's multiples, each refined by least
    squares on its 16th grid; the winner has the most events within 12 ms of the grid, less chance.
    Moved by octaves into 100-200 BPM. ValueError when there's too little to fit."""
    t = np.asarray(sorted(times), dtype=float)
    if len(t) < MIN_GRID_HITS:
        raise ValueError(f"only {len(t)} kick/snare labels: too few to fit a grid")
    Ts = 60.0 / np.arange(60, 200, 0.05)
    vs = np.array([abs(np.mean(np.exp(2j * np.pi * t / T))) for T in Ts])
    peaks = [i for i in range(1, len(vs) - 1) if vs[i] >= vs[i - 1] and vs[i] > vs[i + 1]]
    cands = [Ts[i] for i in sorted(peaks, key=lambda i: -vs[i])[:25]]
    if tempo_hint:
        cands += [60.0 / (tempo_hint * f) for f in (1, 2, 0.5, 1.5, 2 / 3, 4 / 3, 0.75)]
    best = None
    for T in cands:
        r = _refine(t, T)
        if r is None or not (60 / 200 <= r[0] <= 60 / 50):
            continue
        sc = _grid_score(t, *r)[0]
        if best is None or sc > best[0] + 1e-9:
            best = (sc, r[0], r[1])
    if best is None:
        raise ValueError("no tempo candidate fits")
    _, T, t0 = best
    T = fold(T)
    _, on, res = _grid_score(t, T, t0)
    return {"T": float(T), "t0": float(t0), "on16": on, "res_ms_median": float(np.median(np.abs(res)) * 1000)}


def occupancy(times, origin: float, s: float, nbars: int, first_bar: int) -> np.ndarray:
    """(bars, slots): a label within 0.4 slot of each slot."""
    occ = np.zeros((nbars, SLOTS), bool)
    for t in times:
        k = (t - origin) / s
        kr = int(round(k))
        if abs(k - kr) > 0.4:
            continue
        b, sl = divmod(kr - first_bar * SLOTS, SLOTS)
        if 0 <= b < nbars:
            occ[b, sl] = True
    return occ


def _slot_indices(times, t0: float, s: float, tol_s: float | None = None) -> np.ndarray:
    """Each time's 16th index on the grid (s from t0), for the times within 0.4 slot of one (occupancy's rule),
    or within tol_s when given."""
    x = (np.asarray(times, float) - t0) / s
    k = np.floor(x + 0.5)
    tol = 0.4 if tol_s is None else tol_s / s
    return k[np.abs(x - k) <= tol].astype(np.int64)


def beat_phase(kicks, snares, s: float, t0: float) -> int:
    """Which 16th of the beat (0-3, from t0) the beats are on: the one whose positions hold an onset most
    often, a kick and a snare together being one onset (Povel & Essens 1985: the clock whose ticks fall
    on the fewest silences). Swing moves off-beat 16ths, never the beats, so only onsets on the straight
    grid (within GRID_TOL_S) count. Ties go to the first."""
    on = np.unique(np.concatenate([_slot_indices(kicks, t0, s, GRID_TOL_S), _slot_indices(snares, t0, s, GRID_TOL_S)]))
    return int(np.argmax(np.bincount(on % 4, minlength=4)))


def downbeat_score(ki: np.ndarray, si: np.ndarray, c: int) -> tuple[int, bool]:
    """(score, backbeat) for bars starting at 16th c (mod 16): the bars with a kick on beat 1, plus the
    snares on beats 2 and 4 where that is the snares' role, i.e. where the bars with a snare on 2 or 4
    have one on both at least BACKBEAT_MIN of the time. A lone snare a bar (a halftime clap) is no
    backbeat, so it neither pulls beat 1 nor is given a beat of its own."""
    kick1 = len(np.unique((ki - c)[(ki - c) % SLOTS == 0] // SLOTS))
    rel = si - c
    on2 = set((rel[rel % SLOTS == 4] // SLOTS).tolist())
    on4 = set((rel[rel % SLOTS == 12] // SLOTS).tolist())
    either = on2 | on4
    backbeat = bool(either) and len(on2 & on4) >= BACKBEAT_MIN * len(either)
    return kick1 + (len(on2) + len(on4) if backbeat else 0), backbeat


def kick_entries(kicks, s: float) -> np.ndarray:
    """The times the kicks come in: the first kick, and each first kick after at least ENTRY_GAP_BARS
    bars without one (a section or a drop starts on a downbeat)."""
    k = np.sort(np.asarray(kicks, float))
    if not len(k):
        return k
    gap = np.diff(k) >= ENTRY_GAP_BARS * SLOTS * s
    return np.concatenate([k[:1], k[1:][gap]])


def bar_phase(kicks, snares, T: float, t0: float, duration: float) -> tuple[float, int, int]:
    """(origin, first bar, bars) on the 16th grid of beat T from t0. The beats are the 16th phase that
    holds the most onsets (beat_phase); bar 1 is the one of the bar's four beats with the most
    downbeat_score (kicks on 1, snares on 2 and 4 where they are a backbeat); a tie goes to the beat
    with the most kick entries (kick_entries), then to the first."""
    s = T / 4
    ki, si = _slot_indices(kicks, t0, s), _slot_indices(snares, t0, s)
    p = beat_phase(kicks, snares, s, t0)
    ent = _slot_indices(kick_entries(kicks, s), t0, s)
    best = None
    for c in range(p, SLOTS, 4):
        score, _ = downbeat_score(ki, si, c)
        key = (score, int(np.sum((ent - c) % SLOTS == 0)))
        if best is None or key > best[0]:
            best = (key, c)
    c = best[1]
    k_first = int(np.floor(-t0 / s))
    k_last = int(np.ceil((duration - t0) / s))
    fb = int(np.floor((k_first - c) / SLOTS))
    nb = (k_last - (fb * SLOTS + c)) // SLOTS + 1
    return t0 + c * s, fb, nb


def bar_repeat(kicks, snares, T: float) -> float:
    """How well the hits repeat at the bar of beat T: the share of kicks and snares with one of the same
    drum one bar (4 beats) later within REPEAT_TOL_S, or two bars later (the better of the two, for
    two-bar patterns), over the hits with that much of the labels after them. Phase-free."""
    best = 0.0
    for lag in (4 * T * n for n in REPEAT_BARS):
        hit = n = 0
        for times in (kicks, snares):
            t = np.sort(np.asarray(times, float))
            if len(t) < 2:
                continue
            src = t[t + lag <= t[-1] + REPEAT_TOL_S]
            if not len(src):
                continue
            j = np.clip(np.searchsorted(t, src + lag), 1, len(t) - 1)
            d = np.minimum(np.abs(t[j] - (src + lag)), np.abs(t[j - 1] - (src + lag)))
            hit += int(np.sum(d <= REPEAT_TOL_S))
            n += len(src)
        if n:
            best = max(best, hit / n)
    return best


def fold(T: float) -> float:
    """The beat moved by octaves into 100-200 BPM, so a bar's 16 slots are real 16ths."""
    while 60 / T < 100:
        T /= 2
    while 60 / T >= 200:
        T *= 2
    return T


def sixteenth_phase(times, T: float) -> float:
    """A t0 for beat T: the 16th-grid phase (1 ms steps) with the most hits within GRID_TOL_S, moved by their
    median residual. Off-16ths swung off that grid don't pull it, as they pull a least-squares fit started from
    another tempo's phase."""
    t = np.asarray(times, float)
    s = T / 4
    cands = np.arange(0.0, s, 0.001)
    r = (t[None, :] - cands[:, None]) / s
    near = np.abs(r - np.floor(r + 0.5)) * s <= GRID_TOL_S
    o = float(cands[int(np.argmax(near.sum(1)))])
    x = (t - o) / s
    res = (x - np.floor(x + 0.5)) * s
    ok = np.abs(res) <= GRID_TOL_S
    return o + (float(np.median(res[ok])) if ok.any() else 0.0)


def three_halves(kicks, snares, T: float, t0: float) -> tuple[float, float, str]:
    """(T, t0, which): the beat kept ("fit"), or 3/2 or 2/3 of the tempo ("x3/2 tempo", "x2/3 tempo"; moved
    by octaves into 100-200 BPM) where the hits repeat at that tempo's bar clearly better (bar_repeat, by
    REPEAT_MARGIN). Swung off-16ths sit near the 16th-triplet grid, so a straight 16th grid at 3/2 the
    tempo can fit them as well as the true one or better, and the beats can tie too (every beat's last
    16th swung to the triplet). The bar can't: the pattern repeats every 4 true beats, 6 beats at 3/2 the
    tempo, so 3/2's bar (and two of them) cuts the pattern. A track in 3/4 or 6/8 would read the other
    way; the grid is 4/4 (SLOTS), as everywhere here."""
    times = np.sort(np.concatenate([np.asarray(kicks, float), np.asarray(snares, float)]))
    keep = bar_repeat(kicks, snares, T)
    best = (keep, T, t0, "fit")
    for f, name in ((2 / 3, "x3/2 tempo"), (1.5, "x2/3 tempo")):
        r = _refine(times, fold(T * f))
        if r is None or not (60 / 200 <= r[0] <= 60 / 50):
            continue
        rep = bar_repeat(kicks, snares, r[0])
        if rep > keep + REPEAT_MARGIN and rep > best[0]:
            best = (rep, r[0], sixteenth_phase(times, r[0]), name)
    return best[1], best[2], best[3]


def meter(kicks, snares, tempo_hint: float | None = None) -> dict:
    """fit_grid's beat and 16th phase on the kicks and snares, checked against a 3/2 lock (three_halves),
    in 100-200 BPM: fit_grid's keys (T, t0, on16, res_ms_median) and `which` tempo was kept ("fit",
    "x3/2 tempo", "x2/3 tempo"). ValueError when there's too little to fit."""
    g = fit_grid(list(kicks) + list(snares), tempo_hint)
    T, t0, which = three_halves(kicks, snares, g["T"], g["t0"])
    T = fold(T)
    _, on, res = _grid_score(np.asarray(sorted(list(kicks) + list(snares)), float), T, t0)
    return {"T": float(T), "t0": float(t0), "on16": on, "res_ms_median": float(np.median(np.abs(res)) * 1000),
            "which": which}


def track_grid(kicks, snares, duration: float, tempo_hint: float | None = None) -> dict:
    """The grid of a track's kicks and snares, in the suspect map's `grid` units (beat_s, origin_s): the
    tempo (meter: fit_grid, checked against a 3/2 lock) and bar 1 (bar_phase)."""
    g = meter(kicks, snares, tempo_hint)
    origin, _, nb = bar_phase(kicks, snares, g["T"], g["t0"], duration)
    return {"bpm": round(60.0 / g["T"], 4), "beat_s": round(g["T"], 6), "origin_s": round(origin, 4),
            "fit_within_12ms": round(g["on16"], 3), "fit_residual_ms_median": round(g["res_ms_median"], 2),
            "bars": int(nb)}


# --- the snare pattern ------------------------------------------------------------------------------


def slot_of(t, origin: float, step: float):
    k = np.round((np.asarray(t) - origin) / step).astype(int)
    return k % SLOTS, k // SLOTS


def slot_shares(snares, kicks, origin: float, step: float):
    """Each 16th slot's share of the bars (with any kick or snare) that have a snare there; the
    snares' slots; those bars; and each bar's set of snare slots."""
    sl_k, bar_k = slot_of(kicks, origin, step)
    sl_s, bar_s = slot_of(snares, origin, step)
    bars = sorted(set(bar_k.tolist()) | set(bar_s.tolist()))
    occ: dict[int, set[int]] = {}
    for s, b in zip(sl_s, bar_s):
        occ.setdefault(int(b), set()).add(int(s))
    share = np.array([sum(1 for b in bars if s in occ.get(b, ())) for s in range(SLOTS)]) / max(1, len(bars))
    return share, sl_s, bars, occ


def gate_verdict(share: np.ndarray, sl_s: np.ndarray) -> str:
    """"passed", or why not: the top slot in < TOP_MIN of the bars, or > MAX_FLAG of the snares flagged."""
    if not len(sl_s):
        return "failed: no snares"
    if share.max() < TOP_MIN:
        return f"failed: the top snare slot is in {share.max():.2f} of the bars (< {TOP_MIN})"
    n_off = sum(1 for s in sl_s if share[s] < OFF)
    if n_off / len(sl_s) > MAX_FLAG:
        return f"failed: it would flag {n_off}/{len(sl_s)} snares (> {MAX_FLAG:.0%})"
    return "passed"


def gate(share: np.ndarray, sl_s: np.ndarray) -> bool:
    return gate_verdict(share, sl_s) == "passed"


def hard_rule(snares, kicks, origin: float, step: float, gate_from=None) -> tuple[np.ndarray, bool]:
    """V1: drop snares in slots used in < OFF of the bars, on a gated track. gate_from: read the gate
    from these snares instead."""
    snares = np.asarray(snares, float)
    share, sl_s, _, _ = slot_shares(snares, kicks, origin, step)
    g_share, g_sl = (share, sl_s) if gate_from is None else slot_shares(gate_from, kicks, origin, step)[:2]
    gated = gate(g_share, g_sl)
    if not gated or not len(snares):
        return snares, gated
    return snares[np.array([share[s] >= OFF for s in sl_s], bool)], gated


def local_shares(want, bars, occ, share) -> dict[int, np.ndarray]:
    """Each wanted bar's slot shares over the bars within +-W_BARS (the track's when fewer than 4)."""
    local: dict[int, np.ndarray] = {}
    for b in want:
        win = [x for x in bars if b - W_BARS <= x <= b + W_BARS]
        local[b] = share if len(win) < 4 else (
            np.array([sum(1 for x in win if s in occ.get(x, ())) for s in range(SLOTS)]) / len(win))
    return local


def v2_threshold(n: int, kicks, snares, origin: float, step: float) -> np.ndarray:
    """V2's per-frame snare threshold (n frames): THR times the slot's prior odds against a 50% slot,
    from the slot's share of the bars within +-W_BARS (all bars when fewer than 4), smoothed, bounded."""
    share, _, bars, occ = slot_shares(snares, kicks, origin, step)
    nb = len(bars)
    fsl, fbar = slot_of(np.arange(n) / FPS, origin, step)
    local = local_shares(set(fbar.tolist()), bars, occ, share)
    thr = np.empty(n, np.float32)
    for i in range(n):
        p = (local[fbar[i]][fsl[i]] * nb + 0.5) / (nb + 1)  # smoothed, never 0 or 1
        p = min(max(p, 1e-3), 1 - 1e-3)
        thr[i] = min(max(THR[SNARE] * (1 - p) / p, THR_LO), THR_HI)
    return thr


# --- the refinement -------------------------------------------------------------------------------


def refine(act: np.ndarray, grid: dict | None = None, tempo_hint: float | None = None,
           stem_act: np.ndarray | None = None) -> dict:
    """Training labels from ADTOF's activations (frames x 5 at 100 fps). grid: the suspect map's grid
    (beat_s, origin_s) to use instead of fitting one to ADTOF's own picks. Returns the labels (s) per
    class, V0's snares, the grid, the gate, every change with its reason, and the flags."""
    act = check_act(act)
    n = len(act)
    v0 = stock(act)
    kicks, snares0 = v0[KICK], v0[SNARE]
    out = {"refine_version": REFINE_VERSION, "rule": "V2", "frames": n, "fps": FPS,
           "labels": {CLASSES[c]: v0[c] for c in (KICK, SNARE, HIHAT)}, "v0_snare": snares0,
           "grid": None, "gate": None, "gated": False, "changes": [], "flags": [], "changed_share": 0.0}
    if grid is None:
        try:
            grid = track_grid(kicks, snares0, n / FPS, tempo_hint)
        except ValueError as e:
            out["gate"] = f"failed: no grid ({e})"
            return _stem_flags(out, stem_act)
    out["grid"] = grid
    step, origin = grid["beat_s"] / 4, grid["origin_s"]
    share, sl_s, _, _ = slot_shares(snares0, kicks, origin, step)
    verdict = gate_verdict(share, sl_s)
    out["gate"], out["gated"] = verdict, verdict == "passed"
    out["snare_slot_share"] = [round(float(x), 3) for x in share]

    snare_proc = proc_curve(act[:, SNARE])
    if out["gated"]:
        thr = v2_threshold(n, kicks, snares0, origin, step)
        v2 = np.array(pick(snare_proc, thr), float) / FPS
        gone, new = pair(snares0, v2)
        for kind, src, idx in (("removed", snares0, gone), ("added", v2, new)):
            for t in src[idx]:
                i = min(int(round(t * FPS)), n - 1)
                sl = int(slot_of(t, origin, step)[0])
                out["changes"].append({"time": round(float(t), 4), "type": "snare", "change": kind, "rule": "V2",
                                       "slot": sl, "slot_share": round(float(share[sl]), 3),
                                       "threshold": round(float(thr[i]), 4),
                                       "activation": round(float(snare_proc[i]), 4)})
        out["changes"].sort(key=lambda c: c["time"])
        out["labels"]["snare"] = v2
        out["changed_share"] = round(changed(snares0, v2), 4)

    final = out["labels"]["snare"]
    # flags: never a change
    capped_only = verdict.startswith("failed: it would flag")
    if out["gated"] or capped_only:
        f_share, f_sl, _, _ = slot_shares(final, kicks, origin, step)
        name = "pattern_break" if out["gated"] else "pattern_break_uncapped"
        for t, sl in zip(final, f_sl):
            if f_share[sl] < OFF:
                out["flags"].append({"time": round(float(t), 4), "type": "snare", "flag": name,
                                     "slot_share": round(float(f_share[sl]), 3)})
    k_share, k_sl, _, _ = slot_shares(kicks, snares0, origin, step)
    if k_share.max() >= TOP_MIN:
        for t, sl in zip(kicks, k_sl):
            if k_share[sl] < OFF:
                out["flags"].append({"time": round(float(t), 4), "type": "kick", "flag": "kick_pattern_break",
                                     "slot_share": round(float(k_share[sl]), 3)})
    return _stem_flags(out, stem_act)


def _stem_flags(out: dict, stem_act: np.ndarray | None) -> dict:
    """The stem_missing flags (they need no grid), then the flags in time order."""
    if stem_act is not None:
        stem_sn = stock(stem_act)[SNARE]
        for t in out["labels"]["snare"]:
            if not near_any(stem_sn, t, TOL):
                out["flags"].append({"time": round(float(t), 4), "type": "snare", "flag": "stem_missing"})
    out["flags"].sort(key=lambda f: (f["time"], f["flag"]))
    return out
