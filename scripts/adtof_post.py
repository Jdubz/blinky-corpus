#!/usr/bin/env python3
"""ADTOF's frame activations re-decided: a faithful copy of its peak picking, and label-free snare variants.

Reads edm/drums_adtof_act/<stem>.npz (ADTOF's frame activations, 100 fps, kick/snare/tom/hihat/cymbal;
PROVENANCE.json there) and scores each variant against every human file (edm/drums_human/):
complete files by snare P/R/F (+-50 ms), drafts by how many of the owner's added snares it finds.

V0  stock: adtof-pytorch's NotePeakPickingProcessor, copied (picker below). It reproduces
    edm/drums_adtof/ from the stored activations (tests/test_adtof_act.py holds it to that).
V1  the hard rule: drop V0 snares in a 16th slot V0's snares use in < 35% of the bars (gated tracks:
    the suspect map's gate, scripts/drum_suspect.py).
V2  per-slot snare threshold: the snare threshold times the slot's prior odds against a 50% slot, from
    V0's own slot shares within +-16 bars, bounded to [0.12, 0.6]; gated tracks only.
V3  V2 plus the ghost merge: a snare peak with another within 3/4 of a grid 16th after it and no attack
    of its own (below the suspect map's attack threshold). Needs the suspect features (--features).
V4  V1's removals plus V2's additions only in common slots: the V2 snares no V0 snare matches (+-50 ms),
    kept where the slot's local share is at least 50%. Defined 2026-11-30, before the third complete review
    (dnb-energetic-breakbeat) was scored: that track is its validation.
V5  V4 plus a ghost merge whose window is absolute time (GHOST_WIN_S, 300 ms), not grid steps: V3's grid
    window was 61 ms on reggaeton's double-time grid against ghosts 170-190 ms early. The 300 ms bound was
    informed by reggaeton, so dnb is its unseen test too.
Every parameter is fixed without the reviewed labels; the labels only score. Results and what they
mean: docs/DRUM_LABEL_FINDINGS.md.

    python scripts/adtof_post.py [--edm edm] [--features DIR]

Needs numpy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

FPS = 100
THR = [0.22, 0.24, 0.32, 0.22, 0.30]  # kick, snare, tom, hihat, cymbal (adtof_pytorch FRAME_RNN_THRESHOLDS)
KICK, SNARE = 0, 1
TOL = 0.050
OFF = 0.35
TOP_MIN, MAX_FLAG = 0.60, 0.30
W_BARS = 16
THR_LO, THR_HI = 0.12, 0.60
COMMON = 0.50      # V4: additions only where the slot's local share is at least this
GHOST_WIN_S = 0.30  # V5: a no-attack snare peak this close before another is the same hit


def proc_curve(act: np.ndarray) -> np.ndarray:
    """adtof_pytorch NotePeakPickingProcessor: act minus its moving average (10 frames before, 1 after)."""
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


def prf(ref: np.ndarray, est: np.ndarray) -> tuple[float, float, float]:
    m = match(ref, est)
    p, r = m / max(1, len(est)), m / max(1, len(ref))
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def slot_of(t, origin, step):
    k = np.round((np.asarray(t) - origin) / step).astype(int)
    return k % 16, k // 16


def ghost_merge(v2: np.ndarray, f, att_thr: float | None, window_s: float, gated: bool) -> np.ndarray:
    """Drop a snare peak with another within window_s after it and no attack of its own (the suspect
    map's onset-strength bands and attack threshold). Ungated or no threshold: unchanged."""
    if not gated or att_thr is None or not len(v2):
        return v2
    hop = float(f["os_hop_s"][0])
    bands = []
    for band in ("low", "mid"):
        for src in ("mix", "drums"):
            x = np.asarray(f[f"os_{band}_{src}"], np.float32)
            bands.append(x / (np.percentile(x, 99.5) or 1.0))
    m = min(len(b) for b in bands)
    att_all = np.max(np.vstack([b[:m] for b in bands]), axis=0)

    def attack(t: float) -> float:
        i0, i1 = max(0, int((t - 0.02) / hop)), min(m, int((t + 0.02) / hop) + 1)
        return float(att_all[i0:i1].max()) if i1 > i0 else 0.0
    keep = [t for j, t in enumerate(v2)
            if not ((v2[j + 1] - t if j + 1 < len(v2) else 9.0) <= window_s and attack(t) < att_thr)]
    return np.array(keep)


def load_act(path: Path) -> np.ndarray:
    z = np.load(path)
    if list(z["classes"]) != ["kick", "snare", "tom", "hihat", "cymbal"] or int(z["fps"][0]) != FPS:
        raise ValueError(f"{path}: unexpected classes {list(z['classes'])} or fps {z['fps']}")
    return z["act"].astype(np.float32)


def stock(act: np.ndarray) -> dict[int, np.ndarray]:
    """V0: ADTOF's own picks (times in s) for every class."""
    return {c: np.array(pick(proc_curve(act[:, c]), THR[c])) / FPS for c in range(5)}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--edm", type=Path, default=Path(__file__).resolve().parents[1] / "edm")
    ap.add_argument("--features", type=Path, help="the suspect map's feature files (<stem>.npz); without them V3 is skipped")
    a = ap.parse_args()
    edm, feats_dir = a.edm, a.features
    rows = []
    for actf in sorted((edm / "drums_adtof_act").glob("*.npz")):
        stem = actf.stem
        act = load_act(actf)
        assert act.ndim == 2 and act.shape[1] == 5, act.shape
        procs = [proc_curve(act[:, c]) for c in range(5)]
        v0 = stock(act)
        lab = json.loads((edm / "drums_adtof" / f"{stem}.kick_weighted.json").read_text())
        ref = {c: np.array(sorted(o["time"] for o in lab["onsets"] if o["type"] == n)) for c, n in ((KICK, "kick"), (SNARE, "snare"))}
        parity = {c: (match(ref[c], v0[c], 0.010), len(ref[c]), len(v0[c])) for c in (KICK, SNARE)}

        g = json.loads((edm / "drums_suspect" / f"{stem}.json").read_text())["grid"]
        step, origin = g["beat_s"] / 4, g["origin_s"]
        sl_k, bar_k = slot_of(v0[KICK], origin, step)
        sl_s, bar_s = slot_of(v0[SNARE], origin, step)
        bars = sorted(set(bar_k) | set(bar_s))
        occ = {}
        for s, b in zip(sl_s, bar_s):
            occ.setdefault(b, set()).add(int(s))
        nb = len(bars)
        share = np.array([sum(1 for b in bars if s in occ.get(b, ())) for s in range(16)]) / max(1, nb)
        n_off = sum(1 for s in sl_s if share[s] < OFF)
        gated = share.max() >= TOP_MIN and n_off / max(1, len(sl_s)) <= MAX_FLAG

        # V1
        v1 = v0[SNARE][np.array([share[s] >= OFF for s in sl_s], bool)] if gated and len(sl_s) else v0[SNARE]

        # V2: a per-frame snare threshold from the slot's local share (V0, +-16 bars), as prior odds
        n = len(procs[SNARE])
        thr = np.full(n, THR[SNARE], np.float32)
        share_local: dict[int, np.ndarray] = {}
        if gated:
            fr_t = np.arange(n) / FPS
            fsl, fbar = slot_of(fr_t, origin, step)
            for b in set(fbar.tolist()):
                lo, hi = b - W_BARS, b + W_BARS
                win = [x for x in bars if lo <= x <= hi]
                if len(win) < 4:
                    share_local[b] = share
                else:
                    share_local[b] = np.array([sum(1 for x in win if s in occ.get(x, ())) for s in range(16)]) / len(win)
            for i in range(n):
                p = (share_local[fbar[i]][fsl[i]] * nb + 0.5) / (nb + 1)  # smoothed, never 0 or 1
                p = min(max(p, 1e-3), 1 - 1e-3)
                odds = (1 - p) / p  # against a 50% slot (odds 1)
                thr[i] = min(max(THR[SNARE] * odds, THR_LO), THR_HI)
        v2_idx = pick(procs[SNARE], thr)
        v2 = np.array(v2_idx) / FPS

        # V3: ghost merge on V2 (attack from the suspect features, threshold = the map's own)
        feats = None if feats_dir is None else np.load(feats_dir / f"{stem}.npz")
        v3 = None if feats is None else ghost_merge(v2, feats, g.get("attack_threshold"), 0.75 * step, gated)

        # V4: V1's removals, plus V2's additions only in common slots
        v4 = v1
        if gated:
            add = []
            for t in v2:
                if len(v0[SNARE]) and np.min(np.abs(v0[SNARE] - t)) <= TOL:
                    continue
                sl, bar = slot_of(t, origin, step)
                if share_local.get(int(bar), share)[int(sl)] >= COMMON:
                    add.append(t)
            v4 = np.sort(np.concatenate([v1, np.array(add)])) if add else v1
        # V5: V4 with the absolute-time ghost merge
        v5 = None if feats is None else ghost_merge(v4, feats, g.get("attack_threshold"), GHOST_WIN_S, gated)

        row = {"track": stem, "gated": bool(gated), "top": round(float(share.max()), 2),
               "parity_kick": parity[KICK], "parity_snare": parity[SNARE],
               "snares": {"v0": len(v0[SNARE]), "v1": len(v1), "v2": len(v2), "v3": None if v3 is None else len(v3),
                          "v4": len(v4), "v5": None if v5 is None else len(v5)}}
        hf = edm / "drums_human" / f"{stem}.drums.json"
        if hf.is_file():
            h = json.loads(hf.read_text())
            hs = np.array(sorted(o["time"] for o in h["onsets"] if o["type"] == "snare"))
            hk = np.array(sorted(o["time"] for o in h["onsets"] if o["type"] == "kick"))
            if h.get("complete"):
                row["complete"] = {k: [round(x, 3) for x in prf(hs, v)] for k, v in
                                   (("v0", v0[SNARE]), ("v1", v1), ("v2", v2), ("v3", v3), ("v4", v4), ("v5", v5)) if v is not None}
                row["kick_v0"] = [round(x, 3) for x in prf(hk, v0[KICK])]
            else:
                added = np.array([t for t in hs if not len(ref[SNARE]) or np.min(np.abs(ref[SNARE] - t)) > TOL])
                row["added_recall"] = {k: f"{match(added, v)}/{len(added)}" for k, v in
                                       (("v0", v0[SNARE]), ("v1", v1), ("v2", v2), ("v3", v3), ("v4", v4), ("v5", v5)) if v is not None}
        rows.append(row)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
