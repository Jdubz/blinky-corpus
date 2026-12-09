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
V1k V1 with the gate read from the snares that don't co-fire with a V0 kick (+-30 ms): the open
    hypothesis after techno-machine-drum, whose kick doubles inflate the gate.
V6  the kick-coincidence test, then V1: drop a V0 snare within 30 ms of a V0 kick whose 1.5-5 kHz
    energy share (drum_review_diff.sound) is under KICK_CRACK_X times the median of the track's lone
    kicks (no V0 snare within 50 ms), then apply V1 with its slot shares and gate read from the snares
    left. KICK_CRACK_X was fixed on the first four complete reviews only (2026-11-30). Needs --audio.
V7  V1, keeping only the snares that ADTOF on the drum stem (edm/drums_adtof_stem/) also has within
    +-50 ms. No parameter of its own; defined after all eight complete reviews were seen, so the next
    review is its test.
Every parameter is fixed without the labels it is scored on, except V6's KICK_CRACK_X (fitted on the
first four complete reviews: V6's scores there are in-sample, held out only on the rest) and V5's window
(informed by reggaeton). Results and what they mean: docs/DRUM_LABEL_FINDINGS.md. ``changed`` is each
variant's share of V0's snares removed or added (matched within 50 ms): the "no unreviewed track changes by
more than 30%" check.

    python scripts/adtof_post.py [--edm edm] [--features DIR] [--audio]

Needs numpy; --audio needs ffmpeg (it decodes the 18 mixes).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# The picker, the grid, the gate, V1 and V2 are blinky_scoring's: one copy for this script, the suspect
# map and blinky_time's training labels.
from blinky_scoring.adtof_refine import (  # noqa: E402,F401  (names re-exported for the tests)
    FPS, KICK, SNARE, THR, TOL, changed, gate, hard_rule, match, near_any, pick, prf, proc_curve,
    local_shares, slot_of, slot_shares, stock, v2_threshold,
)

COMMON = 0.50      # V4: additions only where the slot's local share is at least this
GHOST_WIN_S = 0.30  # V5: a no-attack snare peak this close before another is the same hit
KICK_CO = 0.030     # V1k, V6: a snare this close to a kick co-fires with it
LONE_KICK = 0.050   # V6: a lone kick has no snare this close
KICK_CRACK_X = 5.5  # V6: arg max of mean snare F on the first four complete reviews over 1.5-8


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


def kick_doubles(snares: np.ndarray, kicks: np.ndarray, crack) -> np.ndarray:
    """V6's test: a mask of the snares that co-fire with a kick and carry under KICK_CRACK_X times the
    1.5-5 kHz share of the track's lone kicks. crack(t) is that share 60 ms after t (None at the end).
    No lone kick, nothing is a double."""
    lone = [c for c in (crack(t) for t in kicks if not near_any(snares, t, LONE_KICK)) if c is not None]
    if not lone:
        return np.zeros(len(snares), bool)
    ref = float(np.median(lone))
    out = []
    for t in snares:
        c = crack(t)
        out.append(near_any(kicks, t, KICK_CO) and c is not None and c < KICK_CRACK_X * ref)
    return np.array(out, bool)


def track_variants(edm: Path, stem: str, feats=None, crack=None) -> dict:
    """Every variant's snares (s) for one track, V0's kicks, the gate and V0's slot shares. feats: the
    suspect map's features (V3, V5); crack: t -> 1.5-5 kHz share (V6). Without them those are None."""
    act = load_act(edm / "drums_adtof_act" / f"{stem}.npz")
    assert act.ndim == 2 and act.shape[1] == 5, act.shape
    procs = [proc_curve(act[:, c]) for c in range(5)]
    v0 = stock(act)
    g = json.loads((edm / "drums_suspect" / f"{stem}.json").read_text())["grid"]
    step, origin = g["beat_s"] / 4, g["origin_s"]
    share, sl_s, bars, occ = slot_shares(v0[SNARE], v0[KICK], origin, step)
    gated = gate(share, sl_s)
    v1, _ = hard_rule(v0[SNARE], v0[KICK], origin, step)

    # V2: a per-frame snare threshold from the slot's local share (V0, +-16 bars), as prior odds
    n = len(procs[SNARE])
    thr = v2_threshold(n, v0[KICK], v0[SNARE], origin, step) if gated else np.full(n, THR[SNARE], np.float32)
    v2 = np.array(pick(procs[SNARE], thr)) / FPS

    # V3: ghost merge on V2 (attack from the suspect features, threshold = the map's own)
    v3 = None if feats is None else ghost_merge(v2, feats, g.get("attack_threshold"), 0.75 * step, gated)

    # V4: V1's removals, plus V2's additions only in common slots
    v4 = v1
    if gated:
        share_local = local_shares(set(slot_of(v2, origin, step)[1].tolist()), bars, occ, share)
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

    # V1k: the gate read from the snares that don't co-fire with a kick
    kick_free = np.array([t for t in v0[SNARE] if not near_any(v0[KICK], t, KICK_CO)])
    v1k, _ = hard_rule(v0[SNARE], v0[KICK], origin, step, gate_from=kick_free)
    # V6: the kick-coincidence test, then V1 on what's left
    v6 = None
    if crack is not None:
        kept = v0[SNARE][~kick_doubles(v0[SNARE], v0[KICK], crack)]
        v6, _ = hard_rule(kept, v0[KICK], origin, step)
    # V7: V1, confirmed by ADTOF on the drum stem
    sdoc = json.loads((edm / "drums_adtof_stem" / f"{stem}.kick_weighted.json").read_text())
    stem_sn = np.array(sorted(o["time"] for o in sdoc["onsets"] if o["type"] == "snare"))
    v7 = np.array([t for t in v1 if near_any(stem_sn, t, TOL)])

    s = {"v0": v0[SNARE], "v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5, "v1k": v1k, "v6": v6, "v7": v7}
    return {"s": s, "kick": v0[KICK], "gated": gated, "share": share}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--edm", type=Path, default=Path(__file__).resolve().parents[1] / "edm")
    ap.add_argument("--features", type=Path, help="the suspect map's feature files (<stem>.npz); without them V3 and V5 are skipped")
    ap.add_argument("--audio", action="store_true", help="decode the mixes (ffmpeg) for V6's kick-coincidence test; without it V6 is skipped")
    a = ap.parse_args()
    edm, feats_dir = a.edm, a.features
    if a.audio:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import drum_review_diff as drd
    rows = []
    for actf in sorted((edm / "drums_adtof_act").glob("*.npz")):
        stem = actf.stem
        feats = None if feats_dir is None else np.load(feats_dir / f"{stem}.npz")
        crack = None
        if a.audio:
            y = drd.decode(edm / f"{stem}.mp3")

            def crack(t: float, y=y) -> float | None:
                snd = drd.sound(y, float(t))
                return None if snd is None else snd["crack"]
        tv = track_variants(edm, stem, feats, crack)
        sn, v0k = tv["s"], tv["kick"]
        lab = json.loads((edm / "drums_adtof" / f"{stem}.kick_weighted.json").read_text())
        ref = {c: np.array(sorted(o["time"] for o in lab["onsets"] if o["type"] == n)) for c, n in ((KICK, "kick"), (SNARE, "snare"))}
        parity = {KICK: (match(ref[KICK], v0k, 0.010), len(ref[KICK]), len(v0k)),
                  SNARE: (match(ref[SNARE], sn["v0"], 0.010), len(ref[SNARE]), len(sn["v0"]))}
        present = {k: v for k, v in sn.items() if v is not None}
        row = {"track": stem, "gated": tv["gated"], "top": round(float(tv["share"].max()), 2),
               "parity_kick": parity[KICK], "parity_snare": parity[SNARE],
               "snares": {k: None if v is None else len(v) for k, v in sn.items()},
               "changed": {k: round(changed(sn["v0"], v), 3) for k, v in present.items() if k != "v0"}}
        hf = edm / "drums_human" / f"{stem}.drums.json"
        if hf.is_file():
            h = json.loads(hf.read_text())
            hs = np.array(sorted(o["time"] for o in h["onsets"] if o["type"] == "snare"))
            hk = np.array(sorted(o["time"] for o in h["onsets"] if o["type"] == "kick"))
            if h.get("complete"):
                row["complete"] = {k: [round(x, 3) for x in prf(hs, v)] for k, v in present.items()}
                row["kick_v0"] = [round(x, 3) for x in prf(hk, v0k)]
            else:
                added = np.array([t for t in hs if not len(ref[SNARE]) or np.min(np.abs(ref[SNARE] - t)) > TOL])
                row["added_recall"] = {k: f"{match(added, v)}/{len(added)}" for k, v in present.items()}
        rows.append(row)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
