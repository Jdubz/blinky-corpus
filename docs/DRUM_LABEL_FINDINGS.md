# What the human review of ADTOF's drum labels shows

A running record of what reviewers change when they correct ADTOF's drum labels (`edm/drums_adtof/` → `edm/drums_human/`, #4). It's for the next revisions of the seeds, the suspect map (`scripts/drum_suspect.py`) and blinky's own drum detection (blinky-firmware#8).

Rerun it as more tracks are finished: `python scripts/drum_review_diff.py` (every complete human file; `--json` for each hit's numbers). Update this page when a new track confirms or contradicts something here.

## What a snare is (owner, 2026-11-29)

- **A snare is a transient spike.** It has a harder attack than a hi-hat.
- **It shows up more prominently in the mix.** Snares are the "talking drum": they're used to cut through the mix, where hats don't.
- **Every track's snare sounds different.** No fixed spectral template or band threshold holds across tracks; judge a snare against the track's own snares.
- **Almost all false positives are breaks in very consistent patterns.** EDM drum patterns repeat bar after bar. A snare in a slot the track never otherwise uses is most likely not a snare.

The data below agrees with all four.

## Tracks reviewed so far

Two complete tracks, 2026-11-29: `edm-trap-electro` (139 BPM) and `reggaeton-fuego-lento` (92 BPM, gridded at 184). Matching is within ±50 ms.

| | kicks: precision / recall | snares: precision / recall | snares removed / added |
|---|---|---|---|
| edm-trap-electro | 0.995 / 0.979 | **0.754** / 0.969 | 61 / 6 |
| reggaeton-fuego-lento | 0.939 / 0.951 | **0.773** / 1.000 | 20 / 0 |

- **ADTOF's kicks are close to right; its snares have too many hits.** The reviewers deleted far more than they added.
- **No kept hit was moved:** the median move was 0 ms. Either ADTOF's timing is right or timing isn't being reviewed yet. Worth a look on the next track.
- **ADTOF on the drum stem is worse on snares** (`drums_adtof_stem/`): precision 0.606 and 0.716. It flags most of the same false snares (51 of 61, 17 of 20) and adds more. Keep the mix-level run as the seed.

## Two failure modes

The false snares weren't random. Each track had one dominant cause.

**edm-trap-electro: hi-hats and percussion labelled snare.**
- **They come with hats:** 58 of the 61 removed snares fire with an ADTOF hi-hat (±20 ms). Only 3 of the 115 snares without a hat were wrong.
- **They lack the crack:** kept snares carry a median 22% of their energy in 1.5–5 kHz, removed ones 5%. Relative to the track's confident snares, that's 0.22 against 0.93.
- **They're weaker:** attack +1.9 dB against +3.5 dB, and prominence (level against the surrounding 2 s) +1.7 dB against +2.5 dB.
- **They're spread evenly through the track** (the reviewer's note: "a lot of false positives in the snares throughout the track").

**reggaeton-fuego-lento: a ghost snare one 16th before the real one.**
- **Always the same gap:** 18 of the 20 removed snares sit 170–190 ms before the next ADTOF snare, about one 16th at this tempo.
- **Nothing new there:** about 0 dB of attack (kept snares: +7.2 dB), with 93% of the energy below 150 Hz. That's the bass under it, not a hit: ADTOF peaked twice on one snare.
- **The crack measure doesn't separate them here.** This track's real snares are low and dull (3.6% in 1.5–5 kHz), so a fixed crack threshold would delete them all.

## What separates them

Each rule was tried on both tracks. Precision, recall and F-score are against the human labels.

| rule (drop the ADTOF snare if…) | trap P / R / F | reggaeton P / R / F |
|---|---|---|
| nothing (ADTOF as is) | 0.754 / 0.969 / 0.848 | 0.773 / 1.000 / 0.872 |
| **it's in a 16th slot ADTOF's own snares use in < 35% of bars** (label-free) | **0.984 / 0.959 / 0.971** | **0.971 / 0.985 / 0.978** |
| it fires with a hat and < 15% of its energy is in 1.5–5 kHz | 0.911 / 0.907 / 0.909 | 0.762 / 0.941 / 0.842 |
| its attack is < 1 dB and another snare follows within 200 ms | 0.754 / 0.969 / 0.848 | 0.971 / 1.000 / 0.986 |
| it's far from the track's confident snares' spectrum | no help | 1.000 / 0.985 / 0.993 |

- **The pattern break is the strongest signal, in both tracks.** It needs no labels: the slot shares come from ADTOF's own snares on the track's fitted grid (the suspect map's `grid`).
  - Measured against the human pattern, 58 of the 61 trap false snares and 18 of the 20 reggaeton ones sit in slots the track's real snares use in under 25% of bars. Only 2 of 187 and 1 of 68 kept snares do.
  - The 35% cut is from two tracks. Real fills break patterns too, so use it to flag a snare for review, not to delete it.
- **Attack separates them in both tracks;** a fixed spectral band doesn't. Spectral checks only work relative to the track's own snares.
- **Prominence separates them on the trap track only.** On the reggaeton track, a 60 ms window is dominated by the bass.

## What to do with it

- **The suspect map** (`scripts/drum_suspect.py`) should rank snares in rarely used slots, and snares with no attack, as suspect. That points reviewers at these false snares first.
- **The reviewer** shows the beat grid behind the lanes (blinky_time labels-service), so pattern breaks are visible at a glance.
- **Blinky's own snare detection (blinky-firmware#8):**
  - a snare needs a fresh attack, not just energy;
  - judge its spectrum against the track's running snare profile, not a fixed band;
  - a hat-like transient without the crack isn't a snare;
  - a second snare peak within a 16th, with no attack, is the same hit;
  - a hit that breaks a pattern the track has held for many bars needs more evidence.

  Check each against the literature before building it (blinky_time `docs/` research notes), and measure on the whole corpus, not these two tracks.
- **Re-run and update this page** as each track is completed. Two tracks show the failure modes but don't fix any threshold.
