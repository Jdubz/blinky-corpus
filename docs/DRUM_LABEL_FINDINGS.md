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

Two complete tracks, 2026-11-29: `edm-trap-electro` (139 BPM) and `reggaeton-fuego-lento` (92 BPM, gridded at 184); two more on 2026-11-30 (dnb-energetic-breakbeat, techno-machine-drum: the validation below). Matching is within ±50 ms.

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

## The pattern break needs a gate

Applied label-free to all 18 tracks, the 35% rule removes about the share of snares the owner removed on the two reviewed tracks (24% and 22%, against 25% and 23%). On 5 of the other 16 tracks it would flag half or all of the snares:
- breakbeat-drive, dubstep-edm-halftime, techno-dub-groove and techno-minimal-emotion: no snare slot is used in more than 57% of the bars;
- trance-party: it would flag 78 of 156 snares.

Either the grid or pattern period is wrong there, or those "snares" are all percussion; nobody has reviewed them yet. A pattern break is rare by definition, so the rule applies only where the track has one dominant snare pattern:
- the top snare slot is in at least 60% of the bars;
- the rule would flag at most 30% of the snares.

13 of the 18 tracks pass. Both thresholds come from ADTOF's own output across all 18 tracks, without labels.

ADTOF also fails the other way: on dnb-energetic-breakbeat, 26 of the 27 snares the owner added had been labelled hi-hat by ADTOF. A rule that only deletes can't fix that.

## In the suspect map (schema 3, 2026-11-30)

`scripts/drum_suspect.py` now flags each pattern-break snare on a gated track, as `unexpected` in its bar with the time and the slot share, at full weight in the bar's score. The gate's verdict and the snare slot shares are `grid.pattern`.

On the reviewed tracks:
- edm-trap-electro: 58 of its 60 flags were snares the owner removed (recall 0.95);
- reggaeton-fuego-lento: 18 of 18 (recall 0.90).

The bar tiers improve less, because the trap track's false snares are spread over almost every bar. Marking the flagged hits themselves in the reviewer is what helps. Numbers: `edm/drums_suspect/PROVENANCE.json`, "evaluation_2026-11-30".

## Correcting the labels themselves (researched 2026-11-30, not built)

What fits our setup, ranked:
1. **Keep ADTOF, but keep its frame activations, and re-decide snares from them** (activations kept since 2026-11-30, `edm/drums_adtof_act/`; first experiment below).
   - Today `drums_adtof/` comes from blinky_time's `ml-training/scripts/adtof_labels.py`, which computes the activations and throws them away. The Spark's `transcribe` job can return them (`"activations": true`).
   - Then a per-slot threshold, lower in the track's common slots and higher in rare ones, recovers misses as well as dropping false snares.
   - Merge a no-attack peak within ¾ of a 16th before a stronger one, ADTOF's double peak: its peak picking combines only within 20 ms.
   - Apply only on gated tracks.
   - ADTOF picked its thresholds by grid search on its own validation data, and electronic music is its weakest material (F 0.65 on RBMA13, against 0.85+ on acoustic sets; Riley & Dixon 2025).
2. **Judge a flagged hit against a per-track snare prototype** built from confident hits (Yoshii, Goto & Okuno 2007), mainly to keep real fills.
3. **Use the drum stem only as a source of extra recall** in common slots.
4. **Don't swap models yet.** Nothing that runs here is shown to beat ADTOF on electronic music.

**The first experiment:**
1. Re-run ADTOF on the 18 mixes as a Spark `transcribe` job, keeping activations.
2. Check that stock peak picking reproduces `drums_adtof/`.
3. Score four variants without tuning on the reviewed labels: stock, the hard rule, the per-slot threshold with the gate, and that plus the ghost merge.
4. Adopt only if snare F beats the hard rule on every complete track, kicks are unchanged, dnb's added snares are recovered, and no unreviewed track changes by more than 30%.

**The first experiment, run 2026-11-30** (`scripts/adtof_post.py`; activations in `edm/drums_adtof_act/`):
- **Parity holds.** ADTOF re-run on the Spark with activations kept, re-picked with a copy of its own picker, reproduces `drums_adtof/` on all 18 tracks within 10 ms (one kick of 323 differs). `tests/test_adtof_act.py` holds it there.
- **Results** (snare F, every parameter fixed before scoring):

| | edm-trap-electro | reggaeton-fuego-lento | dnb-energetic-breakbeat: the owner's 28 added snares found |
|---|---|---|---|
| V0 stock | 0.848 | 0.872 | 0/28 |
| V1 hard rule (35%) | 0.971 | **0.978** | 0/28 |
| V2 per-slot threshold | **0.974** | 0.924 | **13/28** |
| V3 V2 + ghost merge | 0.974 | 0.924 | 13/28 |

- **Not adopted:** V2 and V3 fail the rule set beforehand (beat V1 on every complete track). Kicks are untouched (trap 0.987, reggaeton 0.945). No unreviewed track changes by more than 30% (afrobeat 29%, the most).
- **What V2 shows:**
  - The per-slot threshold recovers real misses: 13 of the 28 snares ADTOF missed on dnb, which no deleting rule can find.
  - On reggaeton it keeps most of the ghost snares. Their slot (31% of bars) is common enough that the odds-scaled threshold, capped at 0.6, still lets their strong double peaks through. The hard rule drops them.
- **Why V3 changed nothing:** the ghost-merge window is ¾ of a *grid* 16th. reggaeton's grid runs at double time (184 BPM; the music is ~92), so the window is 61 ms, while its ghosts sit 170–190 ms before the real snare. The window must come from the music's 16th, or from the attack evidence alone, not the grid.
- **Next, to validate on the next completed review (no tuning on these two):**
  - V4: V1's removals plus V2's additions only in the track's common slots (share ≥ 50%), so recall gains without letting rare-slot ghosts back;
  - a ghost merge whose window doesn't depend on the grid's octave.

  Adopt V4 only if it beats V1 on every complete track, the newly completed one included.

**Validation on two more complete reviews (2026-11-30):** dnb-energetic-breakbeat and techno-machine-drum, scored after V4 and V5 were committed.

| snare F (P, R) | V0 stock | V1 hard rule | V2 per-slot δ | V4 combined |
|---|---|---|---|---|
| edm-trap-electro | 0.848 | 0.971 | 0.974 | **0.974** |
| reggaeton-fuego-lento | 0.872 | **0.978** | 0.924 | 0.971 |
| dnb-energetic-breakbeat (unseen) | 0.785 (0.76, 0.81) | 0.897 (1.00, 0.81) | 0.946 | **0.946** (1.00, 0.90) |
| techno-machine-drum (unseen) | **0.536** (0.37, 0.98) | 0.491 (0.34, 0.86) | 0.543 | 0.483 (0.34, 0.86) |

- **Not adopted:** V4 beats V1 on dnb (+0.05: V1's removals plus recovered misses) and on trap. It trails V1 on reggaeton (−0.007) and on techno-machine-drum. V5 equals V4 everywhere: once V1 has removed the off-pattern ghosts, the ghost merge has nothing left.
- **dnb:** all 40 snares the owner removed are off-pattern (slot share 0), the hard rule's precision is 1.00, and V4 recovers 9 more of the misses.
  - The owner's note: "as soon as the high pass filter engages we get a lot of false positive snares".
  - ADTOF also called 29 of the real snares hi-hats, and 116 of the 126 it got right co-fire with a hat.
- **techno-machine-drum, a failure mode the pattern rule can't see:** ADTOF labels the kick as a snare as well.
  - 67 of the 82 removed snares sit on a human kick (±30 ms), with 94% of their energy below 150 Hz and 0.3% in 1.5–5 kHz.
  - The real snares carry 10% in 1.5–5 kHz. Relative to the confident snares that is 0.92 against 0.03.
  - Those doubles sit on the kick slots, so they *are* the pattern. The rule removes real snares instead (recall 0.98 → 0.86).
  - The owner's note: two different snares, "a hard clap and a soft snare", both real, unlike the prominent shakers (labelled hi-hat by ADTOF).
- **What it shows about the gate:** it reads ADTOF's own snare pattern, and kick doubles inflate it. machine-drum's ADTOF snares look 83% dominant, while the real snares sit in 35–37% of bars. A gate built from snares that don't co-fire with a kick would have refused this track. A hypothesis, to check on the next review.
- **What it shows about track-relative features:** the "confident snare" reference (no hat co-fire, attack ≥ 2 dB) picked the wrong class on dnb, whose real snares co-fire with hats. Relative crack came out *inverted* there: real 0.09, false 0.44. Seeding a per-track reference from the detector's own hits is the self-confirmation trap the literature warns about. An anchored seed or a teacher (blinky-firmware `docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md`) is needed.
- **Four failure modes now, one per track:**
  - hats and percussion labelled snare (trap);
  - ghost double peaks (reggaeton);
  - filter-sweep false snares, plus real snares labelled hi-hat (dnb);
  - kicks double-labelled as snares (techno-machine-drum).

  The pattern break catches the first three. The fourth needs a kick-coincidence test against the track's own kick spectrum.

**At corpus scale without review:** only the ghost merge and the gated per-slot threshold are safe to apply automatically, and each changed hit records why. Everything else flags.

## What to do with it

- **The suspect map** flags pattern-break snares (done, schema 3, above). Still to add: snares with no attack, the ghost peak.
- **The reviewer** shows the beat grid behind the lanes (blinky_time labels-service). Next, it should mark the suspect map's flagged hits themselves.
- **Blinky's own snare detection (blinky-firmware#8):**
  - a snare needs a fresh attack, not just energy;
  - judge its spectrum against the track's running snare profile, not a fixed band;
  - a hat-like transient without the crack isn't a snare;
  - a second snare peak within a 16th, with no attack, is the same hit;
  - a hit that breaks a pattern the track has held for many bars needs more evidence.

  Check each against the literature before building it (blinky_time `docs/` research notes), and measure on the whole corpus, not these two tracks.
- **Re-run and update this page** as each track is completed. Two tracks show the failure modes but don't fix any threshold.
