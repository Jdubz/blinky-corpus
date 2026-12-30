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

Eight complete tracks. `edm-trap-electro` (139 BPM) and `reggaeton-fuego-lento` (92 BPM, gridded at 184), 2026-11-29; `dnb-energetic-breakbeat` and `techno-machine-drum`, 2026-11-30; `dnb-liquid-jungle`, `dubstep-edm-halftime`, `trance-goa-mantra` and `trance-party`, reviewed after every variant below up to V5 was fixed, so they are the unseen set ("Eight complete reviews" below). Matching is within ±50 ms.

| | kicks: precision / recall | snares: precision / recall | snares removed / added |
|---|---|---|---|
| edm-trap-electro | 0.995 / 0.979 | **0.754** / 0.969 | 61 / 6 |
| reggaeton-fuego-lento | 0.939 / 0.963 | **0.773** / 1.000 | 20 / 0 |
| dnb-energetic-breakbeat | 0.929 / 1.000 | 0.759 / **0.813** | 40 / 29 |
| techno-machine-drum | 0.912 / 1.000 | **0.369** / 0.980 | 82 / 1 |
| dnb-liquid-jungle | 1.000 / 1.000 | 0.737 / 0.861 | 51 / 23 |
| dubstep-edm-halftime | 0.993 / 1.000 | **0.493** / **0.515** | 35 / 32 |
| trance-goa-mantra | 1.000 / 1.000 | 0.808 / 1.000 | 19 / 0 |
| trance-party | 0.859 / 0.995 | **0.327** / 0.895 | 105 / 6 |

- **ADTOF's kicks are close to right; its snares have too many hits.** Kick recall is at least 0.963 everywhere. The reviewers deleted 413 snares and added 97.
- **Timing isn't something the reviews correct.** On 2026-11-30 the reviewer re-snapped every track to the grid and then the strongest 150 Hz–5 kHz attack within 15 ms (blinky_time `labels-service/README.md`).
  - Kept hits sit a median 2.4–4.5 ms from ADTOF on the complete tracks, and 2.3–4.4 ms on the ten nobody has reviewed (`scripts/drum_label_stats.py`, in `docs/drum_label_stats.json` with the shares below).
  - Hits more than 10 ms from ADTOF: 3.8% on complete tracks, 3.5% on unreviewed ones. None anywhere is more than 20 ms away.
  - So ADTOF's placement holds to within its 10 ms frame, and any move the owner made is too small to tell apart from the snap.
- **ADTOF on the drum stem** (`drums_adtof_stem/`) has better snares than the mix on 5 of the 8 tracks: dubstep 0.830 F against 0.504, trance-party 0.681 against 0.479, techno-machine-drum 0.686 against 0.536. It is worse on the trap, reggaeton and goa tracks (0.752 against 0.848 on trap), and its kicks are worse (techno-machine-drum precision 0.66, reggaeton recall 0.81). Neither run is the better seed on its own; V7 below uses the stem to confirm the mix.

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
- **Parity holds.** ADTOF re-run on the Spark with activations kept, re-picked with a copy of its own picker, reproduces `drums_adtof/` on all 18 tracks within 10 ms, with two exceptions: amapiano-vibez re-picks 323 of its 324 kicks, and trance-party re-picks 157 snares against `drums_adtof/`'s 156. That one snare is why trance-party's stock snare F is 0.477 in the variant tables and 0.479 in the review diff (`docs/drum_label_stats.json`, "parity"). `tests/test_adtof_act.py` holds it there.
- **Results** (snare F, every parameter fixed before scoring):

| | edm-trap-electro | reggaeton-fuego-lento | dnb-energetic-breakbeat: the owner's 28 added snares found |
|---|---|---|---|
| V0 stock | 0.848 | 0.872 | 0/28 |
| V1 hard rule (35%) | 0.971 | **0.978** | 0/28 |
| V2 per-slot threshold | **0.974** | 0.924 | **13/28** |
| V3 V2 + ghost merge | 0.974 | 0.924 | 13/28 |

- **Not adopted:** V2 and V3 fail the rule set beforehand (beat V1 on every complete track). Kicks are untouched (trap 0.987, reggaeton 0.945). No unreviewed track's snare count changes by more than 30% (afrobeat 29%, the most). Counting removals and additions separately, as `adtof_post.py`'s `changed` now does, V2 changes afrobeat's snares by 42%.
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

  The pattern break catches the first three. The fourth needs a kick-coincidence test against the track's own kick spectrum (tried below, V6: it fails on trance-party).

## Eight complete reviews (2026-11-30)

dnb-liquid-jungle, dubstep-edm-halftime, trance-goa-mantra and trance-party were completed after V1–V5 were frozen. Nothing below was tuned on them. `python scripts/drum_review_diff.py` describes the hits; `python scripts/adtof_post.py --features DIR --audio` scores the variants (DIR: the suspect map's feature files, the Spark job in `edm/drums_suspect/PROVENANCE.json`).

**What the owner changed on the four new tracks:**
- **trance-goa-mantra: off-pattern snares.** 18 of the 19 removed snares sit in slots the real snares never use, 15 of them in slots 0 and 1; 10 sit on a kick. Removed: attack +0.8 dB, 2.2% in 1.5–5 kHz; kept: +2.6 dB, 9%. Nothing added. The pattern break, the known mode.
- **trance-party: kick doubles and off-beat 8ths, outside the pattern.** 105 of 156 snares removed. 59 sit on a kick, in the kick slots (0, 4, 8, 12); 39 of the rest sit on the off-beat 8ths (2, 6, 10, 14). 78 are off the human pattern. The real snares are in slots 4 and 12, in half the bars. The owner's note: "all hits outside of the standard pattern are false positives." Two known modes: kick doubles, and the pattern break.
- **dubstep-edm-halftime: kick doubles, plus snares labelled hi-hat.** 34 of the 35 removed snares sit on a kick and all 35 on a hat, in slots 0, 2, 4 and 14. Of the 32 the owner added, 26 are in the snare's slot (10) and 30 sit on an ADTOF hi-hat. The owner's note: "snares we[re] extremely unreliable." Two known modes at once.
- **dnb-liquid-jungle: a new mode, a false snare that keeps a pattern.** 45 of the 51 removed snares sit in slots 7 and 9, where ADTOF puts a snare in 41% and 39% of the bars. They have no attack (−0.6 dB; kept +1.5 dB), 1% in 1.5–5 kHz, no hat (3 of 51) and no kick (2), and ADTOF on the drum stem has 3 of them (kept: 100 of 143). It's a recurring non-drum sound, not a drum, and its slots are over the 35% cut, so the pattern break can't see it.
  - The 23 snares the owner added are all in slot 10: the ghost snare before the second snare (the owner's note: "slightly different and easy to miss"). At every one of them ADTOF had a kick and a hi-hat, and no snare.

Across the eight tracks, 337 of the 413 removed snares are off the human pattern (slot share < 25%) and 183 sit on a human kick (±30 ms).

**Scores** (snare F against the human labels; the first four rows are the tracks the rules were built on, the last four are unseen):

| snare F | V0 stock | V1 hard rule | V2 per-slot δ | V4 | V5 | V1k | V6 kick test | V7 stem-confirmed |
|---|---|---|---|---|---|---|---|---|
| edm-trap-electro | 0.848 | 0.971 | **0.974** | **0.974** | **0.974** | 0.848 | 0.971 | 0.971 |
| reggaeton-fuego-lento | 0.872 | 0.978 | 0.924 | 0.971 | 0.971 | 0.978 | 0.978 | **0.993** |
| dnb-energetic-breakbeat | 0.785 | 0.897 | **0.946** | **0.946** | **0.946** | 0.897 | 0.897 | 0.893 |
| techno-machine-drum | 0.536 | 0.491 | 0.543 | 0.483 | 0.483 | 0.536 | **0.814** | 0.640 |
| dnb-liquid-jungle | 0.794 | 0.808 | 0.900 | 0.829 | **0.901** | 0.808 | 0.773 | 0.752 |
| dubstep-edm-halftime | 0.504 | 0.504 | 0.504 | 0.504 | 0.504 | 0.504 | **0.667** | 0.654 |
| trance-goa-mantra | 0.894 | 0.994 | 0.988 | 0.994 | 0.994 | 0.894 | **1.000** | 0.994 |
| trance-party | 0.477 | 0.477 | 0.477 | 0.477 | 0.477 | 0.477 | 0.091 | **0.722** |
| mean | 0.714 | 0.765 | 0.782 | 0.772 | 0.781 | 0.743 | 0.774 | **0.827** |
| unreviewed tracks: most changed | — | 27% | 42% | 33% | 34% | 13% | 85% | 44% |

- **Nothing beats V1 on every complete track, so nothing is adopted.**
  - V4 trails V1 on reggaeton (−0.007) and techno-machine-drum (−0.008) and ties on three.
  - V5 equals V4 except on dnb-liquid-jungle, the first track where its ghost merge acts (+0.07).
  - V2 trails V1 on reggaeton (−0.054) and goa (−0.006), and changes afrobeat by 42%. Of the variants never below stock on any track (V2 and V1k), it has the higher mean.
  - V7 has the highest mean, but it is below stock on dnb-liquid-jungle (0.752 against 0.794), trails V1 on two tracks, and changes an unreviewed track by 44%.
- **The gate refused the two tracks where V1 would have helped most.**
  - dubstep: ADTOF's real snare slot is in only 52% of the bars, because half its snares were labelled hi-hat.
  - trance-party: its top slot is in 73% of the bars, but the rule would flag 50% of its snares, against the 30% cap.
  - Without the cap, V1 lifts trance-party from 0.477 to 0.756 and changes nothing else in the 18. The cap is what the owner's note contradicts: here, half the snares are pattern breaks. That comes from one validation track, so it isn't adopted. Check it on the next review.
- **The kick-coincidence test (V6) fails on the unseen tracks.** Its threshold is 5.5 times the lone kicks' 1.5–5 kHz share. On the first four, 5.5 gives the best mean snare F for stock plus the test; for V1 plus the test, 5.0 edges it (0.900 against 0.899; the sweep is `scripts/drum_label_stats.py --audio`, "kick_crack_sweep").
  - It fixes dubstep (0.504 → 0.667), whose kick doubles sit at 1.2 times the lone kicks. Its techno-machine-drum gain (0.536 → 0.814, doubles at 2.3 times) is in-sample: that track is one of the four the threshold was fitted on.
  - It deletes 46 of trance-party's 51 real snares. Its claps sit on the kick with 2.0 times the lone kicks' share, the same as its doubles (1.9). It also removes real ghost snares on dnb-liquid-jungle, which sit on a kick.
  - It would change 72–85% of the snares on three unreviewed four-on-the-floor tracks.
  - A fixed band again fails on one track's snare sound.
- **The kick-free gate (V1k) is rejected.** It refuses techno-machine-drum, as the hypothesis said. It also refuses trap and goa, where V1 gains 0.12 and 0.10: their real snares sit on kicks too.
- **Stem confirmation (V7) wins where ADTOF doubles kicks.** It gains on techno-machine-drum, dubstep and trance-party, where the stem run lacks the doubles. It loses on dnb-liquid-jungle (recall 0.60), where the stem run also misses the ghost snares. Its idea came from seeing all eight diffs, so these numbers aren't an unseen test; it has no parameter. Pre-registered for the next review.
- **The 30% guard doesn't describe the truth.** The owner changed more than 30% of ADTOF's snares on 5 of the 8 tracks (dubstep 97%, trance-party 71%, techno-machine-drum 64%). As a veto it would refuse correct fixes. Keep it as a review trigger: the unreviewed track it flags first is afrobeat-feelgood-groove (V2 42%, V7 38%).

**Kicks need no automatic correction.** Recall is 0.963–1.000. Precision is 0.86–0.94 on four tracks: trance-party 33 extra kicks, techno-machine-drum 22, dnb-energetic-breakbeat 13, reggaeton 5.
- The same pattern break for kicks (slot share < 35%) finds 31 of trance-party's 33 extra kicks without a loss.
- It also flags 28 real kicks on techno-machine-drum, so across the eight tracks only 37 of its 79 flags are wrong kicks (`docs/drum_label_stats.json`, "kick_pattern_break"; `refine()` flags kicks only where the top kick slot is in at least 60% of the bars, which leaves dubstep out).
- An off-beat kick is a target (blinky_time `CLAUDE.md`), so kick pattern breaks are flags only.

## Eleven complete reviews (2026-12-02)

amapiano-vibez, techno-deep-ambience and techno-dub-groove were completed after everything above was fixed, so they are unseen for every variant.

**What the owner changed:**
- **amapiano-vibez: the first track whose kicks were wrong.** ADTOF's kicks score precision 0.69, recall 0.62 (every earlier track: recall ≥ 0.963). Three kick modes, all new:
  - snares also labelled kick: 89 of the 99 removed kicks sit on a human snare (techno-machine-drum's mode, mirrored);
  - whole stretches of kicks missed: 139 added; 150–210 s has 146 human kicks against ADTOF's 75;
  - false kicks in breakdowns: 30–60 s and 210–240 s, 51 ADTOF kicks of which 10 were kept (likely the log drum).
  - 8% of the human kicks have no ADTOF peak at all, even at half its threshold: no re-decision of ADTOF's output can find them.
  - The owner's note: "it had a lot of different potential snare sounds and the bassline at times was very percussive and used as a kick." A drum transcriber hears that bass as bass, so those kicks need a second source (a bass-band onset detector, or the bass stem) on tracks where the bass plays the kick's role.
  - Its snares were nearly right (stock F 0.972; 15 removed, 18 added).
- **techno-deep-ambience: false snares that look like the real ones.** The 38 removed snares sit in the same slots (share 0.44), with the same dull sound (94% below 150 Hz, against 93%), on a hat. The drum-stem run separates them: it has 41 of the 48 real snares and 7 of the 38 false ones.
- **techno-dub-groove: off-pattern false snares on a track the gate refuses.** 22 of the 23 removed are off the human pattern; the gate refuses (top slot 0.27) because ADTOF missed half the real snares (27 added, attack +7.4 dB, which ADTOF had under a hat or not at all).

**Scores** (snare F; all unseen):

| snare F | V0 stock | V1 | V2 | V4 | V6 | V7 |
|---|---|---|---|---|---|---|
| amapiano-vibez | **0.972** | 0.888 | 0.943 | 0.877 | 0.770 | 0.869 |
| techno-deep-ambience | 0.658 | 0.706 | 0.676 | 0.676 | **0.793** | 0.759 |
| techno-dub-groove | 0.537 | 0.537 | 0.537 | 0.537 | **0.542** | 0.522 |

- **V2 is below stock for the first time** (amapiano −0.029). It is the only automatic rule in the training labels; across the 11 tracks it still gains on average (0.716 → 0.765).
- **The pre-registered checks fail:** V7 is below stock on amapiano and dub-groove; V1 without the 30% cap would change nothing here (amapiano and deep-ambience pass the gate with the cap).
- **Every new review has broken a fixed rule again.** Eleven tracks, at least eight failure modes.

## Per-track adaptation, taught by the reviews (prototype, 2026-12-02)

`scripts/adtof_adapt.py` learns the decision instead of fixing a rule, anchored as the literature says adaptation must be (blinky-firmware `docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md`):
1. **Candidates:** ADTOF's kick, snare and hi-hat peaks at half its thresholds, merged within 30 ms. They cover 99–100% of the human snares and kicks on every track but amapiano's kicks (92%).
2. **Features, each relative to the track:** the five activations and their rank in the track, the drum-stem run's picks, co-fire with ADTOF's stock picks, the kick and snare slot shares (also relative to the track's top slot), attack and sound as within-track z-scores, the hit's spectrum against the track's kick, snare and hat prototypes, and V1's and V2's verdicts.
   - No feature may be constant within a track: with a dozen training tracks it only names the track (the grid's fit did, and sent reggaeton to F 0).
3. **The teacher:** a logistic model per class, fitted on the other complete reviews (leave-one-track-out).
4. **Per-track:** the pattern and prototypes re-read from the teacher's answers (round 2); then a model fitted on the track's own confident answers, blended with the teacher in the logit. Adding a hit ADTOF didn't pick needs p > 0.9.

| snare F (held out) | V0 stock | V2 | teacher | V2 where gated, teacher elsewhere |
|---|---|---|---|---|
| amapiano-vibez | **0.972** | 0.943 | 0.915 | 0.943 |
| dnb-energetic-breakbeat | 0.785 | **0.946** | 0.856 | **0.946** |
| dnb-liquid-jungle | 0.794 | **0.900** | 0.827 | **0.900** |
| dubstep-edm-halftime (ungated) | 0.504 | 0.504 | **0.754** | **0.754** |
| edm-trap-electro | 0.848 | **0.974** | 0.786 | **0.974** |
| reggaeton-fuego-lento | 0.872 | **0.924** | 0.913 | **0.924** |
| techno-deep-ambience | 0.658 | 0.676 | **0.752** | 0.676 |
| techno-dub-groove (ungated) | 0.537 | 0.537 | **0.733** | **0.733** |
| techno-machine-drum | 0.536 | **0.543** | 0.450 | **0.543** |
| trance-goa-mantra | 0.894 | **0.988** | **0.988** | **0.988** |
| trance-party (ungated) | 0.477 | 0.477 | **0.518** | **0.518** |
| mean | 0.716 | 0.765 | 0.772 | **0.809** |

- **The teacher wins where every rule failed** (the three ungated tracks and deep-ambience) and **loses where the pattern decides** (trap, both dnb): a cue means opposite things on different tracks (a snare with a hat is false on trap, real on dnb), and one linear model over eleven tracks can't hold both. The per-track step (a model on the track's own confident answers) doesn't recover it: the teacher's confident answers carry its error.
- **V2 on gated tracks, the teacher on ungated ones** has the best mean (0.809) and is below stock only on amapiano, through V2. It was chosen after seeing these numbers, so it is **pre-registered for the next complete review**, not adopted.
- **Kicks:** the teacher leaves them where they are (mean 0.952 against stock 0.948); amapiano's missing kicks have no ADTOF peak to recover.

**On 30 s clips, as the training labels are made (2026-12-02; adopted).** The owner: use the labelling method that scores highest on the reviewed tracks. The training corpus is 30 s clips, so each method was scored that way: the 11 complete tracks cut into 41 consecutive 30 s clips, every clip decided alone, the teacher fitted on the other tracks' clips (`python scripts/adtof_adapt.py`).

| | snare F, mean over tracks | snare F, pooled over clips | kick F, mean |
|---|---|---|---|
| V0 stock | 0.724 | 0.816 | **0.950** |
| V2 (automatic since 2026-12-01) | 0.748 | 0.837 | = stock |
| teacher | 0.778 | 0.833 | 0.939 |
| **V2 where the clip passes the gate, the teacher elsewhere** | **0.789** | **0.852** | — |
| the same, no drum stem (prefixes 07, 09, 11, 13) | 0.759 | 0.828 | — |

- **Adopted for the training labels** (`blinky_scoring.adtof_adapt.label()`, the model `blinky_scoring/adtof_adapt_model.json` fitted on all 41 clips): snares by V2 on gated clips and by the teacher on clips with a grid that fail the gate; ADTOF's labels where a clip has no grid. Kicks and hats stay ADTOF's: the teacher's kicks score lower (0.939 against 0.950).
- **Clips without a drum stem** use a stem-free variant of the teacher (the stem features zeroed in fitting). It beats V2 on the mean over tracks (0.759 against 0.748), the measure every table here uses, but not pooled over clips (0.828 against 0.837, where amapiano's 8 clips weigh most).
- The model is refitted as reviews are completed; each refit is scored the same way before it replaces the frozen one.

## Correcting the training corpus's labels (plan, 2026-11-30)

**The training corpus** (blinky_time `docs/ML_STORAGE_LAYOUT.md`) is 6,093 mp3s in the Spark's object store, at `datasets/blinky-corpus/audio/<id>.mp3` (the store's `datasets/blinky-corpus/MANIFEST.json`; the storage doc's `audio/fma/` is out of date). They are the electronic subset of FMA-medium, 30 s clips (`ml-training/scripts/download_fma.py`): about 51 hours.
- The archive also holds label sets for up to 6,111 tracks (`kick_weighted_drums`, `kick_weighted_clean`, `onsets_consensus`) and HT-Demucs stems for 6,752 (172 GB, also in the store as `datasets/blinky-stems/htdemucs/`).
- Those labels came from the band-onset generator, which blinky_time#284 replaced with ADTOF; they are not training targets (`docs/ML_IMPROVEMENT_PLAN.md`).
- ADTOF itself hasn't labelled the training corpus yet (blinky_time#324). So the refinement comes in with the move to ADTOF, not after it.

**The pipeline:**
1. **Transcribe** every clip with the Spark's `transcribe` job (`"engine": "adtof"`, `"activations": true`), the job that made `edm/drums_adtof_act/`. Do the same on each clip's drum stem. The activations are about 30 KB a clip (30 s × 100 fps × 5 classes, float16), so about 180 MB for the corpus. `ml-training/scripts/adtof_labels.py` throws them away today.
2. **Refine** from the activations alone, with numpy and no audio: the grid fit (`scripts/drum_suspect.py`'s `fit_grid`, from ADTOF's own kicks and snares), the stock picker, and V2 on gated clips.
   - Done: `blinky_scoring/adtof_refine.py` holds the picker, the grid, the gate, V1 and V2, and `refine()`. `scripts/adtof_post.py` and `scripts/drum_suspect.py` import it, and blinky_time's ml-training imports it through its `corpus/` submodule. `tests/test_adtof_refine.py` holds it to `adtof_post.py`'s V2 on all 18 tracks.
   - Bump `adtof_labels.GENERATOR` to version 2 and record the refinement and its parameters.
3. **Record each change.** Every hit V2 adds or removes carries `{"rule": "V2", "slot", "slot_share", "threshold", "activation"}`. A file's other hits are ADTOF's.
4. **Flag, don't change:**
   - V1's pattern breaks (and, uncapped, the ones the 30% cap hides);
   - the ghost merge (V5): on the only track where it acts, 9 of its 49 removals were real ghost snares;
   - snares the stem run lacks (V7);
   - V6's kick doubles;
   - kick pattern breaks;
   - clips where V2 changes more than 30% of the snares.

   Each flag is a per-hit field. Training can ignore it, or mask a ±50 ms window around the hit out of the loss.

**What's automatic:** V2 alone, on gated clips. It is never below stock on any of the eight complete tracks (mean snare F 0.714 → 0.782). The evidence is weaker than "eight out of eight":
- On trap and reggaeton it isn't held out: V2's gate counts snares under the 35% cut, and that cut came from those two tracks.
- On dubstep and trance-party the gate refuses, so V2 is stock by construction, a tie it can't lose. On techno-machine-drum the gain is +0.007.
- The held-out gains are dnb-energetic-breakbeat +0.16, dnb-liquid-jungle +0.11 and trance-goa-mantra +0.09. It also recovers misses: 13 of dnb-energetic-breakbeat's 29 added snares and 7 of dnb-liquid-jungle's 23.
- It fails this page's adoption rule (beat V1 on every track) and the 30% guard on afrobeat. So on edm/ the human labels stay the truth, and afrobeat is the next track to review.
- V1 doesn't beat it on the first four either (mean 0.834 against 0.847; V1 wins only reggaeton), and V1 costs techno-machine-drum 0.045. A rule that can lose to stock doesn't run unreviewed on 6,093 clips.

**30 s clips are much shorter than edm/'s excerpts:** 15–22 bars at 120–175 BPM, against 49–120 bars with a kick or snare on an edm/ track. The check is below ("On 30 s clips").

**Measuring that the refined labels are better:**
1. **On the labels:** leave-one-track-out over the complete tracks. A rule with a fitted parameter is fitted on seven and scored on the eighth, every way round.
   - Adopt only if it is never below stock on any held-out track, its mean snare F is above stock's, kicks are unchanged, and it beats V1 wherever V1 is on.
   - ~~No unreviewed edm/ track should change by more than 30%.~~ Dropped 2026-12-02 (owner): an unreviewed track's labels aren't accurate in any way, so a new rule or feature is designed and measured on complete reviews only. The 30% figures earlier on this page are kept as the record of what was decided then.
   - V2 has nothing fitted to labels except the 35% cut its gate shares with V1 (from trap and reggaeton), so its scores on the other six tracks are held out.
2. **On the training corpus:** the share of snares each rule changes, per clip and in total, next to the eight reviews' 19–97%. Inspect any clip in the top 1%.
3. **On the model:** train the same config three ways: stock ADTOF, V2, and V2 with the flagged hits masked. Compare them on the complete edm/ tracks through blinky-firmware's host tracker harness (the gate in blinky_time `docs/ML_IMPROVEMENT_PLAN.md`). Label F is necessary; only this shows the refinement helps a detector.

**Next reviews:** afrobeat-feelgood-groove (V2 would change 42%). Then one of techno-minimal-01, techno-minimal-emotion and trance-infected-vibes: the kick test would change 72–85% of their snares, so a review shows whether ADTOF doubles the kick there. The pre-registered checks: V7 as it stands, and V1 without the 30% cap.

## On 30 s clips (2026-12-01)

Training decodes each FMA clip whole and chunks it (blinky_time `ml-training/scripts/prepare_dataset.py`), so `refine()` runs once per 30 s clip, on 15–22 bars. `python scripts/adtof_clip_check.py` cuts each edm/ track's stored activations into consecutive 30 s windows (68 clips) and runs `refine()` on each alone, against the full-track run in the same 30 s. Numbers: `docs/adtof_clip_check.json`.

- **The gate agrees with the full track's on 51 of 68 clips.**
  - 13 clips of gated tracks fail it. 7 have no dominant slot in that 30 s (an intro or a breakdown: the top slot in under 60% of the bars). 6 hit the 30% cap, where false snares bunch up.
  - 4 clips of ungated tracks pass it (breakbeat-drive, techno-minimal-emotion twice, trance-party).
- **The tempo fits within 0.5% on 62 clips.** The other 6 lock to 3/2 or 2/3 of it (amapiano-vibez, techno-deep-ambience, techno-minimal-emotion).
  - **Since the grid's 3/2 check (2026-12-04, `adtof_refine.three_halves`), all 68 fit.** A 3/2 lock cuts the pattern at its bar (4 true beats are 6 locked ones), so the check keeps 3/2 or 2/3 of the fitted tempo where the hits repeat clearly better at that tempo's bar. It also undoes the full track's lock on techno-minimal-emotion (192 for the labels' 128, the tempo its suspect map was drawn at). Re-run then on the 15 complete reviews (`docs/adtof_clip_check.json`): the gate agrees on 52 of 68 clips (51 before the check), V2 decisions agree on 90.8% (90.4%), and snare F pooled over the complete tracks' 57 clips is stock 0.779, full-track V2 0.794, per-clip V2 0.788 (0.791 with the old grid on the same reviews: amapiano-vibez's two locked clips now pass the gate, and V2 is below stock on that track).
- **Stock picking is unchanged at the clip edges:** at least 97.7% of the full track's picks in every clip.
- **Where both runs gate, V2 decides 96.8% of the candidate snares the same way;** 90.4% over all clips.
- **Snare F on the complete tracks,** pooled over their 26 clips: stock 0.747, full-track V2 0.823, per-clip V2 0.791. Clips keep 58% of the gain.
  - Per clip, V2 is at or above stock on six of the eight tracks. It is below on techno-machine-drum (0.554 against 0.561: 2 of its 49 real snares dropped) and reggaeton (0.869 against 0.871). trance-party gains (0.500 → 0.555) from its one clip whose gate passes.
  - With clips every 15 s (125, overlapping), the pooled numbers are the same (0.743, 0.823, 0.791) and reggaeton gains (0.878 → 0.910).
- **A grid-confidence guard doesn't help.** It would switch V2 off on clips whose grid puts under 85% of the hits within 12 ms, a cut set without labels from where a clip's tempo disagrees with its track's. On the 125 overlapping clips it switches V2 off on 9 more, removes reggaeton's gain and leaves techno-machine-drum as it was: pooled 0.789 against 0.791. Not adopted.
- **So V2 runs per clip as it is.** What 30 s costs is gain: about a quarter of the clips fail a gate their full track would pass. Its harm is at most 2 real snares in 49, on one track.
- Slicing activations stands in for running ADTOF on the clip itself. Its recurrent context at a clip's edges differs; the pilot run checks that.

**Decoding.** ADTOF (adtof-pytorch's `load_audio_for_model`) and training prep both decode with `librosa.load`, which reads mp3 through libsndfile (mpg123).
- The training clips' headers carry an `Info` tag written by ffmpeg with an encoder delay of 0. The edm/ mp3s have no tag.
- On three training clips and three edm/ tracks, libsndfile 1.2.2 and ffmpeg 7.1 decode the same number of samples with zero lag. So no encoder-delay offset shows between decoders on these files.
- The reviewer's labels sit a signed median of −1.3 to +3.4 ms from ADTOF on every complete track, not the ~25 ms an untrimmed encoder delay would give.
- These are the test box's library versions. The training run labels in the same Spark image that prepares the features, so ADTOF and the mel frames see the same decode.
- **On the Spark (2026-12-01, a probe job in the training image, plus the transcribe engine on the same files):**
  - The training image (`torch-cu130`) decodes through librosa 1.0.0, soundfile 0.14.0 and libsndfile 1.2.2. It has no ffmpeg or audioread, so `librosa.load` can only use libsndfile. Against soundfile itself it shows zero lag on 9 training clips and 3 edm/ tracks, and the 16 kHz load (training prep) against the 44.1 kHz load (ADTOF) also shows zero lag.
  - Sample counts match the test box's libsndfile and ffmpeg exactly (1,323,119 or 1,321,967 per clip). All 9 clips carry an `Info` tag with encoder delay 0.
  - The transcribe engine image (`spark-audio`, where edm/drums_adtof_act/ came from) gives the same decode. On one training clip and one edm/ track its librosa-flux onset envelope matches the training image's to 5e-6 at zero lag (1.45 ms frames). Its ADTOF activations match to 2.5e-4 at zero lag. The engine's 5-decimal rounding accounts for at most 5e-6 of that; the source of the rest wasn't traced.
  - So the offset between label decode and feature decode is 0 samples.

## The training-corpus run (2026-12-01)

blinky_time's `ml-training/adtof_corpus_job.py` runs as Spark `gpu_task` batches, labelling with `refine()` from this repo. Each batch publishes, per clip, the labels and the float16 activations of the mix and the drum stem, plus a `PROVENANCE.json` with the generator: ADTOF commit and weights hash, decoder, refinement version, V2 as the only automatic rule, and the flags.

**The pilot: 58 clips with their stems** (ids 0101xx, 0140xx, 0159xx):
- **All published:** 116 files plus the provenance. Every clip is 2,998–3,001 frames, about 30 s.
- **Picker parity is exact:** the copied picker matches adtof-pytorch's own on all 3,499 kicks, 2,448 snares and 5,501 hi-hats.
- **The labels reproduce:** `refine()` re-run on the test box from the published activations gives the same labels, changes and flags on all 58 clips.
- **The gate passes on 21 of 58 clips.** 31 have no dominant snare slot (the top slot is in 33–57% of the bars), 2 have too few hits for a grid, and 1 fails on the 30% cap. That accounts for 55: the other 3 clips' verdicts weren't recorded here, and the per-clip results are in the Spark's object store, not this repo, so they can't be recounted from it. FMA's electronic subset holds far more than four-on-the-floor.
- **V2 changes 201 snares** (2,448 → 2,311). No clip changes by more than 27.5%; the median on gated clips is 16%.
- **Flags:** 514 kick pattern breaks, 284 snares the stem run lacks, 199 uncapped pattern breaks, 58 pattern breaks.
- **Cost:** 0.16 s per clip (median, mix and stem, on the GPU) and 0.40 GiB of GPU memory at peak. The job took 28 s from start to finish. Storage is 69 KB per clip (12.9 KB of labels, 56 KB of activations).
- **Projected for 6,093 clips:** about 20 minutes of labelling plus staging over 16 batches, and about 420 MB.

**The full run** launched the same day as 16 batches, one per two-digit id prefix (121–582 clips each), at priority 0. They are idempotent and resumable (blinky_time `ml-training/scripts/adtof_corpus_submit.py status`). In the first batch (121 clips: 57 s, of which 20 s labelling), 43 clips had too few kicks and snares for a grid and keep ADTOF's labels. Picker parity was exact again.

**The full run finished 2026-12-01: all 6,093 clips are labelled.** Twelve prefixes ran with their drum stems. Four (07, 09, 11, 13) failed staging every time, on the same objects: 7 stem files in the object store list their size but return no bytes, even for a 1 KB range read (`htdemucs/070967/other.wav`, `073124/other.wav`, `073340/bass.wav`, `097910/drums.wav`, `112768/drums.wav`, `116342/other.wav`, `131190/bass.wav`). Those four prefixes were relabelled from the mix alone: their labels and V2 are the same as with stems, but they carry no "snare the stem run lacks" flags. The unreadable stems are an object-store integrity problem to fix (re-separate those 7 clips, and check the store), not a labelling one.

## The adapted training labels (generator v3, 2026-12-02)

blinky_time#555 switched `adtof_corpus_job.py` to `adtof_adapt.label()` and relabelled all 6,093 clips on the Spark, every clip with its drum stem:

| prefix | job |
|---|---|
| 00 | 2442cb87a9214d02a611ae9541bfda14 |
| 01 | 021c0fb696344bbb8362f0fc73f8ae2a |
| 02 | 104bc470ebf845cdadf538b45d0167b4 |
| 03 | 0857ec6bc7044a5bb64d44f3fd83857e |
| 04 | a0b6a24c87ad4fa1975c1e9cb15a9b3a |
| 05 | 3bf9574d9975456db2d619177d0b14d3 |
| 06 | fc85d9c8ebea4d5d8c2eb5d39d20ba29 |
| 07 | 3fa77dde3e384e798be5ce5918042f69 |
| 08 | 04c788321bcd4fc18a98851f353f28a1 |
| 09 | f992c055e8ea451db2ac84989de8ab32 |
| 10 | d1bcd392f5e34262b383b3971e5e6e0e |
| 11 | b9d0ae847e2744bcb3ee49ed1f0f7dca |
| 12 | af682c10a838450f83e3e8884634fcff |
| 13 | 33511100800d4d4e9446b3e9327a883b |
| 14 | a8aa6c7f38f241abad9fcb85fab82ad0 |
| 15 | fbf09920944a4f549ebeffccceb9d618 |

- **Superseded:** job 35909a79d9df443cbf656c4ff248fbdd labelled 07, 09, 11 and 13 without stems, before the stems were restored. Don't use it.
- **Methods, over the 6,093 clips** (the 16 jobs' summaries, before 07/09/11/13 were redone with stems): V2 on 2,458 gated clips, the teacher on 2,776, ADTOF's labels on 859 with no grid. Snares 184,485 → 152,965 (−17%), the direction of every review (ADTOF over-labels snares).

**The unreadable stems were the build host's memory, not the disk (fixed 2026-12-02).** The artifact store's own CRC-32C failed on 10 chunks, all `datasets/blinky-stems/` files; the SSD's health counters were clean. A later read found a chunk whose on-disk bytes were right while the copy cached in RAM had two single-bit flips: the host's memory fault (its memory clock is set above rating, non-ECC) corrupts data in memory. 12 stems were restored from the NAS archive, each matching the store's `MANIFEST.json` sha256 at the archive and again read back through the store. The store checks every chunk's CRC when it serves it, which is why staging failed loudly instead of passing on corrupt stems. Until the memory clock is fixed, new flips can appear.

## Whole songs, eighteen reviews (2026-12-29)

The next training songs are whole songs, and all 18 edm/ tracks now have a complete review. The model was refitted on all 18, each decided as a whole, and scored leave-one-track-out (`python scripts/adtof_adapt.py`):

| mean over the 18 tracks | snare F | kick F |
|---|---|---|
| ADTOF as is | 0.707 | 0.919 |
| V2 | 0.739 | = ADTOF |
| teacher | 0.774 | **0.941** |
| **V2 where the song passes the gate, the teacher elsewhere** | **0.780** | |
| the same, no drum stem | 0.768 | 0.940 |

Pooled over hits: snares 0.774 → 0.816, kicks 0.895 → 0.925.

- **Kicks now come from the teacher.** On 11 reviews it scored below ADTOF's kicks (0.939 against 0.950). With 18 it scores above: 5 tracks gain 0.04 or more (techno-minimal-emotion 0.709 → 0.919, techno-minimal-01 0.747 → 0.896), 8 lose 0.03 or less, and amapiano loses 0.08. This was decided on the scores above, not on fresh songs.
- **Fitted on whole songs, not 30 s clips.** Deciding whole songs with a teacher fitted on the clips scores lower (0.767 snare), and so does fitting on both (0.772).
- **The 18 tracks can't test labels from this model:** it was fitted on them. The leave-one-track-out scores are the only fair ones; a fresh test needs newly reviewed songs.
- **Still weak** (snare F under 0.65): techno-machine-drum 0.543, trance-infected-vibes 0.545, breakbeat-background 0.604, trance-party 0.604. Labels for songs like these need a person or a mask.
- The labels already made for the 30 s clips (generator v3) used the earlier model. They stand until those clips are relabelled.

## A bass-band kick source: measured, not built (2026-12-02)

amapiano-vibez's note ("the bassline at times was very percussive and used as a kick") asked for a second kick source where ADTOF has no peak. Onsets in the mix's 30–150 Hz band (log-energy flux, 10 ms frames, peaks above k standard deviations of the local excess):

| track | human kicks | with no ADTOF candidate | bass onsets that are new candidates (k = 1 / 2 / 3) | of the uncovered kicks they find |
|---|---|---|---|---|
| amapiano-vibez | 364 | 30 | 464 / 269 / 247 | 15 / 12 / 12 |
| trance-party | 202 | 1 | 392 / 262 / 145 | 0 |
| techno-machine-drum | 227 | 0 | 613 / 291 / 168 | — |
| edm-trap-electro | 188 | 0 | 257 / 104 / 61 | — |

- **At best +0.04 kick recall on one track,** for hundreds of new candidates on every track, most of them false.
- **One complete review has the mode,** so a teacher held out on amapiano has no bass-played kick to learn from: it can't be validated yet. Build it when a second reviewed track shows the mode.
- **amapiano's larger kick error is a decision, not a source:** 109 of the 139 kicks the owner added have an ADTOF candidate within 50 ms. The teacher's kicks score below stock there (0.604 against 0.631 on clips), so kicks stay ADTOF's.

## What to do with it

- **The suspect map** flags pattern-break snares (done, schema 3, above). Still to add: snares with no attack, the ghost peak, snares the stem run lacks (V7: the kick doubles and dnb-liquid-jungle's patterned false snares), and kick pattern breaks.
- **The reviewer** shows the beat grid behind the lanes (blinky_time labels-service). Next, it should mark the suspect map's flagged hits themselves.
- **Blinky's own snare detection (blinky-firmware#8):**
  - a snare needs a fresh attack, not just energy;
  - judge its spectrum against the track's running snare profile, not a fixed band;
  - a hat-like transient without the crack isn't a snare;
  - a second snare peak within a 16th, with no attack, is the same hit;
  - a hit that breaks a pattern the track has held for many bars needs more evidence;
  - a snare on a kick is normal (trance-goa-mantra 77 of 80, trance-party 46 of 51), so a kick double can't be told by coincidence or by a fixed band (V6).

  Check each against the literature before building it (blinky_time `docs/` research notes), and measure on the whole corpus, not these eight tracks.
- **Re-run and update this page** as each track is completed. Eight tracks show five failure modes. Each new track so far has broken a rule fixed on the tracks before it, so no threshold is settled.
