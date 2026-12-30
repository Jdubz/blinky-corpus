# Pattern summaries

`cpp/tools/blinky_pattern_summary.cpp` reduces a track's kick and snare times to the pattern that repeats: which positions of the cycle are nearly always hit, which hits are extras, and where the pattern breaks and comes back. It is offline and sees the whole track. It never trains or tunes anything on the device.

Built because a label's random mistakes don't repeat, so the repeated part of a machine-labelled track should be more reliable than the labels themselves. Systematic mistakes do repeat, and this can't remove those.

## Method (`cpp/blinky_scoring/pattern_summary.h`)

1. **Cycle.** Candidates are the peaks of the same-class hit-to-hit time differences, 0.3 to 10 s. No metre is assumed. Each candidate is refined over long spans, then judged by the length of the shortest description of the hits with it (minimum description length, Rissanen 1978): a longer cycle must save more than its extra positions cost.
2. **Positions.** The hits folded on the cycle, clustered within 30 ms, each class apart.
3. **Sections.** The cycles are cut where the set of used positions changes, by the exact minimum of the same description length (Krichevsky-Trofimov code per position and section).
4. **Rates.** In a section that is a pattern (at least 4 cycles, and its hits are described in fewer bits by their positions than placed freely), each position has a rate: the share of the cycles that hit it. There is no cut between "core" and the rest. (The first version called 75 % or more `core`; see the first result.)
5. **Breaks.** A cycle that misses at least half of the rate due in it, or has at least max(2, half the rate due) more extras (rate under 0.25) than the section's usual cycle, and any section that is no pattern. A break followed by the same pattern is a return.
6. **Clear or not.** A track has a clear pattern when its description with the cycle is shorter than without, and its patterns cover at least half of the time from the first hit to the last, and a hit's repeat is likelier than not (mean rate at least 0.5; added after the second check's first run, see there). Otherwise it is reported as unclear and must not be used.

**Hits from the sound** (`cpp/blinky_scoring/drum_onsets.h`): given a separated drum recording instead of labels, the hits are the rises of its spectrum (SuperFlux, Böck & Widmer 2013) in three ranges, low (30-150 Hz), mid (150-5000 Hz) and high (5-16 kHz), each a class of its own with a strength. No drum is named. The settings are the paper's or round numbers, fixed before any score.

A track whose tempo drifts doesn't fold on one cycle, so it comes out unclear.

## First check: machine labels, with the 75 % cut (rule set before any result)

`blinky_pattern_summary compare` summarizes each complete review twice: from the human labels and from the machine labels of the separated drums (`edm/drums_adtof_stem`, the unadapted labeller: the adapted one was fitted on 11 of these tracks). It compares the core times each summary expects over the whole track, class-free (a kick and a snare in unison are one hit), one-to-one within 50 ms. Comparing times makes a cycle and its multiples equal.

- **Pass:** the median F over the 18 tracks is at least 0.90, and at least 15 tracks reach 0.80.
- A track where only one side finds a pattern scores 0. One where neither does is left out and named.
- Reported beside it, not deciding: precision and recall (an extra machine core may be a real repeat nobody labelled a drum), the F of the raw labels, and the chance level (the machine's times moved by 20 even steps of a cycle).

## First result, 2026-12-29: FAIL

Median F 0.885 (needs 0.90; raw labels 0.903, chance 0.231), 11 of 18 tracks at 0.80 (needs 15). The rule stands. Machine-label summaries are not yet good enough to train on.

- **The cycle agrees everywhere:** the same cycle, or an exact multiple or fraction of it, on all 18.
- **Where the core differs** (exploratory, computed after the result; shares of all core times):

| | share |
|---|---|
| human core, machine rate 40-75 % (found, but on the other side of the 75 % cut) | 8.3 % |
| human core, machine rate below 40 % (lost) | 4.4 % |
| machine core, human rate 40-75 % | 2.9 % |
| machine core, human rate below 40 % (extra) | 10.4 % |

- **The cut** costs most on `afrobeat-feelgood-groove`, `techno-dub-groove` and `dnb-liquid-jungle`: the same positions, hit a little less often in the machine's labels. The rates carry this; the three-way role throws it away.
- **Repeated label mistakes** cost most on `techno-minimal-01`, `breakbeat-background`, `techno-machine-drum`, `dnb-energetic-breakbeat` and `amapiano-vibez`: the machine labels a sound as a snare in every cycle where the review has none. Whether those are real repeats of another sound or nothing at all has not been checked by ear.
- `reggaeton-fuego-lento` scores 0 because the machine side covers 42 % of the track, under the 50 % for a clear pattern.

Any change made because of this table has been fitted to these 18 tracks, so passing on them afterwards is weaker evidence than a first pass would have been.

## Second check: no cut, and hits from the sound (rule set before its result)

`blinky_pattern_summary compare edm <drums>` summarizes each review from its human labels and from its separated drums' audio. Both changes were chosen after seeing the first result on these tracks.

- **Found:** of the rate the human pattern expects, the share the audio's low and mid patterns also expect within 50 ms (the smaller of the two rates, one-to-one). The high range is left out: the reviews have no hi-hats.
- **Chance:** the same with the audio's times moved by 20 even steps of a cycle, averaged. Score = (found - chance) / (1 - chance), so a pattern that expects hits everywhere earns nothing.
- **Pass:** the same marks as before, median at least 0.90 and at least 15 of 18 at 0.80. An unclear track scores 0.
- **Reported, not deciding:** `extra`, the share of the audio pattern's rate with no human hit. The reviews label kicks and snares only, so they can't say whether an extra is a real repeat. This check therefore doesn't test for false repeats: that needs listening.

The labels check without the cut (`compare edm`) is run beside it with the F of the rates. Its value was already known to be near 0.886 from the first result's follow-up, so it isn't a fresh test.

## Second result, 2026-12-29: FAIL

| run | median (needs 0.90) | tracks at 0.80 (needs 15) |
|---|---|---|
| labels, no cut | 0.886 | 14 |
| audio, first run (1d95a98) | 0.897 | 13 |
| audio, after a bug fix | 0.950 | 13 |

- **The bug:** the "no pattern" description ignored each hit's class, so it was about 1.5 bits per hit too cheap with three ranges. `breakbeat-drive` came out unclear for that reason alone (0 -> 0.660). Its fix let random hits on a regular grid pass as clear, so the mean-rate gate was added; that gate changes no score here.
- **Under 0.80:** `dubstep-edm-halftime` 0.459, `breakbeat-drive` 0.660, `techno-dub-groove` 0.712, `afrobeat-feelgood-groove` 0.719, `amapiano-vibez` 0.736.
- **The main remaining cause: one cycle for all ranges.** Steady hi-hats repeat at a very short cycle and outvote the drums. On `dubstep-edm-halftime` the right 2.667 s cycle was tried and lost to 0.333 s (4.61 against 4.49 bits per hit); the mid range alone picks 2.667 s. The low range of `techno-dub-groove` alone also picks the reviewed cycle. `afrobeat-feelgood-groove` picks the short cycle in every range, so this doesn't explain that one.
- **Extras:** about 47 % of the audio pattern's rate (median) has no kick or snare in the review. Not checked by ear.

These tracks have now shaped three changes. A cycle per range is the obvious next one, but its deciding check should be on tracks that played no part in it.
