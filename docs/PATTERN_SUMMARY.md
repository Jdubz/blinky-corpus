# Pattern summaries

`cpp/tools/blinky_pattern_summary.cpp` reduces a track's kick and snare times to the pattern that repeats: which positions of the cycle are nearly always hit, which hits are extras, and where the pattern breaks and comes back. It is offline and sees the whole track. It never trains or tunes anything on the device.

Built because a label's random mistakes don't repeat, so the repeated part of a machine-labelled track should be more reliable than the labels themselves. Systematic mistakes do repeat, and this can't remove those.

## Method (`cpp/blinky_scoring/pattern_summary.h`)

1. **Cycle.** Candidates are the peaks of the same-class hit-to-hit time differences, 0.3 to 10 s. No metre is assumed. Each candidate is refined over long spans, then judged by the length of the shortest description of the hits with it (minimum description length, Rissanen 1978): a longer cycle must save more than its extra positions cost.
2. **Positions.** The hits folded on the cycle, clustered within 30 ms, each class apart.
3. **Sections.** The cycles are cut where the set of used positions changes, by the exact minimum of the same description length (Krichevsky-Trofimov code per position and section).
4. **Roles.** In a section of at least 4 cycles, a position hit in at least 75 % of the cycles is `core`, 25 % or more `sometimes`, and everything else is `extra`.
5. **Breaks.** A cycle that misses at least half its core, or has at least max(2, half the core) more extras than the section's usual cycle, and any section too short to be a pattern. A break followed by the same core is a return.
6. **Clear or not.** A track has a clear pattern when its description with the cycle is shorter than without, and the sections with a core cover at least half of the time from the first hit to the last. Otherwise it is reported as unclear and must not be used.

A track whose tempo drifts doesn't fold on one cycle, so it comes out unclear.

## The check on the 18 reviewed tracks (rule set before any result)

`blinky_pattern_summary compare` summarizes each complete review twice: from the human labels and from the machine labels of the separated drums (`edm/drums_adtof_stem`, the unadapted labeller: the adapted one was fitted on 11 of these tracks). It compares the core times each summary expects over the whole track, class-free (a kick and a snare in unison are one hit), one-to-one within 50 ms. Comparing times makes a cycle and its multiples equal.

- **Pass:** the median F over the 18 tracks is at least 0.90, and at least 15 tracks reach 0.80.
- A track where only one side finds a pattern scores 0. One where neither does is left out and named.
- Reported beside it, not deciding: precision and recall (an extra machine core may be a real repeat nobody labelled a drum), the F of the raw labels, and the chance level (the machine's times moved by 20 even steps of a cycle).

## Result, 2026-12-29: FAIL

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
