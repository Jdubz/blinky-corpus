// Must-fail mutants for the tests (cpp/check.sh runs them): compiled with -DSCORE_MUTANT=N, the
// scorer gets one known defect, and the tests must catch it. Without the macro (every real build)
// SCORE_MUTANT is 0 and BS_MUTANT(n) is the constant false, so the compiler drops the mutant code.
#pragma once

#ifndef SCORE_MUTANT
#define SCORE_MUTANT 0
#endif

#define BS_MUTANT(n) (SCORE_MUTANT == (n))

// The mutants, by number (cpp/check.sh runs 1..BS_MUTANT_COUNT: BS_PL_MUTANT_FIRST to
// BS_PL_MUTANT_LAST against tests/test_pattern_lock.cpp, BS_SUM_MUTANT_FIRST to _LAST against
// tests/test_pattern_summary.cpp, the rest against tests/test_scoring.cpp):
//   1  match_count: a detection exactly tol from a label doesn't match (< instead of <=)
//   2  score_drums: a detection on a minor hit counts as a false positive in drum_f
//   3  drum_hits: a kick and a snare in unison stay two hits
//   4  score_drums: the lag is added to the detections instead of removed
//   5  dedup_strong_onsets: no dedup
//   6  load_drum_labels: the human file's audio_sha256 isn't checked
//   7  DrumLabels::window: start < t <= end instead of start <= t < end
//   8  match_count: a detection too late for one label is skipped instead of kept for the next
//   9  match_events_f1: the first label within the tolerance, not the nearest
//  10  mcnemar_p: one-sided (no factor 2)
//  11  estimate_lag: a fallback run is reported as estimated
//  12  load_drum_labels: a human file's minor hits are truth
//  13  score_drums: a hat on a minor hit is lone
//  14  estimate_audio_latency: a histogram tie goes to the later bucket, not the one nearer 0
//  15  search_lag: an ambiguous tie goes to the best peak, not the one nearest the prior
//  16  clean_kick_weighted: one system's support is enough
// The pattern lock (pattern_lock.h, pattern_lock_score.h, track_grid.h, sections.h):
//  17  pair_index: a prediction exactly tol from an anchor doesn't match (the tolerance exclusive)
//  18  pair_index: closest pairs only, no augmenting paths
//  19  pattern_anchors: chaining clusters (a hit joins within dedup of the previous hit, not the first)
//  20  label_breaks: a gap of exactly G = 6 s is no break (> instead of >=)
//  21  lock_boundaries: a break and an owner marker exactly 3 s apart don't merge
//  22  expected_lock_windows: a closed cluster decided without its don't-care events
//  23  expected_lock_windows: each group rotated by its own bins, not the music's 16ths
//  24  relock, lock_share: K = 1, not LOCK_K
//  25  lock_match: a prediction on a don't-care event counted as false
//  26  lock_windows: the window ending at the span's end is unscored (w1 < end)
//  27  micro_f: the mean of the per-window F, not the summed counts
//  28  relock: tau from the boundary, not its entry anchor
//  29  lock_index: a run ignores the unmatched predictions inside it
//  30  beat_phase: counts hits, not onsets (a kick and a snare together twice)
//  31  reviewed_starts: unreviewed markers are read
//  32  unlabelled_repeats: every unlabelled onset passes, repeating or not
//  33  horizon_predictions: extrapolated h periods, not h - 1
//  34  pattern_lock: the exact null's groups not moved to the horizon
//  35  lock_windows, micro_f: precision dropped (2M / (2M + U_a))
//  36  lock_windows: F_u scores the windows with no anchor
//  37  relock: tau uncapped (infinite) when not locked
// The lag check's pin (lag.h, against tests/test_scoring.cpp):
//  38  check_width: every resample is the run itself (no resampling)
//  39  estimate_lag: the measured check's ambiguity isn't carried through
//  40  check_width: a resample without a check is left out, not counted as unbounded
// The run scorer (run_scoring.h, against tests/test_scoring.cpp):
//  41  score_device_run: an implausible latency estimate corrects the onset scores (no 100 ms fallback)
//  42  score_device_run: the PLP autocorrelation at the period's lag only (no +-10% search)
//  43  sample_var: the population variance (no Bessel's correction) in the signal gaps
//  44  octave_error: the reference's own tempo only (no half, double or triple time)
//  45  consistency: a detection near a region but outside it counts as lone
//  46  load_onset_labels: a human overlay's source_count isn't checked
//  47  segment_onsets: a label at the segment's end is in it (t <= end)
//  48  score_run: the drum labels windowed to the recording's end, not the segment's
//  49  PySum: a plain sum, not Python's compensated one
// Each detection's part in drum F (drum_scoring.h's drum_pick_truth, against tests/test_scoring.cpp):
//  50  drum_pick_truth: the statuses in time order, not the detections' given order
//  51  drum_pick_truth: the lag added to the detections instead of removed
//  52  drum_pick_truth: no detection is ever on a minor hit (left over means false)
//  53  match_sorted: matched_ests names the detection after the matched one
// The pattern summary (pattern_summary.h, against tests/test_pattern_summary.cpp):
//  54  KtTable: no parameter cost, so longer cycles are free
//  55  summarize_pattern: every expected hit is certain (its rate dropped)
//  56  summarize_pattern: breaks aren't reported
//  57  summarize_pattern: random hits on a regular grid count as a clear pattern
//  58  refine_cycle: the cycle isn't refined over long spans
//  59  drum_onsets: a silent range's noise counts as hits
//  60  drum_onsets: any local peak is a hit
//  61  free_bits: the hits' classes are free without a pattern
#define BS_PL_MUTANT_FIRST 17
#define BS_PL_MUTANT_LAST 37
#define BS_SUM_MUTANT_FIRST 54
#define BS_SUM_MUTANT_LAST 61
#define BS_MUTANT_COUNT 61
