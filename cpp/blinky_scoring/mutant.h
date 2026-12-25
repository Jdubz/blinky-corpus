// Must-fail mutants for the tests (cpp/tests/run_mutants.sh): compiled with -DSCORE_MUTANT=N, the
// scorer gets one known defect, and the tests must catch it. Without the macro (every real build)
// SCORE_MUTANT is 0 and BS_MUTANT(n) is the constant false, so the compiler drops the mutant code.
#pragma once

#ifndef SCORE_MUTANT
#define SCORE_MUTANT 0
#endif

#define BS_MUTANT(n) (SCORE_MUTANT == (n))

// The mutants, by number (cpp/tests/run_mutants.sh runs 1..BS_MUTANT_COUNT):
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
#define BS_MUTANT_COUNT 16
