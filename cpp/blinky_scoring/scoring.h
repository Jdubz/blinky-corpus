// blinky_scoring, C++: the corpus's drum and onset scorer and the pattern lock score (header-only,
// C++17, namespace blinky_scoring). The one scorer for blinky-firmware's gates and studies and,
// through cpp/tools/blinky_score.cpp and cpp/tools/blinky_pattern_lock.cpp, the test box. A port of
// the Python package's drum_scoring.py, lag.py, types.py DrumLabels, scoring.py's onset functions,
// sections.py and adtof_refine.py's track_grid, of blinky-firmware's pattern lock
// (confidence_study.py, chip_pattern_lock.py's Truth and score_run), and of the box's whole run score
// (run_scoring.h: score_device_run and the box's tempo and repetition), with identical results.
//
// Compile without -ffast-math/-ffinite-math-only: NaN marks "no labels of this kind".
#pragma once

#include "drum_scoring.h"
#include "json.h"
#include "labels.h"
#include "lag.h"
#include "numeric.h"
#include "onset_scoring.h"
#include "pattern_lock.h"
#include "pattern_lock_score.h"
#include "run_scoring.h"
#include "sections.h"
#include "sha256.h"
#include "track_grid.h"
