// blinky_scoring, C++: the corpus's drum and onset scorer (header-only, C++17, namespace
// blinky_scoring). The one scorer for blinky-firmware's gates and studies and, through
// cpp/tools/blinky_score.cpp, the test box. A port of the Python package's drum_scoring.py, lag.py,
// types.py DrumLabels and scoring.py's onset functions, with identical results.
//
// Compile without -ffast-math/-ffinite-math-only: NaN marks "no labels of this kind".
#pragma once

#include "drum_scoring.h"
#include "json.h"
#include "labels.h"
#include "lag.h"
#include "onset_scoring.h"
#include "sha256.h"
