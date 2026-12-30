#!/usr/bin/env bash
# Build and test the C++ scorer (CI: tests.yml "C++ scorer"; also runs by hand, g++ only):
#   1. the tests (test_scoring, test_pattern_lock and test_pattern_summary in tests/) at -O0, -O2,
#      -O2 -ffp-contract=fast (FMA contraction must not change a result), and
#      -fsanitize=undefined,address, each also loading every edm/ track's labels (and scoring every
#      complete review's pattern lock truth)
#   2. every must-fail mutant (blinky_scoring/mutant.h): each must make its test file fail
#   3. the CLIs (tools/blinky_score.cpp in both modes, tools/blinky_pattern_lock.cpp), a request each
#      against a real track
# Usage: cpp/check.sh [build-dir]   (default: a temporary directory, removed afterwards)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EDM="$HERE/../edm"
CXX="${CXX:-g++}"
FLAGS=(-std=c++17 -Wall -Wextra -Werror)
if [ -n "${1:-}" ]; then
    OUT="$1"
    mkdir -p "$OUT"
else
    OUT="$(mktemp -d)"
    trap 'rm -rf "$OUT"' EXIT
fi

echo "== tests"
for variant in "-O0" "-O2" "-O2 -ffp-contract=fast" "-O1 -g -fsanitize=undefined,address -fno-sanitize-recover=all"; do
    for t in test_scoring test_pattern_lock test_pattern_summary; do
        # shellcheck disable=SC2086  # the variant is a list of flags
        "$CXX" "${FLAGS[@]}" $variant "$HERE/tests/$t.cpp" -o "$OUT/$t"
        echo "-- $t $variant"
        "$OUT/$t" "$EDM"
    done
done

echo "== mutants (each must fail the tests)"
n="$(sed -n 's/^#define BS_MUTANT_COUNT \([0-9]*\)$/\1/p' "$HERE/blinky_scoring/mutant.h")"
first_pl="$(sed -n 's/^#define BS_PL_MUTANT_FIRST \([0-9]*\)$/\1/p' "$HERE/blinky_scoring/mutant.h")"
last_pl="$(sed -n 's/^#define BS_PL_MUTANT_LAST \([0-9]*\)$/\1/p' "$HERE/blinky_scoring/mutant.h")"
first_sum="$(sed -n 's/^#define BS_SUM_MUTANT_FIRST \([0-9]*\)$/\1/p' "$HERE/blinky_scoring/mutant.h")"
last_sum="$(sed -n 's/^#define BS_SUM_MUTANT_LAST \([0-9]*\)$/\1/p' "$HERE/blinky_scoring/mutant.h")"
[ -n "$n" ] && [ -n "$first_pl" ] && [ -n "$last_pl" ] && [ -n "$first_sum" ] && [ -n "$last_sum" ] ||
    { echo "a mutant range is missing from mutant.h" >&2; exit 1; }
survived=0
for i in $(seq 1 "$n"); do
    t=test_scoring opt=-O0
    if [ "$i" -ge "$first_pl" ] && [ "$i" -le "$last_pl" ]; then
        t=test_pattern_lock opt=-O2  # its exact-null enumerations want -O2
    fi
    if [ "$i" -ge "$first_sum" ] && [ "$i" -le "$last_sum" ]; then
        t=test_pattern_summary opt=-O2
    fi
    "$CXX" "${FLAGS[@]}" "$opt" -DSCORE_MUTANT="$i" "$HERE/tests/$t.cpp" -o "$OUT/mutant"
    if "$OUT/mutant" >"$OUT/mutant.log" 2>&1; then
        echo "mutant $i SURVIVED (the tests passed with it)"
        survived=1
    else
        echo "mutant $i killed: $(grep -m1 -E 'CHECK|error' "$OUT/mutant.log" || tail -n1 "$OUT/mutant.log")"
    fi
done
[ "$survived" -eq 0 ] || { echo "a mutant survived: the tests miss a defect" >&2; exit 1; }

echo "== CLI"
"$CXX" "${FLAGS[@]}" -O2 "$HERE/tools/blinky_score.cpp" -o "$OUT/blinky_score"
stem="$(basename "$(ls "$EDM"/*.mp3 | head -n1)" .mp3)"
out="$(printf '{"corpus": "%s", "stem": "%s", "detections": [], "duration_s": 30, "warmup_s": 2}' \
    "$EDM" "$stem" | "$OUT/blinky_score")"
echo "$stem, no detections: $out"
case "$out" in
*'"onDrum": 0.0'*'"lagSource": "fallback"'*) ;;
*) echo "unexpected CLI output" >&2; exit 1 ;;
esac
if echo '{"corpus": "/nonexistent", "stem": "x", "detections": [], "duration_s": 1}' \
    | "$OUT/blinky_score" 2>/dev/null; then
    echo "the CLI accepted a missing track" >&2
    exit 1
fi
out="$(printf '{"mode": "run", "corpus": "%s", "stem": "%s", "seek_s": 0, "segment_ms": 30000, "duration_ms": 30000, "audio_start_ms": 0, "lag_search": "alsa", "transients": [], "music_states": [], "signal_names": [], "signal_frames": []}' \
    "$EDM" "$stem" | "$OUT/blinky_score")"
echo "$stem, an empty run: $out"
case "$out" in
*'"drums": {'*'"onsetTracking": {"f1": 0.0'*'"tempo": {'*'"repetition": {'*) ;;
*) echo "unexpected run-mode CLI output" >&2; exit 1 ;;
esac
if printf '{"mode": "run", "corpus": "%s", "stem": "%s", "seek_s": 0, "segment_ms": 30000, "duration_ms": 30000, "audio_start_ms": 0, "transients": [], "music_states": [], "signal_names": [], "signal_frames": []}' \
    "$EDM" "$stem" | "$OUT/blinky_score" 2>/dev/null; then
    echo "the CLI scored a run without its lag search" >&2
    exit 1
fi
"$CXX" "${FLAGS[@]}" -O2 "$HERE/tools/blinky_pattern_lock.cpp" -o "$OUT/blinky_pattern_lock"
human="$(grep -l '"complete": true' "$EDM"/drums_human/*.drums.json | head -n1)"
stem="$(basename "$human" .drums.json)"
out="$(printf '{"corpus": "%s", "stem": "%s", "track_s": 120, "cycles": [[10.0, 2.0, []], [12.0, 2.0, []]], "t_from": 10, "end": 14}' \
    "$EDM" "$stem" | "$OUT/blinky_pattern_lock")"
echo "$stem, an abstaining predictor: $out"
case "$out" in
*'"F": {"f": 0.0, "u": 0.0}, "PL": {"f": 0.0, "u": 0.0}'*'"null": "exact"'*) ;;
*) echo "unexpected pattern lock CLI output" >&2; exit 1 ;;
esac
if echo '{"corpus": "/nonexistent", "stem": "x", "track_s": 1, "cycles": [], "t_from": 0, "end": 1}' \
    | "$OUT/blinky_pattern_lock" 2>/dev/null; then
    echo "the pattern lock CLI accepted a missing track" >&2
    exit 1
fi
"$CXX" "${FLAGS[@]}" -O2 "$HERE/tools/blinky_pattern_summary.cpp" -o "$OUT/blinky_pattern_summary"
out="$("$OUT/blinky_pattern_summary" summarize "$EDM/drums_adtof_stem/$stem.kick_weighted.json")"
case "$out" in
'{"track": "'"$stem"'", "clear": '*) ;;
*) echo "unexpected pattern summary CLI output" >&2; exit 1 ;;
esac
if "$OUT/blinky_pattern_summary" summarize /nonexistent.json 2>/dev/null; then
    echo "the pattern summary CLI accepted a missing file" >&2
    exit 1
fi
echo "C++ scorer: all checks passed"
