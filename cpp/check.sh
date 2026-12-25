#!/usr/bin/env bash
# Build and test the C++ scorer (CI: tests.yml "C++ scorer"; also runs by hand, g++ only):
#   1. the tests at -O0, -O2, -O2 -ffp-contract=fast (FMA contraction must not change a result),
#      and -fsanitize=undefined,address, each also loading every edm/ track's labels
#   2. every must-fail mutant (blinky_scoring/mutant.h): each must make the tests fail
#   3. the CLI (tools/blinky_score.cpp), and one request against a real track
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
    # shellcheck disable=SC2086  # the variant is a list of flags
    "$CXX" "${FLAGS[@]}" $variant "$HERE/tests/test_scoring.cpp" -o "$OUT/test_scoring"
    echo "-- $variant"
    "$OUT/test_scoring" "$EDM"
done

echo "== mutants (each must fail the tests)"
n="$(sed -n 's/^#define BS_MUTANT_COUNT \([0-9]*\)$/\1/p' "$HERE/blinky_scoring/mutant.h")"
[ -n "$n" ] || { echo "no BS_MUTANT_COUNT in mutant.h" >&2; exit 1; }
survived=0
for i in $(seq 1 "$n"); do
    "$CXX" "${FLAGS[@]}" -O0 -DSCORE_MUTANT="$i" "$HERE/tests/test_scoring.cpp" -o "$OUT/mutant"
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
echo "C++ scorer: all checks passed"
