#!/usr/bin/env bash
# The fast checks CI runs (.github/workflows/tests.yml), run locally on what a commit or push
# changes, so they never cost a CI round trip. The git hooks call it (hooks/pre-commit,
# hooks/pre-push; install with scripts/install-hooks.sh); it also runs by hand.
#
#   scripts/fast_checks.sh --staged        the staged files (pre-commit): the topology check
#   scripts/fast_checks.sh --range A..B    a range (pre-push): topology, and the human label
#                                          files' check against A when they changed
#
# Stdlib only, like the checks themselves. Bypass once with --no-verify.

set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

RED=$'\033[0;31m'
GREEN=$'\033[0;32m'
NC=$'\033[0m'

BASE=""
case "${1:-}" in
--staged) FILES="$(git diff --cached --name-only --diff-filter=ACMR)" ;;
--range)
    [ -n "${2:-}" ] || { echo "usage: $0 --range A..B" >&2; exit 2; }
    FILES="$(git diff --name-only "$2")"
    BASE="${2%%..*}"
    ;;
*) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

[ -n "$FILES" ] || exit 0
FAILED=0
fail() { echo "${RED}✗ $1${NC}"; FAILED=1; }
ok() { echo "${GREEN}✓ $1${NC}"; }

# Topology (CI: Topology check), the changed files that still exist.
EXISTING="$(printf '%s\n' "$FILES" | while IFS= read -r f; do [ -f "$f" ] && printf '%s\n' "$f"; done || true)"
if [ -n "$EXISTING" ]; then
    # shellcheck disable=SC2086  # one path per line, no spaces in this repo's paths
    if out="$(python3 scripts/check_topology.py $EXISTING 2>&1)"; then
        ok "topology"
    else
        printf '%s\n' "$out"
        fail "topology (the repo is public)"
    fi
fi

# Human label files (CI: Scoring tests, "Human label files"), against the push's base.
if [ -n "$BASE" ] && printf '%s\n' "$FILES" | grep -Eq '^(edm|training)/drums_human/'; then
    if python3 tools/labels/labelcheck.py --base "$BASE"; then
        ok "human label files"
    else
        fail "human label files (tools/labels/labelcheck.py --base $BASE)"
    fi
fi

[ "$FAILED" -eq 0 ] || { echo "${RED}fast checks failed${NC}"; exit 1; }
