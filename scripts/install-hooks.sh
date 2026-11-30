#!/usr/bin/env bash
# Install the git hooks (hooks/: scripts/fast_checks.sh, CI's fast checks on what changed).
# Once per clone, scratch clones included.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git config core.hooksPath hooks
chmod +x hooks/* scripts/fast_checks.sh
echo "hooks: core.hooksPath = hooks ($(ls hooks | tr '\n' ' '))"
