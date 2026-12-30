#!/bin/sh
# Enable the local gate hooks for this clone (per-clone
# config; run once after cloning). No CI, no Actions.
set -e
cd "$(git rev-parse --show-toplevel)"
git config core.hooksPath scripts/hooks
echo "hooks enabled: core.hooksPath=scripts/hooks"
