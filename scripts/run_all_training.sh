#!/usr/bin/env bash
# Default: named experiments. Legacy batch checkpoints retain their original runner.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
for argument in "$@"; do
  if [[ "$argument" == --resume-batch ]]; then
    exec bash scripts/run_legacy_training.sh "$@"
  fi
done
for argument in "$@"; do
  if [[ "$argument" == --dry-run || "$argument" == --help || "$argument" == -h ]]; then
    exec python3 scripts/batch_experiments.py "$@"
  fi
done
exec uv run --extra cuda --extra eval --extra ui python -u scripts/batch_experiments.py "$@"
