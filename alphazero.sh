#!/usr/bin/env bash
# Build and launch the Catan AlphaZero trainer. See docs/training.md.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${CATAN_LAUNCHER_PYTHON:-python3}" "${ROOT}/tools/alphazero.py" "$@"
