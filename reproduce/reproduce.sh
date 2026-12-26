#!/usr/bin/env bash
# Verify shipped checksums and reproduce SureStop's recorded CI tables from a clean checkout.
# Usage: bash reproduce/reproduce.sh [--fast]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  elif command -v python >/dev/null 2>&1; then
    PYTHON="python"
  else
    PYTHON="python3"
  fi
fi

FAST=0
if [[ "${1:-}" == "--fast" ]]; then
  FAST=1
fi

echo "== 1/4 SHA256SUMS =="
(
  cd "$ROOT/reproduce"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
  else
    shasum -a 256 -c SHA256SUMS
  fi
)

echo "== 2/4 reproduce_cc03c.py =="
"$PYTHON" "$ROOT/reproduce/reproduce_cc03c.py"

if [[ "$FAST" -eq 1 ]]; then
  echo "REPRODUCE-FAST-OK"
  exit 0
fi

echo "== 3/4 baselines_cc03c.py --check =="
"$PYTHON" "$ROOT/reproduce/baselines_cc03c.py" --check

echo "== 4/4 patience_baselines.py --check =="
"$PYTHON" "$ROOT/reproduce/patience_baselines.py" --check

echo "REPRODUCE-OK"
