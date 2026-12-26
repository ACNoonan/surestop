#!/usr/bin/env bash
# Tamper test (Gate 2 / Angle 5): proves both SHA256SUMS and recomputation fail on corrupted inputs.
# Copies src/ and reproduce/ (excluding reproduce/data/) into a temp directory; never mutates repo files.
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

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

make_copy() {
  local dest="$1"
  mkdir -p "$dest/reproduce"
  cp -R "$ROOT/src" "$dest/src"
  cp "$ROOT/reproduce/"*.json "$dest/reproduce/"
  cp "$ROOT/reproduce/"*.py "$dest/reproduce/"
  cp "$ROOT/reproduce/"*_RESULTS.txt "$dest/reproduce/"
  cp "$ROOT/reproduce/SHA256SUMS" "$dest/reproduce/"
  cp "$ROOT/reproduce/reproduce.sh" "$dest/reproduce/"
  chmod +x "$dest/reproduce/reproduce.sh"
}

assert_fails() {
  local label="$1"
  shift
  if "$@" >/dev/null 2>&1; then
    echo "NEGATIVE-CONTROL FAILED: $label unexpectedly exited 0" >&2
    exit 1
  fi
  echo "OK (caught tamper): $label"
}

# 1. Tamper with cc03c_pool.json -> reproduce.sh must fail at SHA256SUMS
C1="$TMP/c1"
make_copy "$C1"
"$PYTHON" -c '
import json, pathlib
p = pathlib.Path("'"$C1"'/reproduce/cc03c_pool.json")
d = json.loads(p.read_text())
d["runs"][0]["val_ce"][5] += 0.25
p.write_text(json.dumps(d))
'
assert_fails "pool tamper rejected by SHA256SUMS in reproduce.sh" \
  env PYTHON="$PYTHON" bash "$C1/reproduce/reproduce.sh" --fast

# 2. Tamper with cc03c_targets.json (bypassing SHA256SUMS) -> reproduce_cc03c.py must fail
C2="$TMP/c2"
make_copy "$C2"
"$PYTHON" -c '
import json, pathlib
p = pathlib.Path("'"$C2"'/reproduce/cc03c_targets.json")
d = json.loads(p.read_text())
d["arms"]["R"]["last_value_no_hold"]["false_kills"] += 1
p.write_text(json.dumps(d))
'
assert_fails "targets tamper rejected by reproduce_cc03c.py" \
  "$PYTHON" "$C2/reproduce/reproduce_cc03c.py"

# 3. Tamper with committed output table (bypassing SHA256SUMS) -> patience_baselines.py --check must fail
C3="$TMP/c3"
make_copy "$C3"
"$PYTHON" -c '
import pathlib
p = pathlib.Path("'"$C3"'/reproduce/patience_baselines_cc03c_RESULTS.txt")
txt = p.read_text()
assert "SureStop" in txt
p.write_text(txt + "tampered line\n")
'
assert_fails "results tamper rejected by patience_baselines.py --check" \
  "$PYTHON" "$C3/reproduce/patience_baselines.py" --check

echo "NEGATIVE-CONTROL-OK (3/3 tampers caught)"
