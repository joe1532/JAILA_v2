#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   run_mod_chunker.sh "/full/path/to/input.md" [out_prefix] [max_tokens]
#
# Defaults:
#   out_prefix = <input_basename_without_ext> (spaces replaced by underscores) under Chunker_lbkg/output
#   max_tokens = 275 (giver 1453 linjer for KSL 2025-04-11 nr. 460)

if [[ ${1:-} == "" ]]; then
  echo "Brug: $0 \"/sti/til/input.md\" [out_prefix] [max_tokens]" 1>&2
  exit 1
fi

INPUT_PATH="$1"
if [[ ! -f "$INPUT_PATH" ]]; then
  echo "Inputfil ikke fundet: $INPUT_PATH" 1>&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Repo-root antaget som to niveauer op fra modul/
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_DIR="$REPO_ROOT/Chunker_lbkg/output"
mkdir -p "$OUT_DIR"

INPUT_BASE="$(basename "$INPUT_PATH")"
INPUT_STEM="${INPUT_BASE%.md}"

DEFAULT_PREFIX="${INPUT_STEM// /_}"
USER_PREFIX="${2:-$DEFAULT_PREFIX}"

# Hvis out_prefix indeholder '/', brug den som fuld prefix; ellers placer under output/
if [[ "$USER_PREFIX" == */* ]]; then
  OUT_PREFIX="$USER_PREFIX"
else
  OUT_PREFIX="$OUT_DIR/$USER_PREFIX"
fi

MAX_TOKENS="${3:-275}"

export PYTHONPATH="$REPO_ROOT"

python3 -m Chunker_lbkg.modul.cli \
  --input "$INPUT_PATH" \
  --out-prefix "$OUT_PREFIX" \
  --no-csv \
  --max-tokens "$MAX_TOKENS"

echo "Færdig: \"${OUT_PREFIX}_chunks.jsonl\" og \"${OUT_PREFIX}_chunks.json\""


