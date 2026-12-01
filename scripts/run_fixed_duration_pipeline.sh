#!/usr/bin/env bash
# Restore only the data needed by the fixed-duration experiment, then run it end to end.
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO_ROOT/.venv-main/bin/python"
LOG="$REPO_ROOT/artifacts/logs/fixed_duration_pipeline.log"
STATUS="$REPO_ROOT/artifacts/logs/fixed_duration_pipeline.status"
DOWNLOAD_STATUS="$REPO_ROOT/artifacts/logs/vctk_download_new.status"
ARCHIVE_PART="$REPO_ROOT/data/raw/VCTK-Corpus-0.92.zip.part"
ARCHIVE="$REPO_ROOT/data/raw/VCTK-Corpus-0.92.zip"
CORPUS="$REPO_ROOT/data/raw/VCTK-Corpus-0.92"
POOLS="$REPO_ROOT/data/splits/vctk"
OUTPUT="$REPO_ROOT/artifacts/experiments/fixed_duration"
RESULTS="$REPO_ROOT/artifacts/tables/fixed_duration"
EXPECTED_BYTES=11747302977
EXPECTED_MD5=8a6ba2946b36fcbef0212cad601f4bfa

REFERENCE_CHECKPOINT="${REFERENCE_CHECKPOINT:-$REPO_ROOT/checkpoints/defense/reference_vctk_v0p2_seed42_20260918_best.pt}"
REALISTIC_CHECKPOINT="${REALISTIC_CHECKPOINT:-$REPO_ROOT/checkpoints/defense/realistic_vctk_selected_seed42_20260918_best.pt}"

mkdir -p "$REPO_ROOT/artifacts/logs" "$REPO_ROOT/artifacts/audit" "$OUTPUT" "$RESULTS"
exec > >(tee -a "$LOG") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$STATUS"; exit "$rc"' EXIT

wait_for_success() {
  local file="$1"
  local label="$2"
  while [[ ! -f "$file" ]]; do
    echo "[$(date --iso-8601=seconds)] waiting for $label"
    sleep 30
  done
  if [[ "$(tr -d '[:space:]' < "$file")" != "0" ]]; then
    echo "$label failed; see its log" >&2
    exit 1
  fi
}

cd "$REPO_ROOT"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/root/autodl-tmp/cache/torch}"
export TMPDIR="${TMPDIR:-/root/autodl-tmp/tmp}"

wait_for_success "$DOWNLOAD_STATUS" "official VCTK download"
if [[ ! -f "$ARCHIVE" && -f "$ARCHIVE_PART" ]]; then
  actual_bytes="$(stat -c %s "$ARCHIVE_PART")"
  if [[ "$actual_bytes" != "$EXPECTED_BYTES" || -f "$ARCHIVE_PART.aria2" ]]; then
    echo "VCTK partial file is not complete" >&2
    exit 1
  fi
  mv "$ARCHIVE_PART" "$ARCHIVE"
fi

# Extraction verifies the frozen official archive. We deliberately skip the full
# 16 kHz corpus copy because the 80-second pools are built directly from mic2.
"$PY" -B scripts/verify_extract_corpus.py --dataset vctk
"$PY" -B scripts/audit_vctk_aggregation_source.py \
  --corpus_root "$CORPUS" \
  --archive "$ARCHIVE" \
  --output artifacts/audit/vctk_fixed_duration_official_source.json
"$PY" -B scripts/build_aggregation_session_pool.py \
  --corpus_root "$CORPUS" \
  --output_dir "$POOLS" \
  --sample_rate 16000 \
  --session_seconds 80 \
  --seed 42 \
  --source_kind official_archive \
  --source_archive_md5 "$EXPECTED_MD5" \
  --source_audit artifacts/audit/vctk_fixed_duration_official_source.json

"$PY" -B -m unittest discover -s tests -v
test -f "$REFERENCE_CHECKPOINT"
test -f "$REALISTIC_CHECKPOINT"
bash scripts/prefetch_aggregation_models.sh

COMMON=(
  --checkpoint "reference=$REFERENCE_CHECKPOINT"
  --checkpoint "realistic=$REALISTIC_CHECKPOINT"
  --ecapa_savedir "$REPO_ROOT/models/spkrec-ecapa-voxceleb"
  --xvector_savedir "$REPO_ROOT/models/spkrec-xvect-voxceleb"
  --durations 4 8 16
  --fragment_counts 1 2 4 8 16
  --random_repeats 100
  --min_gap_windows 1
  --bootstrap_draws 2000
  --seed 42
  --device cuda
)

"$PY" -B scripts/run_fixed_duration_attack_asv.py \
  --session_pool "$POOLS/session_pool_aggregation_validation.csv" \
  --split validation \
  --output_dir "$OUTPUT" \
  "${COMMON[@]}"

"$PY" -B scripts/run_fixed_duration_attack_asv.py \
  --session_pool "$POOLS/session_pool_aggregation_test.csv" \
  --split test \
  --thresholds "$OUTPUT/fixed_duration_validation_thresholds.json" \
  --output_dir "$OUTPUT" \
  "${COMMON[@]}"

"$PY" -B scripts/analyze_fixed_duration_attack.py \
  --aggregates "$OUTPUT/fixed_duration_test_aggregates.csv" \
  --trials "$OUTPUT/fixed_duration_test_trials.csv" \
  --output_dir "$RESULTS" \
  --draws 2000 \
  --seed 42

echo "Fixed-duration fragmentation experiment completed."
