#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts/logs
exec >> artifacts/logs/baseline_round_prepare.log 2>&1
trap 'rc=$?; echo "$rc" > artifacts/logs/baseline_round_prepare.status' EXIT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
PY=.venv-main/bin/python
if [[ ! -f data/splits/vctk/preparation.json ]]; then
  "$PY" scripts/prepare_data.py --dataset vctk --seed 42 --microphone mic2
fi
"$PY" scripts/audit_experiment_data.py --splits_dir data/splits/vctk \
  --wav_root data/processed/vctk/wav16k --output artifacts/audit/baseline_round_data.json
"$PY" scripts/build_session_pool_v3.py --dataset vctk --seed 42 \
  --isolate_dataset --disjoint_source_utterances
mkdir -p checkpoints/speaker_encoders
if [[ ! -e checkpoints/speaker_encoders/speechbrain_ecapa ]]; then
  ln -s ../../models/spkrec-ecapa-voxceleb checkpoints/speaker_encoders/speechbrain_ecapa
fi
echo DATA_READY
