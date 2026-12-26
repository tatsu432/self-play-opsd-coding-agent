#!/usr/bin/env bash
# A single, offline Slurm allocation. Stage a read-only code snapshot per submission.
set -euo pipefail
umask 077
: "${BENCH_ROOT:?}" "${BENCH_CODE:?}" "${BENCH_ASSETS:?}" "${BENCH_CACHE:?}" "${BENCH_MARKER:?}" "${BENCH_BATCH:?}"
trainer=$(cat "$BENCH_ASSETS/trainer-path")
worker=$(cat "$BENCH_ASSETS/worker-path")
export APPTAINERENV_SELFPLAY_IMAGE_DIGEST APPTAINERENV_SELFPLAY_WORKER_SHA256
APPTAINERENV_SELFPLAY_IMAGE_DIGEST=$(jq -er '.[]|select(.path|endswith("task19-trainer.sif"))|.sha256' "$BENCH_ASSETS/images.json")
APPTAINERENV_SELFPLAY_WORKER_SHA256=$(jq -er '.[]|select(.path|endswith("/worker.sif"))|.sha256' "$BENCH_ASSETS/images.json")
export APPTAINERENV_PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export APPTAINERENV_HF_HOME=/cache/huggingface APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_PYTHONPATH=/workspace/src
if [[ ${1:-} == --verify-inputs ]]; then
    printf '%s  %s\n' "$APPTAINERENV_SELFPLAY_IMAGE_DIGEST" "$trainer" "$APPTAINERENV_SELFPLAY_WORKER_SHA256" "$worker" | sha256sum -c -
    opts=()
else
    test -f "$BENCH_CODE/inputs-verified"
    test "$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:?}")" = "NVIDIA L40S"
    opts=(--nv)
fi
out="$BENCH_ROOT/job-$SLURM_JOB_ID"
mkdir "$out"
apptainer exec "${opts[@]}" --containall --cleanenv \
    --bind "$BENCH_CODE:/workspace:ro,$BENCH_ROOT/input:/input:ro,$BENCH_ASSETS/task21-main.json:/control.json:ro,$BENCH_CACHE:/cache/huggingface,$out:/runs" \
    --pwd /workspace "$trainer" /opt/task19/.venv/bin/python scripts/benchmark_portable.py \
    --root /input --marker "$BENCH_MARKER" --batch-sha256 "$BENCH_BATCH" --output /runs/report \
    --control /control.json "$@"
if [[ ${1:-} == --verify-inputs ]]; then
    date -u +%FT%TZ > "$BENCH_CODE/inputs-verified"
fi
