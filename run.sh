#!/bin/bash -l

#SBATCH --job-name=semantic-rebuild
#SBATCH --output=slurm_out_%j.txt
#SBATCH -n 8
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -p arandu
# #SBATCH --time=24:00:00   # check the limits of the partition
# #SBATCH --mem=32G

set -euo pipefail

PROJECT_NAME="semantic-rebuild-yago"
SRC_DIR="/home/gabriel-nc/${PROJECT_NAME}"
WORK_DIR="/output/gabriel-nc/${PROJECT_NAME}_${SLURM_JOB_ID}"
HF_CACHE="/output/gabriel-nc/hf_cache"      # persistent model cache (not deleted)
IMAGE="semantic-rebuild:latest"

echo "Running on"
hostname
date
nvidia-smi || true

# ---------------------------------------------------------------------------
# Copy the project to arandu (without old outputs and git history)
# ---------------------------------------------------------------------------
mkdir -p "${WORK_DIR}" "${HF_CACHE}"
tar -C "${SRC_DIR}" \
    --exclude=./proc_yago45 --exclude=./results --exclude=./.git \
    -cf - . | tar -C "${WORK_DIR}" -xf -
mkdir -p "${WORK_DIR}/proc_yago45" "${WORK_DIR}/results"

# ---------------------------------------------------------------------------
# Build the image (cached after the first time on this node)
# ---------------------------------------------------------------------------
docker build -t "${IMAGE}" "${WORK_DIR}"

# ---------------------------------------------------------------------------
# Run the pipeline
#   - paths are relative to /workspace (the mounted project)
#   - the data folder (yago45/) is expected inside the project folder
# ---------------------------------------------------------------------------
docker run --rm \
  --gpus "\"device=${CUDA_VISIBLE_DEVICES:-0}\"" \
  --network host \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_HOME=/hf_cache \
  -e PYTHONUNBUFFERED=1 \
  -v "${WORK_DIR}":/workspace \
  -v "${HF_CACHE}":/hf_cache \
  -w /workspace \
  "${IMAGE}" \
  python main.py \
    --schema-file yago45/yago-schema.ttl \
    --taxonomy-file yago45/yago-taxonomy.ttl \
    --proc-folder proc_yago45/ \
    --results-folder results/ \
    --run-name "slurm_${SLURM_JOB_ID}" \
    --root-nodes http://yago-knowledge.org/resource/AstronomicalObject http://schema.org/Airport \
    --n-random-leaves 100 250 \
    --models Qwen/Qwen3-Embedding-0.6B \
    --models-kwargs '[{"device": "cuda", "tokenizer_kwargs": {"padding_side": "left"}}]' \
    --criteria mean_std bernoulli volume max_f1 \
    --user-agent "semantic-rebuild-yago/1.0 (your-email@example.com)"

# ---------------------------------------------------------------------------
# Cleanup: always runs (success or failure).
# Copies back whatever was produced, and only deletes the work folder if the
# copy succeeded, so a failed job never loses partial results.
# ---------------------------------------------------------------------------
copy_back() {
  mkdir -p "${SRC_DIR}/proc_yago45" "${SRC_DIR}/results" &&
  { [ ! -d "${WORK_DIR}/proc_yago45" ] || cp -a "${WORK_DIR}/proc_yago45/." "${SRC_DIR}/proc_yago45/"; } &&
  { [ ! -d "${WORK_DIR}/results" ]     || cp -a "${WORK_DIR}/results/."     "${SRC_DIR}/results/"; }
}

finish() {
  local status=$?
  echo "Pipeline exit status: ${status}"
  if [ -d "${WORK_DIR}" ]; then
    if copy_back; then
      rm -rf "${WORK_DIR}"      # !!! frees the space on arandu
      echo "Results copied back and work folder removed."
    else
      echo "WARNING: copy back failed. Keeping ${WORK_DIR} for manual recovery." >&2
      status=1
    fi
  fi
  date
  if [ "${status}" -eq 0 ]; then
    echo "Job finished successfully."
  else
    echo "Job FAILED." >&2
  fi
  exit "${status}"
}
trap finish EXIT
